"""Profile prompt + draft verification. Only send prompts and proposed text to the runner."""
import argparse
import hashlib
import json
import os
from contextlib import nullcontext
import subprocess
import time
from pathlib import Path

from key_lookup import draft_record, lookup
from workload import kernel_options, peak_rss_kib, score


def prepare(docs, schema, retrieve):
    if len(docs) != 6:
        raise ValueError("expected six documents")
    requests = []
    for doc in docs:
        prompt = doc["prompt"]
        bounds = doc.get("lookup")
        draft = draft_record(prompt, bounds, schema)
        if retrieve and bounds:
            prompt = lookup(prompt, **bounds)
        requests.append(dict(prompt=prompt, draft=draft))
    return requests


def summarize(result, docs):
    answers = result.pop("answers")
    if len(answers) != len(docs):
        raise ValueError("missing answers")
    result["correct"] = sum(score(a, d["expected"]) for a, d in zip(answers, docs))
    result["hashes"] = [hashlib.sha256(a.encode()).hexdigest() for a in answers]
    return result


def epyc_env(mode, l2, history):
    opts = argparse.Namespace(pack_mtp=False, pack_copy=False, dense_spec=False, ple_cache=True,
                              qsa_all=True, prompt_history=int(history), history_mass=50 if history else 0)
    env = kernel_options(opts, mode)
    env.update(QROX_FUSED_PACK="1", QROX_FUSED_POOL="1", QROX_Q8_L2=str(int(l2)), QROX_TRACE="types")
    return env


def packing_counts(log, mode):
    counts = {k: log.count(f"QROX_PACKED_{k} ".encode()) for k in ("Q8", "Q6", "Q5", "Q4", "IQ4")}
    if not all(counts[k] for k in ("Q8", "Q6", "Q5")) or any(
            bool(counts[k]) != (mode == "registers4") for k in ("Q4", "IQ4")):
        raise RuntimeError(f"unexpected packing for {mode}: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--schema", type=Path, default=Path("ledger-hint.json"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--ubatch", type=int, default=2048)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--key-lookup", action="store_true")
    parser.add_argument("--epyc", choices=("registers4", "registers6"))
    parser.add_argument("--epyc-log", type=Path, help="new file for packing and kernel traces")
    parser.add_argument("--l2", action="store_true", help="bound Q8 activation windows")
    parser.add_argument("--history50", action="store_true", help="approximate Expert selection")
    padding = parser.add_mutually_exclusive_group()
    padding.add_argument("--compare-padding", action="store_true", help="run unpadded, padded, padded, unpadded")
    padding.add_argument("--pad", action="store_true", help="equalize sequence lengths after the final prediction")
    parser.add_argument("--test-rejection", action="store_true", help="deliberately corrupt the first candidate")
    args = parser.parse_args()
    if min(args.threads, args.ubatch, args.runs) < 1:
        parser.error("threads, ubatch and runs must be positive")
    if bool(args.epyc) != bool(args.epyc_log) or ((args.l2 or args.history50) and not args.epyc):
        parser.error("--epyc and --epyc-log are required together and for --l2 or --history50")
    env = os.environ.copy()
    if args.epyc:
        # Keep unrelated tuning flags from bypassing the requested kernel.
        env = {k: v for k, v in env.items() if not k.startswith("QROX_")}
        env.update(epyc_env(args.epyc, args.l2, args.history50))
    docs = json.loads(args.cases.read_text())["docs"]
    schema = json.loads(args.schema.read_text())
    cmd = ["build/fused-six", args.model, str(args.threads), str(args.ubatch)]
    trace = args.epyc_log.open("xb") if args.epyc else nullcontext()
    counts = None
    with trace as log, subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, env=env) as runner:
        schedule = [False, True, True, False] if args.compare_padding else [args.pad]
        for pad in schedule * args.runs:
            start = time.monotonic()
            requests = prepare(docs, schema, args.key_lookup)
            if pad:
                requests[0]["pad"] = True
            if args.test_rejection:
                requests[0]["draft"] = "WRONG"
            payload = json.dumps(requests)
            prep = time.monotonic() - start
            print(payload, file=runner.stdin, flush=True)
            line = runner.stdout.readline()
            if not line:
                raise RuntimeError("runner exited before returning completions")
            row = summarize(json.loads(line), docs)
            row.update(pad=pad, prep_seconds=prep, key_lookup=args.key_lookup, test_rejection=args.test_rejection,
                       threads=args.threads, ubatch=args.ubatch)
            if args.epyc:
                if counts is None:
                    startup = args.epyc_log.read_bytes()
                    counts = packing_counts(startup, args.epyc)
                    if args.l2 and b"QROX_Q8_WINDOW " not in startup:
                        raise RuntimeError("no Q8 activation window executed, check ubatch and trace")
                row.update(epyc=args.epyc, packed=counts, l2=args.l2, history50=args.history50,
                           peak_rss_kib=peak_rss_kib(runner.pid))
            row["seconds"] += prep
            print(json.dumps(row), flush=True)
        runner.stdin.close()
        if runner.wait():
            raise RuntimeError("runner failed")


if __name__ == "__main__":
    main()
