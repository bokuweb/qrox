"""Profile prompt + draft verification. Only send prompts and proposed text to the runner."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from key_lookup import draft_record, lookup
from workload import score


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--schema", type=Path, default=Path("ledger-hint.json"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--ubatch", type=int, default=2048)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--key-lookup", action="store_true")
    padding = parser.add_mutually_exclusive_group()
    padding.add_argument("--compare-padding", action="store_true", help="run unpadded, padded, padded, unpadded")
    padding.add_argument("--pad", action="store_true", help="equalize sequence lengths after the final prediction")
    parser.add_argument("--test-rejection", action="store_true", help="deliberately corrupt the first candidate")
    args = parser.parse_args()
    if min(args.threads, args.ubatch, args.runs) < 1:
        parser.error("threads, ubatch and runs must be positive")
    docs = json.loads(args.cases.read_text())["docs"]
    schema = json.loads(args.schema.read_text())
    cmd = ["build/fused-six", args.model, str(args.threads), str(args.ubatch)]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as runner:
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
            row["seconds"] += prep
            print(json.dumps(row), flush=True)
        runner.stdin.close()
        if runner.wait():
            raise RuntimeError("runner failed")


if __name__ == "__main__":
    main()
