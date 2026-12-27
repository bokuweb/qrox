"""Replay one generation prompt and six JSON extraction prompts against local CPU servers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
from pathlib import Path
import socket
import statistics
import subprocess
import time
import tempfile
from urllib.request import urlopen, Request
from urllib.error import URLError

from mtp_profile import INDEXED_ROWS, VOCAB_ROWS, head_bytes


def decode_plan(value):
    if len(value) != 40 or not set(value) <= set("2345678"):
        raise argparse.ArgumentTypeError("expected 40 decode budgets, each 2 through 8")
    return value


def prompt_plan(value):
    if len(value) != 40 or not set(value) <= set("2468"):
        raise argparse.ArgumentTypeError("expected 40 layer budgets, each 2, 4, 6 or 8")
    return value


def ffn_layers(value):
    items = value.split(",")
    allowed = {str(n) for n in range(39)}
    if not set(items) <= allowed or len(set(items)) != len(items):
        raise argparse.ArgumentTypeError("expected distinct layer numbers 0..38 separated by commas")
    return ",".join(sorted(items, key=int))


def skip_blocks(value):
    layers = ffn_layers(value)
    if "0" in layers.split(","):
        raise argparse.ArgumentTypeError("keep the first and last blocks")
    return layers


def mtp_head_mode(spec, env):
    if "draft-mtp" not in spec:
        return None
    value = env.get("QROX_MTP_HEAD", "0")
    if value not in ("0", "q4_0", "q5_0"):
        raise ValueError("QROX_MTP_HEAD must be 0, q4_0 or q5_0")
    return value if value != "0" else None


def mtp_vocab_mode(spec, env):
    if "draft-mtp" not in spec:
        return None
    value = env.get("QROX_MTP_VOCAB", "0")
    if value != "0" and (value is None or value not in VOCAB_ROWS):
        raise ValueError("QROX_MTP_VOCAB must be 0, 65536, 131072, ja, ja8, ctx8, ctx16, ctxja, ctxcode, ja16 or ja32")
    return value if value != "0" else None


def score(content, expected):
    try:
        obj = json.loads(content)
    except ValueError:
        return 0
    if not isinstance(obj, dict):
        return 0
    return sum(k in obj and type(obj[k]) is type(v) and obj[k] == v for k, v in expected.items())


def drafting(mode, key_size=3):
    spec, options = [], []
    if mode in EPYC_MTP or mode in VERIFY_HEAD:
        mode = "mtp4"
    if mode in EPYC_HINT:
        mode = "hint48"
    mode = {"hint48":"copy48", "hint16":"copy16", "replay":"copy16", "adaptive":"copy16", "adaptive7":"copy7", "adaptive-mtp":"cascade"}.get(mode, mode)
    if mode.startswith("copy") or mode == "cascade":
        spec.append("ngram-simple")
        options += ["--spec-ngram-simple-size-n", str(key_size), "--spec-ngram-simple-size-m",
                    "8" if mode == "cascade" else mode[4:]]
    if mode.startswith("mtp") or mode == "cascade":
        spec.append("draft-mtp")
        options += ["--spec-draft-n-max", "2" if mode == "cascade" else mode[3:]]
    return spec, options


NATIVE_MODES = {
    "tiled4": ("all4", "stock", "0"),
    "native4": ("all4", "1", "0"), "native6": ("pack6", "1", "0"),
    "singleton4": ("all4", "stock", "0"), "singleton6": ("pack6", "stock", "0"),
    "gate6": ("pack6", "stock", "1"), "gate6-singleton": ("pack6", "stock", "stock"),
}


def decode_blocks_enabled(packed8, env):
    return (bool(packed8) and env.get("QROX_Q8_DECODE_BLOCKS") == "1"
            and env.get("QROX_Q8_FOUR") != "1" and env.get("QROX_SPLIT") != "1"
            and env.get("QROX_Q8_DUAL") not in ("1", "small"))


def decode_tiles(packed8, env):
    """Configured tile group. Workers with fewer tiles use the ordinary loop."""
    group = env.get("QROX_Q8_DECODE_TILES")
    if (group in ("2", "4") and decode_blocks_enabled(packed8, env)
            and env.get("QROX_Q8_DECODE_ASM") != "1"):
        return int(group)
    return 0


def prefill_dual_enabled(packed8, env):
    """Configuration eligibility. Column and tile counts vary by operation."""
    return (bool(packed8) and env.get("QROX_Q8_PREFILL_DUAL") in ("1", "packed", "panel", "registers", "quad", "quad256", "dotpair")
            and env.get("QROX_Q8_WIDTH") != "4"
            and env.get("QROX_Q8_PANEL") != "1"
            and env.get("QROX_Q8_INTERLEAVE") not in ("1", "group"))


EPYC_MTP = {"draft4": "all4", "draft6": "pack6", "gather4": "all4", "gather6": "pack6"}
MAP_MODES = {"map-all": "all", "map-down": "down", "map-gate": "gate"}
HEAD_PREFIXES = ("half", "768", "832", "896", "cascade", "sign", "signrows")
VERIFY_HEAD = {"verify-rows", "verify-signrows"}
HEAD_ONLY = {*VERIFY_HEAD, "head-full", "head-rows", *(f"head-{prefix}" for prefix in HEAD_PREFIXES)}
SCREEN_PREFIX = {f"head-{prefix}": prefix for prefix in HEAD_PREFIXES}
SCREEN_MODES = {}
for suffix, backend in (("4", "all4"), ("6", "pack6")):
    for prefix in HEAD_PREFIXES:
        name = f"screen{suffix}" if prefix == "half" else f"screen{suffix}-{prefix}"
        SCREEN_MODES[name] = backend
        SCREEN_PREFIX[name] = prefix
    EPYC_MTP[f"gather{suffix}-share"] = backend
    EPYC_MTP[f"gather{suffix}-signrows"] = backend
    SCREEN_PREFIX[f"gather{suffix}-signrows"] = "verify-signrows"
SCREEN_PREFIX["verify-signrows"] = "verify-signrows"
SCREENED = set(SCREEN_PREFIX)
EPYC_HINT = {"epyc4-hint48": "all4", "epyc6-hint48": "pack6"}
EPYC_REGISTERS = {prefix + suffix: base for prefix in ("registers", "dotpair", "sixpair")
                  for suffix, base in (("4", "all4"), ("6", "pack6"))}
HINT_MODES = {"hint48", "hint16", *EPYC_HINT}
EPYC_MODES = {"shared4": "all4", "shared6": "pack6", **EPYC_HINT, **EPYC_REGISTERS, **EPYC_MTP, **SCREEN_MODES, "krange4": "all4", "krange6": "pack6", "align4": "all4", "epyc4": "all4", "epyc6": "pack6",
              "hot4": "all4", "hot6": "pack6", "wide4": "all4", "wide6": "pack6",
              "sparse4": "all4", "sparse6": "pack6",
              "cluster4": "all4", "cluster6": "pack6",
              "share4": "all4", "share6": "pack6", "teams4": "all4", "teams6": "pack6",
              "tile4": "all4", "tile6": "pack6", "mins4": "all4", "mins6": "pack6"}


def kernel_options(args, mode):
    if mode in HEAD_ONLY:
        options = kernel_options(args, "mtp4" if mode in VERIFY_HEAD else "qrox")
        options.update(QROX_Q8="test-output", QROX_GREEDY_HEAD="rows-full" if mode in ("head-rows", "verify-rows") else SCREEN_PREFIX.get(mode, "0"))
        return options
    if mode in EPYC_MODES:
        # Same Expert settings as profile-combined.sh, plus packed dense projections.
        options = kernel_options(args, EPYC_MODES[mode])
        width = mode[:-1] if mode.startswith(("hot", "wide")) else "auto"
        options.update(QROX_EXPERT_WIDTH=width, QROX_VECTOR_BIAS="1",
                       QROX_IQ_OFFSET=options["QROX_IQ4"],
                       QROX_IQ_PREBIAS=options["QROX_IQ4"],
                       QROX_IQ_PAIR=options["QROX_IQ4"],
                       QROX_PAIR_FACTORS="1", QROX_Q6_FACTORS="1", QROX_FOLD_SUMS="1",
                       QROX_JOIN_SCALES="1", QROX_PAIR_LOOK="1", QROX_GROUP_BIAS="1",
                       QROX_Q8="1", QROX_SKIP_LOGITS="0", QROX_Q8_PAIR="0",
                       QROX_CONTIGUOUS="1", QROX_Q8_DECODE_BLOCKS="1", QROX_Q8_SIX_DUAL="1",
                       QROX_Q8_PREFILL_DUAL="packed")
        if mode in SCREENED:
            options["QROX_GREEDY_HEAD"] = SCREEN_PREFIX[mode]
        if mode in ("krange4", "krange6"):
            options["QROX_Q8_BATCH_QUANT"] = "k6"
        if mode in ("cluster4", "cluster6"):
            options["QROX_CLUSTER_SIX"] = "1"
        if mode in ("sparse4", "sparse6"):
            options["QROX_SPARSE_DISPATCH"] = "1"
        if mode in ("share4", "share6", "cluster4", "cluster6", "sparse4", "sparse6"):
            options["QROX_SHARE_SIX"] = "1"
        if mode in EPYC_HINT or mode in EPYC_REGISTERS:
            options.update(QROX_SHARE_SIX="1", QROX_Q8_PREFILL_DUAL="registers")
        if mode in ("shared4", "shared6"):
            options["QROX_Q6_SHARED"] = "1"
        if mode.startswith("dotpair"):
            options["QROX_Q8_PREFILL_DUAL"] = "dotpair"
        if mode.startswith("sixpair"):
            options["QROX_Q8_SIX_DUAL"] = "dotpair"
        if mode == "align4":
            options["QROX_ALIGN_WORDS"] = "1"
        if mode in ("teams4", "teams6"):
            options["QROX_TILE_TEAMS"] = "1"
        if mode in ("tile4", "tile6", "mins4", "mins6", "teams4", "teams6"):
            options.update(QROX_EXPERT_WIDTH="wide", QROX_TILE_VNNI="1")
        if mode in ("mins4", "mins6"):
            options["QROX_TILE_MINS"] = "1"
        if mode in EPYC_MTP:
            if mode.endswith("-share"):
                options["QROX_SHARE_SIX"] = "1"
            # gather modes reconstruct only the selected Q8 rows from packed tiles.
            options.update(QROX_SKIP_LOGITS="0" if mode.startswith("gather") else "1",
                           QROX_MTP_VOCAB="ctx16", QROX_MTP_PREFIX="0.95",
                           QROX_MTP_KEEP_FIRST="1", QROX_MTP_CACHE_ONLY="1",
                           QROX_MTP_TIMING="1", QROX_VERIFY_DOT="1", QROX_VERIFY_ROWS="1",
                           QROX_VERIFY_FUSED="1", QROX_Q8_VERIFY_BLOCKS="two")
        return options
    four = "stock" if mode == "tiled4" else "0"
    mode, native5, gate6 = NATIVE_MODES.get(mode, (mode, "0", "0"))
    spec, _ = drafting(mode)
    only4 = mode in ("q4only", "body4", "dense4", "selective4")
    only6 = mode in ("q6only","body6","dense6")
    use_pack = (only4 or only6 or mode in ("pack6", "mixed", "all4", "pack", "combined", "dynamic", "pack4", "hybrid")
                or (args.pack_mtp and "draft-mtp" in spec)
                or (args.pack_copy and "ngram-simple" in spec))
    add_body = getattr(args, "with_body", False) and use_pack
    use_dense = add_body or mode in ("dense", "body", "combined", "body4", "dense4", "body6", "dense6") or (args.dense_spec and bool(spec))
    bf16 = mode != "base" and getattr(args, "bf16", False)
    return dict(QROX_MAP_EXPERTS=MAP_MODES.get(mode, "0"),
                QROX_TARGET_CODE=str(int(mode == "code128")),
                QROX_DECODE_MASS=str(100 if mode == "base" else getattr(args, "decode_mass", 100)),
                QROX_SKIP_BLOCKS="" if mode == "base" else (getattr(args, "skip_blocks", None) or ""),
                QROX_PROMPT_SKIP_FFN="" if mode == "base" else (getattr(args, "prompt_skip_ffn", None) or ""),
                QROX_HISTORY_MASS=str(0 if mode == "base" else getattr(args, "history_mass", 0)),
                QROX_PROMPT_HISTORY=str(0 if mode == "base" else getattr(args, "prompt_history", 0)),
                QROX_PROMPT_SHARED=str(0 if mode == "base" else getattr(args, "prompt_shared", 0)),
                QROX_VERIFY_PLAN="" if mode == "base" else (getattr(args, "verify_plan", None) or ""),
                QROX_DECODE_PLAN="" if mode == "base" else (getattr(args, "decode_plan", None) or ""),
                QROX_PROMPT_PLAN="" if mode == "base" else (getattr(args, "prompt_plan", None) or ""),
                QROX_PROMPT_EXPERTS=str(8 if mode == "base" else getattr(args, "prompt_experts", 8)),
                QROX_GREEDY_HEAD="0", QROX_BF16=str(int(bf16)),
                QROX_REUSE_Q8=str(int(mode != "base" and getattr(args, "reuse_q8", False))),
                QROX_HC_ROWS=str(int(mode != "base" and getattr(args, "hc_rows", False))),
                QROX_QSA_ALL=str(int(mode != "base" and getattr(args, "qsa_all", False))),
                QROX_PLE_REUSE=str(int(mode != "base" and (getattr(args, "ple_reuse", False) or getattr(args, "ple_cache", False)))),
                QROX_PROMPT_Q4=str(int(mode != "base" and getattr(args, "prompt_q4", False))),
                QROX_ACTIVE_ROWS=str(int(mode != "base" and getattr(args, "active_rows", False))),
                QROX_PLE_CACHE=str(int(mode != "base" and not bf16 and getattr(args, "ple_cache", False))),
                QROX_NATIVE4=four, QROX_NATIVE5=native5, QROX_NATIVE6_GATE=gate6,
                QROX_EXPERT_WIDTH=str(getattr(args, "expert_width", 4) if use_pack else 4),
                QROX_COPY_REPLAY=str(int(mode == "replay")),
                QROX_ADAPT_COPY=str(int(mode in ("replay", "adaptive", "adaptive7", "adaptive-mtp"))),
                QROX_Q8_PAIR=str(int(use_dense and getattr(args, "pair_q8", False))),
                QROX_Q8=str(int(use_dense)), QROX_PACK=str(int(use_pack)),
                QROX_DYNAMIC="decode" if mode == "hybrid" else str(int(mode == "dynamic")),
                QROX_SKIP_LOGITS=str(int(add_body or mode in ("body", "body4", "body6"))),
                QROX_IQ4=str(int(mode in ("all4", "selective4"))),
                QROX_Q6="only" if only6 else str(int(mode in ("pack6", "mixed", "all4", "selective4"))),
                QROX_Q4="only" if only4 else str(int(mode in ("pack4", "mixed", "all4"))))


def peak_rss_kib(pid, proc=Path("/proc")):
    """Linux process high-water mark, including startup and mapped pages."""
    try:
        for line in (proc / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def prompt_bytes(jobs):
    prompts = [job["prompt"].encode("utf-8") for job in jobs]
    if any(not prompt or b"\0" in prompt for prompt in prompts):
        raise ValueError("context vocabulary requires nonempty prompts without NUL")
    return b"\0".join(prompts)


def ordered_completions(data, count):
    if not isinstance(data, list) or len(data) != count:
        raise RuntimeError("Unexpected number of completion results")
    ordered = [None] * count
    for item in data:
        i = item.get("index") if isinstance(item, dict) else None
        if type(i) is not int or not 0 <= i < count or ordered[i] is not None:
            raise RuntimeError("Invalid or duplicate completion index")
        ordered[i] = item
    return ordered


def measure(args, mode, jobs, log):
    joint = len(jobs) > 1 and getattr(args, "joint_six", False)
    batch = max(8192 if joint else 2048, args.ubatch)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    variant = "base" if mode == "base" else "qrox"
    cmd = [f"build/{variant}/bin/llama-server", "-m", str(args.model), "-ngl", "0",
           "--host", "127.0.0.1", "--port", str(port), "-np", str(len(jobs)),
           "-c", str(args.ctx * len(jobs)), "-t", str(args.threads), "-tb", str(args.threads),
           "-ub", str(args.ubatch), "-b", str(batch)]
    if args.no_checkpoints:
        cmd += ["--ctx-checkpoints", "0"]
    if args.low_memory:
        cmd += ["--no-repack", "--no-warmup"]
    spec, options = drafting(mode, args.copy_key_size)
    if spec:
        cmd += ["--spec-type", ",".join(spec), *options]
    mtp_min = args.mtp_min if args.mtp_min is not None else (0.8 if mode in EPYC_MTP else 0.0)
    if "draft-mtp" in spec and (mtp_min or args.mtp_min is not None):
        cmd += ["--spec-draft-p-min", str(mtp_min)]
    inherited = os.environ
    if mode in EPYC_MODES:
        inherited = {k: v for k, v in inherited.items() if not k.startswith("QROX_")}
    env = dict(inherited, **kernel_options(args, mode))
    if env["QROX_PROMPT_Q4"] == "1":
        env["QROX_TRACE"] = "types"
    if getattr(args, "trace_io", False) and mode != "base":
        env.update(QROX_TRACE="types", QROX_TRACE_IO="1")
    env.pop("QROX_MTP_SURVEY", None)
    if "draft-mtp" in spec:
        if args.mtp_deep_min is not None:
            env["QROX_MTP_DEEP_MIN"] = str(args.mtp_deep_min)
        if args.mtp_later_min is not None:
            env["QROX_MTP_LATER_MIN"] = str(args.mtp_later_min)
        if getattr(args, "mtp_survey", False):
            env.update(QROX_MTP_SURVEY="1", QROX_MTP_CALIBRATE="1")
            for name in ("BACKOFF", "CONTINUE", "PREFIX", "LATER_MIN", "DEEP_MIN"):
                env.pop("QROX_MTP_" + name, None)
        if args.mtp_calibrate:
            env.update(QROX_MTP_CALIBRATE="1", QROX_MTP_TRACE="1")
        if getattr(args, "mtp_suffix", False):
            env["QROX_MTP_SUFFIX"] = "1"
        if getattr(args, "mtp_keep_verify", False):
            env["QROX_MTP_KEEP_VERIFY"] = "1"
        if args.mtp_kv_only:
            env["QROX_MTP_CACHE_ONLY"] = "kv"
        if args.mtp_prefix is not None:
            env["QROX_MTP_PREFIX"] = str(args.mtp_prefix)
    vocab = mtp_vocab_mode(spec, env)
    head = mtp_head_mode(spec, env) or ("q8_0" if vocab in INDEXED_ROWS else None)
    if vocab or head or ("draft-mtp" in spec and mtp_min):
        env.setdefault("QROX_MTP_TRACE", "1")
    prompt_file = None
    try:
        if mode == "code128" or vocab in ("ctx8", "ctx16", "ctxja", "ctxcode"):
            prompt_file = tempfile.NamedTemporaryFile()
            prompt_file.write(prompt_bytes(jobs))
            prompt_file.flush()
            env["QROX_MTP_PROMPT_FILE"] = prompt_file.name
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    except BaseException:
        if prompt_file:
            prompt_file.close()
        raise

    def submit(prompt):
        body = dict(prompt=prompt, temperature=0, seed=42, cache_prompt=False, return_tokens=len(jobs)==1,
                    n_predict=args.limit if len(jobs)>1 else 128, ignore_eos=len(jobs)==1)
        if mode in HINT_MODES:
            from key_lookup import draft_record
            body["qrox_candidates"] = [draft_record(d["prompt"], d.get("lookup"), args.hint_schema) for d in jobs]
        if args.probe_scores:
            body["n_probs"] = 3
        req = Request(root+"/completion", json.dumps(body).encode(), {"Content-Type":"application/json"})
        with urlopen(req, timeout=3600) as res:
            return json.load(res)

    def request(job):
        data = submit(job["prompt"])
        return check(job, data, (time.monotonic()-start)*1000)

    def check(job, data, completed_ms=None):
        enabled = data["generation_settings"]["speculative.types"].split(",")
        if set(enabled) - {"none"} != set(spec):
            raise RuntimeError(f"Unexpected speculative configuration: {enabled}")
        stats = data["timings"]
        if completed_ms is not None:
            stats["completed_ms"] = completed_ms
        if data.get("truncated") or stats["cache_n"]:
            raise RuntimeError("Truncated context or unexpected prompt cache hit")
        if len(jobs)>1:
            stats["text_hash"] = hashlib.sha256(data["content"].encode()).hexdigest()
            stats["correct"] = score(data["content"], job["expected"])
        elif stats["predicted_n"] != 128 or len(data["tokens"]) != 128:
            raise RuntimeError("Incomplete single generation")
        else:
            stats["_ids"] = data["tokens"]
            if args.probe_scores:
                stats["_scores"] = greedy_scores(data)
            stats["token_hash"] = hashlib.sha256(json.dumps(data["tokens"]).encode()).hexdigest()
        return stats

    try:
        deadline = time.monotonic()+900
        while True:
            if server.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f"Could not start {mode}, see {log.name}")
            try:
                with urlopen(root+"/health", timeout=2) as res:
                    if json.load(res)["status"] == "ok":
                        break
            except (URLError, TimeoutError):
                time.sleep(.5)
        packed = packediq = packed4 = packed6 = packed8 = native6 = 0
        startup = Path(log.name).read_bytes()
        if prompt_file:
            prompt_file.close()
            if startup.count(b"QROX_MTP_CONTEXT ") != 1:
                raise RuntimeError("Missing MTP prompt shortlist")
        if mode == "code128" and b"QROX_TARGET_CODE_GRAPH 131072" not in startup:
            raise RuntimeError("Missing target shortlist")
        extra = head_bytes(head, vocab) if head else 0
        if head and startup.count(f"QROX_MTP_HEAD_READY {head} {extra}\n".encode()) != 1:
            raise RuntimeError("Expected one compact MTP output tensor, see " + log.name)
        if head and f"QROX_MTP_HEAD_GRAPH {head}\n".encode() not in startup:
            raise RuntimeError("Requested MTP head missing from draft graph")
        if vocab and f"QROX_MTP_VOCAB_GRAPH {vocab}\n".encode() not in startup:
            raise RuntimeError("Missing restricted MTP graph. Use host output weights, see " + log.name)
        packed_bf16 = startup.count(b"QROX_PACKED_BF16 ")
        if env["QROX_BF16"] == "1" and packed_bf16 < 22:
            raise RuntimeError("Expected at least 22 Qwen4 BF16 projections, see " + log.name)
        if mode == "replay" and b"QROX_COPY_REPLAY 4\n" not in startup:
            raise RuntimeError("Missing recurrent replay buffer, see " + log.name)
        if mode in VERIFY_HEAD and f"QROX_MTP_GATHER {INDEXED_ROWS[vocab]}\n".encode() not in startup:
            raise RuntimeError("Missing draft rows from packed Q8 head")
        if mode in SCREENED or mode in HEAD_ONLY:
            if (mode in ("head-rows", "verify-rows") or mode.endswith("-signrows")) and b"QROX_PACKED_Q8 output.weight signrows" not in startup:
                raise RuntimeError("Missing Qwen4 row screening index")
            if startup.count(b"QROX_PACKED_Q8 output.weight") != 1:
                raise RuntimeError("Missing packed Qwen4 output head")
            packed8 = startup.count(b"QROX_PACKED_Q8 ")
        if env["QROX_Q8"] == "1":
            packed8 = startup.count(b"QROX_PACKED_Q8 ")
            if env["QROX_SKIP_LOGITS"] == "1" and b"QROX_PACKED_Q8 output.weight" in startup:
                raise RuntimeError("Output projection unexpectedly repacked")
            if mode.startswith("gather") and (b"QROX_PACKED_Q8 output.weight" not in startup or
                                              b"QROX_MTP_GATHER 16384\n" not in startup):
                raise RuntimeError("MTP head was not gathered from packed output weights")
            paired8 = startup.count(b"QROX_PAIRED_Q8 ")
            if paired8 != (packed8 if env["QROX_Q8_PAIR"] == "1" else 0):
                raise RuntimeError("Unexpected Q8_0 layout, see " + log.name)
            if not packed8:
                raise RuntimeError("No Q8_0 tensors repacked, see " + log.name)
        if env["QROX_PACK"] == "1":
            packed = startup.count(b"QROX_PACKED_Q5 ")
            native_count = startup.count(b"QROX_NATIVE_Q5 ")
            if native_count != (packed if env["QROX_NATIVE5"] != "0" else 0):
                raise RuntimeError("Unexpected Q5_K layout, see " + log.name)
            packed4 = startup.count(b"QROX_PACKED_Q4 ")
            packediq = startup.count(b"QROX_PACKED_IQ4 ")
            for label, count in ((b"Q4", packed4), (b"IQ4", packediq)):
                if startup.count(b"QROX_NATIVE_" + label + b" ") != (count if env["QROX_NATIVE4"] != "0" else 0):
                    raise RuntimeError("Unexpected four-bit layout, see " + log.name)
            if bool(packediq) != (env["QROX_IQ4"] == "1"):
                raise RuntimeError("Unexpected IQ4_XS packing, see " + log.name)
            packed6 = startup.count(b"QROX_PACKED_Q6 ")
            native6 = startup.count(b"QROX_NATIVE_Q6 ")
            if bool(native6) != (env["QROX_NATIVE6_GATE"] != "0") or native6 >= packed6 > 0:
                raise RuntimeError("Unexpected Q6_K gate/up layout, see " + log.name)
            if (env["QROX_Q6"] != "0") != bool(packed6):
                raise RuntimeError("Unexpected Q6_K packing, see " + log.name)
            if env["QROX_Q6"] == "only" and packed4:
                raise RuntimeError("Q4_K unexpectedly repacked, see " + log.name)
            if env["QROX_Q4"] != "0" and not packed4:
                raise RuntimeError("No Q4_K tensors repacked, see " + log.name)
            only = "only" in (env["QROX_Q4"], env["QROX_Q6"])
            if only and packed:
                raise RuntimeError("Q5_K unexpectedly repacked, see " + log.name)
            if not only and not packed:
                raise RuntimeError("No Q5_K tensors repacked, see " + log.name)
        if joint:
            start = time.monotonic()
            data = submit([job["prompt"] for job in jobs])
            rows = [check(job, result) for job, result in zip(jobs, ordered_completions(data, len(jobs)))]
            elapsed = time.monotonic()-start
        else:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                start = time.monotonic()
                rows = list(pool.map(request, jobs))
                elapsed = time.monotonic()-start
        prompt_q4 = env["QROX_PROMPT_Q4"] == "1"
        q4_graphs = check_prompt_q4(Path(log.name).read_bytes()) if prompt_q4 else 0
        if env["QROX_VERIFY_PLAN"]:
            markers = Path(log.name).read_bytes().splitlines()
            if not any(f"QROX_VERIFY_GRAPH {width} {env['QROX_VERIFY_PLAN']}".encode() in markers
                       for width in range(2, 6)):
                raise RuntimeError(f"Missing MTP verification graph for requested plan, see {log.name}")
        if env["QROX_DECODE_PLAN"]:
            markers = Path(log.name).read_bytes()
            for layer, k in enumerate(env["QROX_DECODE_PLAN"]):
                if f"QROX_DECODE_LAYER {layer} {k}\n".encode() not in markers:
                    raise RuntimeError(f"Missing decode plan at layer {layer}, see {log.name}")
        draft = sum(r.get("draft_n",0) for r in rows)
        accepted = sum(r.get("draft_n_accepted",0) for r in rows)
        if "draft-mtp" in spec and "QROX_MTP_SURVEY" in env:
            if draft:
                raise RuntimeError("Survey unexpectedly submitted proposals")
        elif "draft-mtp" in spec and not draft:
            raise RuntimeError("No draft tokens reported")
        generated = sum(r["predicted_n"] for r in rows)
        longest = {} if joint else max(rows, key=lambda r:r["completed_ms"])
        return dict(critical_prompt_ms=longest.get("prompt_ms"), critical_decode_ms=longest.get("predicted_ms"),
                    joint_six=joint, batch=batch, ubatch=args.ubatch,
                    map_experts=env["QROX_MAP_EXPERTS"],
                    trace_io=mode != "base" and "QROX_TRACE" in env and env.get("QROX_TRACE_IO")=="1",
                    down_readahead_requested=mode != "base" and env.get("QROX_READAHEAD")=="down",
                    readahead_requested=mode != "base" and env.get("QROX_READAHEAD")=="1",
                    history_mass=int(env["QROX_HISTORY_MASS"]),
                    prompt_history=int(env["QROX_PROMPT_HISTORY"]),
                    prompt_shared=int(env["QROX_PROMPT_SHARED"]),
                    verify_plan=env["QROX_VERIFY_PLAN"],
                    decode_plan=env["QROX_DECODE_PLAN"],
                    prompt_plan=env["QROX_PROMPT_PLAN"],
                    skip_blocks=env["QROX_SKIP_BLOCKS"],
                    prompt_skip_ffn=env["QROX_PROMPT_SKIP_FFN"],
                    decode_mass=int(env["QROX_DECODE_MASS"]), prompt_experts=int(env["QROX_PROMPT_EXPERTS"]),
                    mode=mode, copy_replay=env["QROX_COPY_REPLAY"]=="1", parallel=len(jobs), seconds=elapsed, peak_rss_kib=peak_rss_kib(server.pid),
                    input_tokens=sum(r["prompt_n"] for r in rows), output_tokens=generated,
                    end_to_end_tps=generated/elapsed, draft_tokens=draft, accepted_tokens=accepted,
                    single_tps=rows[0]["predicted_per_second"] if len(rows)==1 else None,
                    correct=sum(r["correct"] for r in rows) if len(rows)>1 else None,
                    accepted_ratio=accepted/draft if draft else None, timings=rows, command=cmd,
                    native6_gate=env["QROX_NATIVE6_GATE"], native6_tensors=native6,
                    native4=env["QROX_NATIVE4"], native5=env["QROX_NATIVE5"], schedule=env["QROX_DYNAMIC"], pack=env["QROX_PACK"],
                    target_extra_bytes=131072*(2048//32*34 + 4) if mode == "code128" else 0,
                    mtp_vocab_mode=vocab, mtp_head_mode=head, mtp_head_extra_bytes=extra,
                    mtp_index_bytes=4*INDEXED_ROWS.get(vocab, 0),
                    mtp_min=mtp_min if "draft-mtp" in spec else None,
                    mtp_timing="draft-mtp" in spec and "QROX_MTP_TIMING" in env,
                    mtp_backoff="draft-mtp" in spec and env.get("QROX_MTP_BACKOFF")=="1",
                    mtp_backoff_drop="draft-mtp" in spec and env.get("QROX_MTP_BACKOFF")=="1" and env.get("QROX_MTP_BACKOFF_DROP")=="1",
                    mtp_deep_min=env.get("QROX_MTP_DEEP_MIN","0") if "draft-mtp" in spec else None,
                    mtp_later_min=env.get("QROX_MTP_LATER_MIN","0") if "draft-mtp" in spec else None,
                    mtp_prefix=env.get("QROX_MTP_PREFIX","0") if "draft-mtp" in spec else None,
                    mtp_continue=env.get("QROX_MTP_CONTINUE","0") if "draft-mtp" in spec else None,
                    mtp_suffix="draft-mtp" in spec and env.get("QROX_MTP_SUFFIX")=="1" and
                        "QROX_MTP_CALIBRATE" not in env and "QROX_MTP_SURVEY" not in env,
                    mtp_keep_first="draft-mtp" in spec and env.get("QROX_MTP_KEEP_FIRST")=="1",
                    mtp_keep_verify="draft-mtp" in spec and env.get("QROX_MTP_KEEP_VERIFY")=="1",
                    mtp_kept_verify_rows=Path(log.name).read_bytes().count(b"QROX_MTP_KEPT_VERIFY ")
                        if "draft-mtp" in spec and "QROX_MTP_TRACE" in env else None,
                    mtp_kept_rows=Path(log.name).read_bytes().count(b"QROX_MTP_KEPT 1\n")
                        if "draft-mtp" in spec and "QROX_MTP_TRACE" in env else None,
                    mtp_cache_only="draft-mtp" in spec and env.get("QROX_MTP_CACHE_ONLY") in ("1", "kv"),
                    mtp_kv_only="draft-mtp" in spec and env.get("QROX_MTP_CACHE_ONLY")=="kv",
                    mtp_trace="draft-mtp" in spec and "QROX_MTP_TRACE" in env,
                    native_rows=env.get("QROX_NATIVE_ROWS") if mode!="base" else None,
                    native_batch=env.get("QROX_NATIVE_BATCH") if mode!="base" else None,
                    verify_cache=env.get("QROX_VERIFY_CACHE", "off") if mode!="base" else "off",
                    verify_neon_requested=mode!="base" and env.get("QROX_VERIFY_NEON")=="1",
                    verify_fused=mode!="base" and env.get("QROX_VERIFY_DOT")=="1" and env.get("QROX_VERIFY_ROWS")=="1" and env.get("QROX_VERIFY_FUSED")=="1",
                    verify_rows=mode!="base" and env.get("QROX_VERIFY_DOT")=="1" and env.get("QROX_VERIFY_ROWS")=="1",
                    verify_dot=mode!="base" and env.get("QROX_VERIFY_DOT")=="1",
                    reuse_rows=env.get("QROX_REUSE_ROWS","0"),
                    direct_decode=env.get("QROX_DIRECT_DECODE")=="1",
                    q6_shared=env.get("QROX_Q6_SHARED")=="1",
                    q6_factors=env.get("QROX_Q6_FACTORS")=="1",
                    iq_prebias_requested=bool(packediq) and env.get("QROX_IQ_PREBIAS")=="1",
                    iq_pair_requested=bool(packediq) and env.get("QROX_IQ_PREBIAS")=="1" and env.get("QROX_IQ_PAIR")=="1",
                    iq_offset_requested=bool(packediq) and env.get("QROX_IQ_OFFSET")=="1",
                    group_bias_requested=bool(packed or packed4) and env.get("QROX_GROUP_BIAS")=="1"
                        and env.get("QROX_JOIN_SCALES")=="1" and env.get("QROX_FOLD_SUMS")=="1",
                    q5_down_align_requested=bool(packed) and env.get("QROX_ALIGN_WORDS")=="1"
                        and env.get("QROX_JOIN_SCALES")=="1" and env.get("QROX_FOLD_SUMS")=="1",
                    q5_down_prefetch_requested=bool(packed) and env.get("QROX_PAIR_LOOK")=="1"
                        and env.get("QROX_JOIN_SCALES")=="1" and env.get("QROX_FOLD_SUMS")=="1",
                    join_scales=env.get("QROX_JOIN_SCALES")=="1"
                        and env.get("QROX_FOLD_SUMS")=="1" and bool(packed or packed4),
                    fold_sums=env.get("QROX_FOLD_SUMS")=="1" and bool(packed or packed4),
                    pair_factors=env.get("QROX_PAIR_FACTORS")=="1" or env.get("QROX_FOLD_SUMS")=="1",
                    vector_bias=env.get("QROX_VECTOR_BIAS")=="1" and bool(packed or packed4),
                    q8_batch_quant=env.get("QROX_Q8_BATCH_QUANT","0") if packed8 else "0",
                    q8_parallel=env.get("QROX_Q8_PARALLEL","0") if packed8 else "0",
                    q8_fused=bool(packed8) and env.get("QROX_Q8_FUSED")=="1",
                    contiguous=env.get("QROX_CONTIGUOUS","0"), split=env.get("QROX_SPLIT","0"),
                    reuse_q8=env["QROX_REUSE_Q8"] == "1",
                    hc_rows=env["QROX_HC_ROWS"] == "1",
                    qsa_all=env["QROX_QSA_ALL"] == "1",
                    prompt_q4=prompt_q4, prompt_q4_graphs=q4_graphs,
                    prompt_q4_startup=prompt_q4 and b"QROX_PROMPT_Q4_READY " in startup,
                    prompt_q4_bytes=424673280 if prompt_q4 else 0,
                    active_rows=env["QROX_ACTIVE_ROWS"] == "1",
                    ple_cache=env["QROX_PLE_CACHE"] == "1",
                    ple_reuse=env["QROX_PLE_REUSE"] == "1",
                    packed_bf16=packed_bf16, packed_tensors=packed_bf16+packed+packed4+packed6+packed8+packediq, packed_iq4=packediq, packed_q6=packed6, packed_q8=packed8, packed_q4=packed4,
                    expert_width=env["QROX_EXPERT_WIDTH"] if env["QROX_PACK"] == "1" else None,
                    q8_half_requested=env.get("QROX_Q8_HALF","0") if packed8 else "0",
                    q8_six_dual=bool(packed8) and env.get("QROX_Q8_SIX_DUAL") in ("1", "dotpair"),
                    q8_pair=env["QROX_Q8_PAIR"] == "1",
                    q8_verify_split=bool(packed8) and env.get("QROX_Q8_VERIFY_SPLIT")=="1",
                    q8_prefill_dual=prefill_dual_enabled(packed8, env),
                    q8_prefill_packed=prefill_dual_enabled(packed8, env)
                        and env.get("QROX_Q8_PREFILL_DUAL") in ("packed", "panel", "registers", "quad", "quad256", "dotpair"),
                    q8_prefill_registers=prefill_dual_enabled(packed8, env)
                        and env.get("QROX_Q8_PREFILL_DUAL")=="registers",
                    q8_prefill_dotpair=prefill_dual_enabled(packed8, env)
                        and env.get("QROX_Q8_PREFILL_DUAL")=="dotpair",
                    q8_six_dotpair_requested=bool(packed8) and env.get("QROX_Q8_SIX_DUAL")=="dotpair",
                    q8_prefill_quad=prefill_dual_enabled(packed8, env)
                        and env.get("QROX_Q8_PREFILL_DUAL")=="quad",
                    q8_prefill_quad256=prefill_dual_enabled(packed8, env)
                        and env.get("QROX_Q8_PREFILL_DUAL")=="quad256",
                    q8_prefill_panel=prefill_dual_enabled(packed8, env)
                        and env.get("QROX_Q8_PREFILL_DUAL")=="panel",
                    q8_verify_dual=bool(packed8) and env.get("QROX_Q8_VERIFY_DUAL")=="1"
                        and env.get("QROX_Q8_VERIFY_SPLIT")!="1",
                    q8_verify_blocks=(env["QROX_Q8_VERIFY_BLOCKS"] if packed8
                        and env.get("QROX_Q8_VERIFY_BLOCKS") in ("1","two")
                        and env.get("QROX_Q8_VERIFY_SPLIT")!="1" and env.get("QROX_Q8_VERIFY_DUAL")!="1" else "0"),
                    q8_decode_blocks=decode_blocks_enabled(packed8, env),
                    q8_decode_tiles=decode_tiles(packed8, env),
                    q8_four=bool(packed8) and env.get("QROX_Q8_FOUR")=="1"
                        and env.get("QROX_SPLIT")!="1" and env.get("QROX_Q8_DUAL") not in ("1","small"),
                    q8_dual=env.get("QROX_Q8_DUAL","0") if packed8 and env.get("QROX_SPLIT")!="1" else "0",
                    q8_panel=bool(packed8) and env.get("QROX_Q8_PANEL")=="1",
                    q8_interleave=(env.get("QROX_Q8_INTERLEAVE","0") if packed8
                        and env.get("QROX_Q8_PANEL")!="1" and env.get("QROX_Q8_WIDTH")!="4" else "0"),
                    q8_six_dual_requested=bool(packed8) and env.get("QROX_Q8_SIX_DUAL") in ("1", "dotpair"),
                    q8_six=env.get("QROX_Q8_SIX","default") if packed8 else None,
                    q8_width=(4 if env.get("QROX_Q8_WIDTH") == "4" else 8) if packed8 else None)
    finally:
        if prompt_file:
            prompt_file.close()
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def greedy_scores(data):
    scores = data["completion_probabilities"]
    ids = data["tokens"]
    if len(scores) != len(ids) or any(r["id"] != token for r, token in zip(scores, ids)):
        raise RuntimeError("Token probabilities are not aligned")
    return [r["logprob"] for r in scores]


def compare_scores(row, reference, tolerance=1e-5):
    """Compare only identical tokens with identical preceding IDs."""
    scores = row["timings"][0].pop("_scores")
    if reference is None:
        if row["mode"] != "base":
            raise ValueError("Run base first for probability diagnostics")
        reference = scores
    count = min(row["matching_prefix"], len(scores), len(reference))
    diffs = [abs(scores[i]-reference[i]) for i in range(count)]
    row["first_score_shift"] = next((i+1 for i, d in enumerate(diffs) if d>tolerance), None)
    row["max_logprob_delta"] = max(diffs, default=0)
    return reference


def record_prefix(row, baseline):
    """Keep raw IDs in memory only. Compare against the first completed base run."""
    if row["parallel"] == 1:
        ids = row["timings"][0].pop("_ids")
        if baseline is None and row["mode"] == "base":
            baseline = ids
        if baseline is not None:
            row["matching_prefix"] = next((i for i, (a, b) in enumerate(zip(ids, baseline))
                                           if a != b), min(len(ids), len(baseline)))
    return baseline


def last_prefill_ms(row):
    """Estimate when every request has started decoding, including scheduling delays."""
    timings = row.get("timings", [])
    if not timings or any("completed_ms" not in t or "predicted_ms" not in t for t in timings):
        return None
    return max(t["completed_ms"] - t["predicted_ms"] for t in timings)


def compare_modes(grouped, parallel):
    """Print measured medians even for slower or excluded configurations."""
    reference = grouped.get("base", [])
    def median(rows, key):
        return statistics.median(r[key] for r in rows)
    def digest(row):
        key = "token_hash" if parallel == 1 else "text_hash"
        values = tuple(t.get(key) for t in row.get("timings", []))
        return values if len(values) == parallel and all(values) else None
    hashes = {digest(r) for r in reference}
    for mode, rows in grouped.items():
        if not all("critical_prompt_ms" in r for r in rows):
            continue
        fields = [f"B={parallel}", f"mode={mode}", f"runs={len(rows)}"]
        if any(r.get("joint_six") for r in rows):
            fields.append("joint_six=1")
        if any(r.get("verify_plan") for r in rows):
            fields.append("verify_plan=" + "|".join(sorted({r.get("verify_plan") or "none" for r in rows})))
        if any(r.get("decode_plan") for r in rows):
            fields.append("decode_plan=" + "|".join(sorted({r.get("decode_plan") or "none" for r in rows})))
        if any("decode_mass" in r for r in rows):
            fields.append("decode_mass=" + ",".join(map(str, sorted({r.get("decode_mass", 100) for r in rows}))))
        if any(r.get("prompt_skip_ffn") for r in rows):
            fields.append("skip_ffn=" + "|".join(sorted({r.get("prompt_skip_ffn") or "none" for r in rows})))
        if any(r.get("history_mass") for r in rows):
            fields.append("history_mass=" + ",".join(map(str, sorted({r.get("history_mass", 0) for r in rows}))))
        if any(r.get("prompt_history") for r in rows):
            fields.append("prompt_history=" + ",".join(map(str, sorted({r.get("prompt_history", 0) for r in rows}))))
        if any(r.get("prompt_shared") for r in rows):
            fields.append("prompt_shared=" + ",".join(map(str, sorted({r.get("prompt_shared", 0) for r in rows}))))
        elif any(r.get("prompt_plan") for r in rows):
            fields.append("prompt_plan=" + "|".join(sorted({r.get("prompt_plan") or "none" for r in rows})))
        elif any("prompt_experts" in r for r in rows):
            budgets = sorted({r.get("prompt_experts", 8) for r in rows})
            fields.append("prompt_experts=" + ",".join(map(str, budgets)))
        for key in ("single_tps", "seconds", "critical_prompt_ms", "critical_decode_ms"):
            if all(r.get(key) is not None for r in rows):
                fields.append(f"{key}={median(rows,key):.3f}")
        if all("matching_prefix" in r for r in rows):
            fields.append(f"min_prefix={min(r['matching_prefix'] for r in rows)}/128")
        if parallel == 6:
            if any("retrieved_docs" in r for r in rows):
                fields.append(f"retrieved_docs={rows[0].get('retrieved_docs', 0)}/6")
            if all(r.get("input_tokens") is not None for r in rows):
                fields.append("input_tokens=" + ",".join(map(str, sorted({r["input_tokens"] for r in rows}))))
            prefill = [last_prefill_ms(r) for r in rows]
            if None not in prefill:
                fields.append(f"estimated_last_prefill_ms={statistics.median(prefill):.3f}")
            fields.append(f"min_correct={min(r['correct'] for r in rows)}/30")
        if len(hashes)==1 and None not in hashes and all(digest(r) for r in rows):
            matched = sum(digest(r) in hashes for r in rows)
            if parallel == 6:
                expected = next(iter(hashes))
                same = sum(a == b for r in rows for a, b in zip(digest(r), expected))
                fields.append(f"exact_texts={same}/{parallel * len(rows)}")
            fields.append(f"exact_runs={matched}/{len(rows)}")
        if all(r.get("peak_rss_kib") is not None for r in rows):
            rss = median(rows, "peak_rss_kib")
            fields.append(f"rss_gib={rss/2**20:.3f}")
            if reference and all(r.get("peak_rss_kib") is not None for r in reference):
                delta = (rss-median(reference, "peak_rss_kib"))/2**20
                fields.append(f"delta_gib={delta:+.3f}")
        print(" ".join(fields))


def check_prompt_q4(log):
    if log.count(b"QROX_PROMPT_Q4_READY 30 424673280\n") != 1:
        raise RuntimeError("Expected 30 host Q8 fused QKV matrices for --prompt-q4")
    counts = [int(line.split()[2]) for line in log.splitlines()
              if line.startswith(b"QROX_OP MM_q4_0_2048x12288 ")]
    if not counts or any(n != 30 for n in counts):
        raise RuntimeError("Missing or incomplete Q4 prompt projection graph")
    return len(counts)


def select(results):
    """Rank modes independently. Require every extraction run to score 30/30."""
    for parallel in (1, 6):
        grouped = {}
        for r in results:
            if r["parallel"] == parallel:
                grouped.setdefault(r["mode"], []).append(r)
        if not grouped:
            continue
        if len({r.get("joint_six", False) for rows in grouped.values() for r in rows}) > 1:
            raise ValueError("Compare joint and independent submissions separately")
        if parallel == 6 and len({r.get("retrieved_docs", 0) for rows in grouped.values() for r in rows}) > 1:
            raise ValueError("Compare full prompts and different retrieval counts separately")
        compare_modes(grouped, parallel)
        for mode, rows in list(grouped.items()):
            if any(r.get("verify_plan") or r.get("decode_plan") or r.get("decode_mass", 100) < 100 for r in rows):
                print(f"{mode} uses approximate decode routing. Excluded from ranking.")
                del grouped[mode]
            elif any(r.get("prompt_q4") for r in rows):
                print(f"{mode} uses Q4 prompt projections. Excluded from ranking.")
                del grouped[mode]
            elif any(r.get("skip_blocks") for r in rows):
                print(f"{mode} skips whole model blocks. Excluded from ranking.")
                del grouped[mode]
            elif any(r.get("prompt_skip_ffn") for r in rows):
                print(f"{mode} skips prompt FFN layers. Excluded from ranking.")
                del grouped[mode]
            elif any(r.get("prompt_history") or r.get("prompt_shared") or r.get("prompt_plan") or r.get("prompt_experts", 8) < 8 for r in rows):
                print(f"{mode} uses approximate prompt routing. Excluded from ranking.")
                del grouped[mode]
        for mode in (SCREENED | {"code128"}).intersection(grouped):
            print(f"{mode} uses approximate greedy logits. Excluded from ranking.")
            del grouped[mode]
        if not grouped:
            continue
        if any(r.get("alternate_weights") for rows in grouped.values() for r in rows):
            print("Experimental weight comparison only. Excluded from same-model speed ranking.")
            continue
        metric = "single_tps" if parallel == 1 else "seconds"
        references = {r["timings"][0]["token_hash"] for r in grouped.get("base", [])} if parallel==1 else set()
        def eligible(rows):
            if parallel==6:
                return all(r["correct"]==30 for r in rows)
            if rows[0]["mode"] in MAP_MODES and not references:
                return False
            return not references or (len(references)==1 and
                all(r["timings"][0]["token_hash"] in references for r in rows))
        scores = {m: statistics.median(r[metric] for r in rows)
                  for m, rows in grouped.items()
                  if eligible(rows)}
        for m in grouped.keys()-scores.keys():
            print(f"B={parallel} excluded={m} output check failed")
        if not scores:
            print("No eligible mode", parallel)
            continue
        best = (max if parallel == 1 else min)(scores, key=scores.get)
        print(f"B={parallel} best={best} {metric}={scores[best]:.3f}")
        if "base" in scores:
            factor = scores[best] / scores["base"]
            gain = factor if parallel == 1 else 1/factor
            target = scores["base"] * (4 if parallel == 1 else 0.25)
            print(f"vs base {gain:.3f}x target={target:.3f} remaining={max(1,4/gain):.3f}x")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--candidate-model", type=Path,
                   help="Experimental weights for non-base modes only. Requires base first.")
    p.add_argument("cases", type=Path)
    p.add_argument("--modes", nargs="+", choices=["code128",*MAP_MODES,*sorted(HEAD_ONLY),*EPYC_MODES,*NATIVE_MODES,"base","qrox","dense","body","combined","q4only","body4","dense4","q6only","body6","dense6","pack6","mixed","all4","selective4","pack","pack4","dynamic","hybrid","copy4","copy8","copy16","hint16","hint48","replay","adaptive","adaptive7","adaptive-mtp","cascade","mtp1","mtp2","mtp3","mtp4","mtp7"],
                   default=["base","qrox","pack","mtp2","mtp4"])
    p.add_argument("--probe-scores", action="store_true",
                   help="Compare greedy log probabilities with base, without speed ranking")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--six-only", action="store_true", help="Only run the six concurrent extraction requests")
    subset.add_argument("--single-only", action="store_true", help="Only run the 128-token generation check")
    p.add_argument("--no-checkpoints", action="store_true",
                   help="Disable context snapshots for independent prompts on both servers")
    p.add_argument("--key-lookup", action="store_true",
                   help="Retrieve one independent keyed record per document when unambiguous")
    p.add_argument("--low-memory", action="store_true", help="Disable weight repacking and startup warmup")
    p.add_argument("--expert-width", choices=("4","6","8","auto","hybrid","pairs","tiles6","tail4","down6","skew"), default="4",
                   help="Maximum tokens sharing an Expert projection for batches above 8")
    p.add_argument("--pair-q8", action="store_true", help="Group scales for consecutive Q8_0 blocks in dense modes")
    p.add_argument("--reuse-q8", action="store_true", help="Compact identical F32 input rows for native Q8_0 prefill")
    p.add_argument("--hc-rows", action="store_true", help="Balance HC RMS rows and vectorize identity residual updates")
    p.add_argument("--qsa-all", action="store_true", help="Skip QSA query scoring when all visible pools fit in top-k")
    p.add_argument("--prompt-q4", action="store_true", help="Experimental Q4_0 fused QKV for prompt graphs (host Q8 weights, adds 405 MiB, enables type tracing)")
    p.add_argument("--active-rows", action="store_true", help="Parallelize masked prompt output clearing and skip unused Expert down inputs")
    p.add_argument("--ple-cache", action="store_true", help="Cache native BF16 PLE projections across batches for one immutable model (implies --ple-reuse)")
    p.add_argument("--ple-reuse", action="store_true", help="Reuse identical BF16 PLE inputs in prefill")
    p.add_argument("--bf16", action="store_true", help="Repack BF16 projections for non-base modes on AVX-512 BF16")
    p.add_argument("--with-body", action="store_true", help="Add Q8_0 except output to packed Expert modes")
    p.add_argument("--dense-spec", action="store_true")
    p.add_argument("--copy-key-size", type=int, choices=range(1,17), default=3)
    p.add_argument("--pack-copy", action="store_true")
    p.add_argument("--pack-mtp", action="store_true")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--verify-plan", type=decode_plan,
                   help="Approximate 2-5 token MTP verification with a 40-digit per-layer expert budget")
    p.add_argument("--decode-plan", type=decode_plan,
                   help="Approximate one-token decode with a 40-digit per-layer expert budget")
    p.add_argument("--decode-mass", type=int, choices=(70, 80, 90, 95, 100), default=100,
                   help="Retain this percentage of top-eight Qwen4 router mass during decode (approximate)")
    p.add_argument("--skip-blocks", type=skip_blocks,
                   help="Approximate Qwen4 only: omit fixed blocks 1..38 throughout prefill and generation")
    p.add_argument("--prompt-skip-ffn", type=ffn_layers, default=None,
                   help="Approximate Qwen4 prefill by skipping FFNs in comma-separated layers 0..38")
    p.add_argument("--history-mass", type=int, choices=(40, 50, 60), default=0,
                   help="With --prompt-history, restore missing routes up to this percentage of router weight")
    routing = p.add_mutually_exclusive_group()
    routing.add_argument("--prompt-history", type=int, choices=(1, 2, 3, 4), default=0,
                         help="Experimental approximate prefill, reuse top N within each sequence prefix per microbatch")
    routing.add_argument("--prompt-shared", type=int, choices=(1, 2, 3, 4), default=0,
                         help="Experimental batch-dependent prefill, keep top N and reuse their union up to rank 6")
    routing.add_argument("--prompt-plan", type=prompt_plan,
                         help="Approximate Qwen4 prompt routing with 40 layer budgets, e.g. 2468 repeated ten times")
    routing.add_argument("--prompt-experts", type=int, choices=(4, 6, 8), default=8,
                   help="Approximate Qwen4 prompt batches with fewer experts (base always uses 8)")
    p.add_argument("--trace-io", action="store_true",
                   help="Log per-graph timings and process I/O for patched modes, including EPYC presets")
    p.add_argument("--joint-six", action="store_true",
                   help="Submit six independent prompts in one completion request with batch capacity >=8192")
    p.add_argument("--ubatch", type=int, default=512)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("build/workload"))
    p.add_argument("--mtp-deep-min", type=float,
                   help="Additional probability floor for third and later greedy MTP tokens")
    p.add_argument("--mtp-later-min", type=float,
                   help="Additional probability floor for second and later greedy MTP tokens")
    p.add_argument("--mtp-survey", action="store_true",
                   help="Profile all mtp4 or mtp7 positions without submitting drafts. Logs contain token IDs")
    p.add_argument("--mtp-calibrate", action="store_true",
                   help="Log raw candidate IDs locally and summarize greedy MTP hits by confidence")
    p.add_argument("--mtp-min", type=float, default=None,
                   help="Drop MTP candidates below this probability before verification")
    p.add_argument("--mtp-suffix", action="store_true",
                   help="Extend confident greedy MTP drafts with a matching history suffix")
    p.add_argument("--mtp-keep-verify", action="store_true",
                   help="Reuse the first draft KV row during single-sequence MTP verification")
    p.add_argument("--mtp-kv-only", action="store_true",
                   help="Only update K/V and index caches on masked Qwen4 MTP replay")
    p.add_argument("--mtp-prefix", type=float,
                   help="Stop extending a draft below this cumulative probability")
    p.add_argument("--hint-schema", type=Path, help="JSON with record regex and response template for hint16/48")
    args = p.parse_args()
    if args.history_mass and not args.prompt_history:
        p.error("--history-mass requires --prompt-history")
    if set(args.modes) & HINT_MODES:
        if not args.hint_schema or not args.six_only or not args.joint_six:
            p.error("hint modes require --hint-schema --six-only --joint-six")
        args.hint_schema = json.loads(args.hint_schema.read_text())
    if args.skip_blocks and any(drafting(m)[0] for m in args.modes):
        p.error("--skip-blocks requires non-speculative modes")
    if args.decode_plan and (not args.single_only or args.decode_mass != 100 or any(drafting(m)[0] for m in args.modes)):
        p.error("--decode-plan requires non-speculative --single-only with --decode-mass 100")
    if args.decode_mass < 100 and any(drafting(m)[0] for m in args.modes):
        p.error("--decode-mass below 100 requires non-speculative modes")
    if args.mtp_survey:
        if (not args.single_only or args.modes not in (["mtp4"], ["mtp7"]) or args.mtp_calibrate
                or any(x is not None for x in (args.mtp_min, args.mtp_later_min, args.mtp_deep_min, args.mtp_prefix))):
            p.error("--mtp-survey requires --single-only --modes mtp4 or mtp7 without calibration or cutoffs")
        args.mtp_min = 0.0
    if args.mtp_deep_min is not None and not 0 < args.mtp_deep_min <= 1:
        p.error("--mtp-deep-min must be in (0,1]")
    if args.mtp_later_min is not None and not 0 < args.mtp_later_min <= 1:
        p.error("--mtp-later-min must be in (0,1]")
    if args.mtp_suffix and args.mtp_calibrate:
        p.error("--mtp-suffix cannot calibrate copied tokens")
    if (args.verify_plan or args.mtp_keep_verify or args.mtp_suffix) and (args.mtp_survey or not args.single_only or not any(
            mode != "base" for mode in args.modes) or any(
            drafting(mode, args.copy_key_size)[0] != ["draft-mtp"] for mode in args.modes if mode != "base")):
        option = "--verify-plan" if args.verify_plan else "--mtp-suffix" if args.mtp_suffix else "--mtp-keep-verify"
        p.error(f"{option} requires --single-only and MTP-only drafting without survey")
    if args.mtp_calibrate and (not args.single_only or any(
            drafting(mode, args.copy_key_size)[0] != ["draft-mtp"] for mode in args.modes if mode != "base")):
        p.error("--mtp-calibrate requires --single-only and MTP-only drafting")
    if args.mtp_prefix is not None and not 0 < args.mtp_prefix <= 1:
        p.error("--mtp-prefix must be in (0,1]")
    if args.mtp_min is not None and not 0 <= args.mtp_min <= 1:
        p.error("--mtp-min must be in [0,1]")
    if args.candidate_model and (not args.candidate_model.is_file() or
                                 args.modes[0] != "base" or len(args.modes) < 2):
        p.error("--candidate-model requires an existing file and base followed by candidate modes")
    if args.probe_scores and (not args.single_only or args.modes[0] != "base"):
        p.error("--probe-scores requires --single-only and base first")
    if "code128" in args.modes and (args.probe_scores or not args.single_only):
        p.error("code128 requires --single-only and no score probe")
    if args.low_memory and MAP_MODES.keys() & set(args.modes):
        p.error("Selective expert mapping requires repacking enabled")
    if VERIFY_HEAD.intersection(args.modes) and (os.getenv("QROX_MTP_VOCAB") not in INDEXED_ROWS or
                                                  os.getenv("QROX_MTP_HEAD","0") != "0"):
        p.error("Verification heads require an indexed Q8 draft vocabulary such as QROX_MTP_VOCAB=ctxcode")
    if (HEAD_ONLY | SCREENED).intersection(args.modes):
        if args.low_memory or args.probe_scores or not args.single_only:
            p.error("Head experiments require --single-only with repacking and no score probe")
    cases = json.loads(args.cases.read_text())
    batches = [] if args.six_only else [[{"prompt":cases["single"]}]]
    if not args.single_only:
        docs = cases.get("docs", [])
        if len(docs)!=6 or any(not isinstance(d["expected"],dict) or len(d["expected"])!=5 for d in docs):
            p.error("Expected six prompts with five JSON fields each")
        batches.append(docs)
    if min(args.ctx,args.limit,args.threads,args.ubatch,args.runs)<1 or not args.model.is_file():
        p.error("Check model and positive options")
    if len(set(args.modes)) != len(args.modes):
        p.error("Specify unique modes")
    if args.bf16:
        cpu = Path("/proc/cpuinfo")
        if args.low_memory or not cpu.exists() or "avx512_bf16" not in cpu.read_text().split():
            p.error("--bf16 requires Linux AVX-512 BF16 and repacking enabled")
    if args.prompt_q4 and any(kernel_options(args, m)["QROX_Q8"] == "1" for m in args.modes):
        p.error("--prompt-q4 needs native Q8 projections. Choose a mode without dense repacking.")
    if any(kernel_options(args, m)[key] == "1" for m in args.modes for key in ("QROX_PACK", "QROX_Q8")):
        if args.low_memory:
            p.error("--low-memory disables repacking. Select modes without packed weights.")
        cpu = Path("/proc/cpuinfo")
        if not cpu.exists() or "avx512_vnni" not in cpu.read_text().split():
            p.error("Pack requires Linux AVX-512 VNNI. Use --modes base qrox mtp2 mtp4 elsewhere.")
    for mode in args.modes:
        spec, options = drafting(mode, args.copy_key_size)
        if "ngram-simple" in spec and args.copy_key_size > int(options[3]):
            p.error(f"--copy-key-size exceeds draft length for {mode}")
    baseline = scores = None
    results = []
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"results.jsonl").open("x") as out:
        for i in range(args.runs):
            for mode in (args.modes if i%2==0 else reversed(args.modes)):
                for jobs in batches:
                    selected = jobs
                    if args.key_lookup and len(jobs) == 6:
                        from key_lookup import lookup
                        started = time.monotonic()
                        selected = [dict(d, prompt=lookup(d["prompt"], **d["lookup"])) if d.get("lookup") else d
                                    for d in jobs]
                        retrieved = sum(a["prompt"] != b["prompt"] for a,b in zip(jobs, selected))
                        lookup_seconds = time.monotonic() - started
                    with (args.out/f"{mode}-{i}-{len(jobs)}.log").open("x") as log:
                        run_args = args
                        if args.candidate_model and mode != "base":
                            run_args = argparse.Namespace(**dict(vars(args), model=args.candidate_model))
                        row=measure(run_args,mode,selected,log)
                        if args.candidate_model:
                            row["alternate_weights"] = mode != "base"
                    if args.key_lookup and len(jobs) == 6:
                        row.update(retrieved_docs=retrieved, lookup_seconds=lookup_seconds)
                        row["seconds"] += lookup_seconds
                        row["end_to_end_tps"] = row["output_tokens"] / row["seconds"]
                    if args.mtp_survey:
                        from mtp_survey import summary
                        with Path(log.name).open(errors="replace") as trace:
                            row["survey"] = summary(trace, row["input_tokens"], row["timings"][0]["_ids"], int(mode[-1]))
                    if args.mtp_calibrate and mode != "base":
                        from mtp_calibration import calibration
                        with Path(log.name).open(errors="replace") as trace:
                            row["calibration"] = calibration(trace, row["input_tokens"], row["timings"][0]["_ids"])
                    baseline = record_prefix(row, baseline)
                    if args.probe_scores:
                        scores = compare_scores(row, scores)
                    results.append(row)
                    print(json.dumps(dict(row,run=i)),file=out,flush=True)
                    print({k:v for k,v in row.items() if k not in ("timings","command","survey")}, flush=True)
    if not args.probe_scores and not args.mtp_survey:
        select(results)


if __name__=="__main__":
    main()
