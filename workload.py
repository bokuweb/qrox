"""Replay one generation prompt and six JSON extraction prompts against local CPU servers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import urlopen, Request
from urllib.error import URLError


def score(content, expected):
    try:
        obj = json.loads(content)
    except ValueError:
        return 0
    if not isinstance(obj, dict):
        return 0
    return sum(k in obj and type(obj[k]) is type(v) and obj[k] == v for k, v in expected.items())


def measure(args, mode, jobs, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    variant = "base" if mode == "base" else "qrox"
    cmd = [f"build/{variant}/bin/llama-server", "-m", str(args.model), "-ngl", "0",
           "--host", "127.0.0.1", "--port", str(port), "-np", str(len(jobs)),
           "-c", str(args.ctx * len(jobs)), "-t", str(args.threads), "-tb", str(args.threads),
           "-ub", str(args.ubatch), "-b", str(max(2048, args.ubatch))]
    if mode.startswith("mtp"):
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", mode[3:]]
    env = dict(os.environ, QROX_PACK=str(int(mode == "pack" or args.pack_mtp and mode.startswith("mtp"))))
    server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

    def request(job):
        body = dict(prompt=job["prompt"], temperature=0, seed=42, cache_prompt=False,
                    n_predict=args.limit if len(jobs)>1 else 128, ignore_eos=len(jobs)==1)
        req = Request(root+"/completion", json.dumps(body).encode(), {"Content-Type":"application/json"})
        with urlopen(req, timeout=3600) as res:
            data = json.load(res)
        stats = data["timings"]
        if data.get("truncated") or stats["cache_n"]:
            raise RuntimeError("Truncated context or unexpected prompt cache hit")
        if len(jobs)>1:
            stats["correct"] = score(data["content"], job["expected"])
        elif stats["predicted_n"] != 128:
            raise RuntimeError("Incomplete single generation")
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
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            start = time.monotonic()
            rows = list(pool.map(request, jobs))
            elapsed = time.monotonic()-start
        draft = sum(r.get("draft_n",0) for r in rows)
        accepted = sum(r.get("draft_n_accepted",0) for r in rows)
        if mode.startswith("mtp") and not draft:
            raise RuntimeError("No draft tokens reported")
        return dict(mode=mode, parallel=len(jobs), seconds=elapsed,
                    single_tps=rows[0]["predicted_per_second"] if len(rows)==1 else None,
                    correct=sum(r["correct"] for r in rows) if len(rows)>1 else None,
                    accepted_ratio=accepted/draft if draft else None, timings=rows, command=cmd,
                    pack=env["QROX_PACK"])
    finally:
        server.terminate()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("--modes", nargs="+", choices=["base","qrox","pack","mtp1","mtp2","mtp3","mtp4"],
                   default=["base","qrox","pack","mtp2","mtp4"])
    p.add_argument("--pack-mtp", action="store_true")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ubatch", type=int, default=512)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("build/workload"))
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())
    docs = cases["docs"]
    if len(docs)!=6 or any(not isinstance(d["expected"],dict) or len(d["expected"])!=5 for d in docs):
        p.error("Expected six prompts with five JSON fields each")
    if min(args.ctx,args.limit,args.threads,args.ubatch,args.runs)<1 or not args.model.is_file():
        p.error("Check model and positive options")
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/"results.jsonl").open("x") as out:
        for i in range(args.runs):
            for mode in (args.modes if i%2==0 else reversed(args.modes)):
                for jobs in ([{"prompt":cases["single"]}],docs):
                    with (args.out/f"{mode}-{i}-{len(jobs)}.log").open("x") as log:
                        row=measure(args,mode,jobs,log)
                    print(json.dumps(dict(row,run=i)),file=out,flush=True)
                    print({k:v for k,v in row.items() if k not in ("timings","command")}, flush=True)


if __name__=="__main__":
    main()
