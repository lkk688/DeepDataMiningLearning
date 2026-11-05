#!/usr/bin/env python3
"""stdin/stdout and call-based grader for the problem sets of lib/cp/prep_stdio.py (nemo_*, lcb), host side.

Python submissions are graded by lib/cp/lcb_runner.py inside long-lived agentrl/py-judge:0 containers
(configs/cp/Dockerfile.py; --network none, cpu/mem/pid caps), which calls LiveCodeBench's testing_util.run_test
exactly as NeMo Gym's code_gen server does (unit_test_timeout_secs 10). Two modes:
  official   stop at the first failing test; reward = 1 iff all tests pass (NeMo Gym / LCB semantics)
  per_test   every test gets a verdict; partial credit = fraction of tests passed
Code extraction follows LCB's OpenAIChat style (NeMo Gym extract_code): the block between the last two ``` lines.

  python stdio_grade.py validate [--set nemo_val] [--workers 16]   # vs NeMo Gym's reward for gpt-4.1 responses
  python stdio_grade.py grade --set lcb --id abc301_a --code sol.py [--mode per_test]
"""
import argparse, gzip, json, os, sys, threading, time, uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ioi_grade import A, Pool, dexec  # noqa: E402

STDIO = A / "data/cp/stdio"
CODE_DIR = Path(__file__).resolve().parent            # lib/cp, mounted read-only at /cp
IMAGE = os.environ.get("PY_JUDGE_IMAGE", "agentrl/py-judge:0")
TIMEOUT = 10                                          # NeMo Gym code_gen unit_test_timeout_secs


def extract_code(text):  # NeMo Gym lcb_integration.extraction_utils.extract_code, LMStyle.OpenAIChat
    lines = (text or "").split("\n")
    idx = [i for i, l in enumerate(lines) if "```" in l]
    if len(idx) < 2:
        return ""
    return "\n".join(lines[idx[-2] + 1: idx[-1]])


def load_tests(set_, pid):
    with gzip.open(STDIO / set_ / "tests" / f"{pid}.json.gz", "rt") as f:
        return json.load(f)


def make_pool(n, cpus=1, memory="6g"):
    return Pool(n, A / "runs/cp/judge_scratch", cpus=cpus, memory=memory, image=IMAGE,
                mounts=[f"{CODE_DIR}:/cp:ro"])


def grade(pool, code, inputs, outputs, fn_name=None, mode="official", timeout=TIMEOUT, budget=90):
    """-> {"results": [...], "passed", "total", "reward" (all pass), "frac" (passed / total), "meta"}"""
    n = len(inputs)
    if not code:
        return {"results": [], "passed": 0, "total": n, "reward": 0.0, "frac": 0.0, "meta": {"error": "no code"}}
    job = pool.scratch / f"job-{uuid.uuid4().hex[:12]}.json"
    job.write_text(json.dumps({"code": code, "inputs": inputs, "outputs": outputs, "fn_name": fn_name,
                               "timeout": timeout, "mode": mode, "budget": budget}))
    wall = ((timeout + 1) * n + 30) if mode == "official" else budget + 2 * (timeout + 6) + 30
    try:
        with pool.get() as box:
            rc, out, err = dexec(box, f"python3 /cp/lcb_runner.py < /scratch/{job.name}", wall)
    finally:
        job.unlink(missing_ok=True)
    try:
        r = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        r = {"results": [-1] * n, "meta": {"error": f"runner failed rc={rc}: {err[-500:]}"}}
    res = r["results"]
    passed = sum(1 for x in res if x is True)
    return {"results": res, "passed": passed, "total": n, "reward": float(len(res) == n and passed == n),
            "frac": passed / n if n else 0.0, "meta": r.get("meta", {})}


def validate(a):
    rows = [json.loads(l) for l in open(STDIO / a.set / "problems.jsonl")]
    rows = [r for r in rows if "ref_reward" in r][: a.limit or None]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    pool = make_pool(a.workers)
    lock, recs = threading.Lock(), []

    def one(r):
        t = load_tests(a.set, r["id"])
        t0 = time.time()
        g = grade(pool, extract_code(r["ref_response"]), t["inputs"], t["outputs"], r.get("func_name"))
        rec = {"id": r["id"], "testtype": r["testtype"], "ref_reward": r["ref_reward"], "reward": g["reward"],
               "passed": g["passed"], "total": g["total"], "wall": round(time.time() - t0, 1),
               "error": g["meta"].get("error"), "error_code": g["meta"].get("error_code")}
        with lock:
            recs.append(rec)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    out.write_text("")
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, rows))
    finally:
        pool.close()
    agree = sum(r["reward"] == r["ref_reward"] for r in recs)
    conf = Counter((r["ref_reward"], r["reward"]) for r in recs)
    by = Counter((r["testtype"], r["reward"] == r["ref_reward"]) for r in recs)
    print(f"{a.set}: {len(recs)} gpt-4.1 responses; reward agrees with NeMo Gym {agree}/{len(recs)} "
          f"({agree / max(len(recs), 1):.1%}); (ref, ours) {dict(conf)}; by type {dict(by)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("validate"); v.add_argument("--set", default="nemo_val"); v.add_argument("--workers", type=int, default=16)
    v.add_argument("--limit", type=int); v.add_argument("--out", default=str(A / "runs/cp/stdio_validate.jsonl"))
    g = sp.add_parser("grade"); g.add_argument("--set", required=True); g.add_argument("--id", required=True)
    g.add_argument("--code", required=True); g.add_argument("--mode", default="official", choices=["official", "per_test"])
    a = ap.parse_args()
    if a.cmd == "validate":
        validate(a)
    else:
        row = next(json.loads(l) for l in open(STDIO / a.set / "problems.jsonl") if json.loads(l)["id"] == a.id)
        t = load_tests(a.set, a.id)
        pool = make_pool(1)
        try:
            r = grade(pool, Path(a.code).read_text(), t["inputs"], t["outputs"], row.get("func_name"), a.mode)
        finally:
            pool.close()
        print(json.dumps({k: r[k] for k in ("passed", "total", "reward", "frac")}), r["meta"].get("error_message", ""))


if __name__ == "__main__":
    main()
