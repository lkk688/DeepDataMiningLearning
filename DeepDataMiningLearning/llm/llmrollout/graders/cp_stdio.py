#!/usr/bin/env python3
"""Graders cp_stdio and cp_remote: stdin/stdout and call-based Python problems (harness/prep_stdio.py sets: nemo_*, lcb).

Python submissions are graded by lcb_runner.py inside long-lived agentrl/py-judge:0 containers
(harness/docker/Dockerfile.py-judge; --network none, cpu/mem/pid caps), which calls LiveCodeBench's testing_util.run_test
exactly as NeMo Gym's code_gen server does (unit_test_timeout_secs 10). Two modes:
  official   stop at the first failing test; reward = 1 iff all tests pass (NeMo Gym / LCB semantics)
  per_test   every test gets a verdict; partial credit = fraction of tests passed
Code extraction follows LCB's OpenAIChat style (NeMo Gym extract_code): the block between the last two ``` lines.

A row names its problem with cp_set and cp_id (and func_name for call-based problems); the tests are read from
$AGENTRL_ROOT/data/cp/stdio/<set>/tests/<id>.json.gz. cp_remote sends the same job to judge_server.py over HTTP
(RL training, where every rollout's environment is its own process).

  python cp_stdio.py validate [--set nemo_val] [--workers 16]   # vs NeMo Gym's reward for gpt-4.1 responses
  python cp_stdio.py grade --set lcb --id abc301_a --code sol.py [--mode per_test]
"""
import argparse, gzip, json, os, sys, threading, time, uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_pool import A, Pool, dexec  # noqa: E402

STDIO = A / "data/cp/stdio"
CODE_DIR = Path(__file__).resolve().parent            # graders/, mounted read-only at /cp (lcb_runner.py)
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
    return Pool(n, A / "runs/cp/judge_scratch", IMAGE, cpus=cpus, memory=memory, mounts=[f"{CODE_DIR}:/cp:ro"])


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


def _result(g, grader):
    """stdio grade() dict -> the Grade dict of graders/__init__.py."""
    infra = str(g["meta"].get("error") or "") if str(g["meta"].get("error", "")).startswith("runner failed") else ""
    full = g["reward"] == 1.0 and not infra
    return {"reward": float(full), "resolved": full, "frac": 0.0 if infra else g["frac"], "passed": g["passed"],
            "total": g["total"], "detail": infra[:2000] or f"passed {g['passed']}/{g['total']} hidden tests",
            "infra": infra[:300], "grader": grader}


class StdioGrader:
    """Hidden tests in a local pool of judge containers (one pool per process, made at the first grade)."""
    answer_file = "/work/solution.py"

    def __init__(self, name="cp_stdio", judges=8, mode="per_test", budget_s=90, **_):
        self.name, self.judges, self.mode, self.budget = name, int(judges), mode, float(budget_s)
        self._pool, self._lock = None, threading.Lock()

    def pool(self):
        # rollouts grade from many threads; without the lock every thread that graded first built its own pool
        # (2026-10-10: 28 worker threads -> 448 judge containers on one GPU's run)
        with self._lock:
            if self._pool is None:
                self._pool = make_pool(self.judges)
            return self._pool

    def grade(self, instance, answer):
        t = load_tests(instance["cp_set"], instance["cp_id"])
        g = grade(self.pool(), answer.decode("utf-8", "replace"), t["inputs"], t["outputs"], instance.get("func_name"),
                  mode=self.mode, budget=self.budget)
        return _result(g, self.name)

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool = None


class RemoteGrader:
    """The same grading through judge_server.py /grade (url), retried; a service fault is an infra result."""
    answer_file = "/work/solution.py"

    def __init__(self, name="cp_remote", url="", mode="per_test", budget_s=90, tries=3, **_):
        if not url:
            raise ValueError("grader cp_remote needs url (judge_server.py)")
        self.name, self.url, self.mode, self.budget, self.tries = name, url.rstrip("/"), mode, float(budget_s), tries

    def grade(self, instance, answer):
        import urllib.request
        item = {"set": instance["cp_set"], "id": instance["cp_id"], "code": answer.decode("utf-8", "replace")}
        body = json.dumps({"items": [item], "mode": self.mode, "budget": self.budget}).encode()
        err = None
        for k in range(self.tries):
            try:
                req = urllib.request.Request(self.url + "/grade", data=body, headers={"Content-Type": "application/json"})
                r = json.loads(urllib.request.urlopen(req, timeout=900).read())["results"][0]
                if str(r.get("error") or "").startswith("judge:"):
                    raise RuntimeError(r["error"])
                return _result({"passed": r["passed"], "total": r["total"], "frac": r["frac"],
                                "reward": 1.0 if r["full"] else 0.0, "meta": {"error": r.get("error")}}, self.name)
            except Exception as e:  # noqa: BLE001 - retried, then reported as an infra fault (masked, not a false 0)
                err = e
                time.sleep(5 * (k + 1))
        return _result({"passed": 0, "total": 0, "frac": 0.0, "reward": 0.0,
                        "meta": {"error": f"runner failed: judge service {err!r}"}}, self.name)

    def close(self):
        pass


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
