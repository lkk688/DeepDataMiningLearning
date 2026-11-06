#!/usr/bin/env python3
"""Runs INSIDE the judge container (agentrl/py-judge:0): grade one Python submission on stdin or call-based tests with
LiveCodeBench's testing_util.run_test (lcb_testing_util.py, vendored unchanged), as NeMo Gym's code_gen server does.

Every run_test call happens in a forked child: run_test calls reliability_guard(), which disables os/shutil/
subprocess functions in the calling process, so a process can only grade once.

  mode "official":  one run_test over all tests, stopping at the first failure; child killed after
                    (timeout + 1) * n_tests + 5 s (check_correctness in NeMo Gym). reward = all tests pass.
  mode "per_test":  one run_test per test, so every test gets a verdict (the fraction passed is a partial credit);
                    child killed after timeout + 6 s; once "budget" seconds (default 90) are spent, the remaining
                    tests count as time limit exceeded (-3), so one slow submission cannot stall a rollout.

Job JSON on stdin: {"code", "inputs", "outputs", "fn_name" (null for stdin), "timeout", "mode"}.
Prints one JSON line: {"results": [True | -1 compile | -2 WA | -3 TLE | -4 RE, ...], "meta": {...}}.
"""
import json
import multiprocessing
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcb_testing_util import run_test  # noqa: E402


def _child(sample, code, timeout, q):
    try:
        res, meta = run_test(sample, test=code, debug=False, timeout=timeout)
        q.put((res, meta))
    except BaseException as e:  # noqa: BLE001 - reported as a runtime error of the submission
        q.put(([-4], {"error": repr(e)[:500], "error_code": -4}))


def run_once(inputs, outputs, fn_name, code, timeout, kill_after):
    # run_test takes the parsed in_outs dict (NeMo Gym's check_correctness json-loads it in the parent)
    sample = {"inputs": inputs, "outputs": outputs, "fn_name": fn_name}
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_child, args=(sample, code, timeout, q))
    p.start()
    p.join(timeout=kill_after)
    if p.is_alive():
        p.kill(); p.join()
    try:
        res, meta = q.get_nowait()
    except Exception:  # noqa: BLE001 - child killed or crashed without reporting: global timeout
        return [-1] * len(inputs), {"error": "global timeout", "error_code": -3}
    return res, meta


def main():
    job = json.loads(sys.stdin.read())
    ins, outs, fn, code, t = job["inputs"], job["outputs"], job.get("fn_name"), job["code"], int(job["timeout"])
    if job.get("mode", "official") == "official":
        res, meta = run_once(ins, outs, fn, code, t, (t + 1) * len(ins) + 5)
    else:
        res, meta = [], {"per_test": []}
        budget, t0 = float(job.get("budget", 90)), time.time()
        for i, o in zip(ins, outs):
            if time.time() - t0 > budget:  # a slow submission: the tests left are counted as time limit exceeded
                res.append(-3); meta["per_test"].append({"error_code": -3, "error_message": "grading budget"})
                continue
            r, m = run_once([i], [o], fn, code, t, t + 6)
            res.append(r[0] if r else -1)
            meta["per_test"].append({k: m.get(k) for k in ("error_code", "error_message") if k in m})
    print(json.dumps({"results": [bool(x) if x is True else x for x in res], "meta": meta}, default=str))


if __name__ == "__main__":
    multiprocessing.set_start_method("fork")
    main()
