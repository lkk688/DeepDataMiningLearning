#!/usr/bin/env python3
"""Unit check of the cptool environment's scoring contract (lib/cp/cptool_env.py) before any measurement.

Uses P1 rollouts as known answers: their round-1 code was graded by stdio_grade in per-test mode, so writing the same
code to /work/solution.py inside a fresh cptool sandbox must reproduce the recorded result exactly.
  1. full-credit P1 programs -> reward 1, same tests passed
  2. failing P1 programs -> reward 0, same fraction passed
  3. no /work/solution.py -> reward 0, no_file
  4. sandbox has no network, no hidden test files, problem.md present; LCB examples + run_examples.py work, and a
     full-credit LCB program passes all its examples
usage (mimoagent uv env, on the GPU machine): cptool_check.py --nemo runs/cp/p1/nemo200_k8_r3_score.jsonl \
        --lcb runs/cp/p1/lcb50_k8_r3_score_32k.jsonl [--n 6]        exit 0 only if every check passes
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cptool_env  # noqa: E402
import stdio_grade  # noqa: E402

cptool_env.register()
from mimoagent.environments.utils import make_dataset_env  # noqa: E402

ENV_CFG = {"environment_class": "docker", "cwd": "/work", "timeout": 120, "anti_hack_cleanup": False,
           "git_leak_prevention": "none", "run_args": ["--network=none", "--cpus=2", "--memory=4g", "--pids-limit=512",
                                                    "--label=agentrl.sandbox=check"]}


def pick(path, n):
    full, part = [], []
    for l in open(path):
        r = json.loads(l)
        x = r["rounds"][0]
        g = x.get("grade") or {}
        code = stdio_grade.extract_code(x.get("response", ""))
        if not code or g.get("passed") is None:
            continue
        (full if g.get("full") else part).append((r["set"], r["id"], code, g))
    seen, out = set(), []
    for lst in (full, part):
        k = 0
        for s, pid, code, g in lst:
            if pid in seen or k >= n:
                continue
            seen.add(pid); out.append((s, pid, code, g)); k += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True); ap.add_argument("--lcb", required=True); ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    fails = []
    cases = pick(a.nemo, a.n) + pick(a.lcb, a.n)
    rows = {}
    for s in {c[0] for c in cases}:
        tmp = Path(f"/tmp/cptool_check_{os.getpid()}_{s}.jsonl")
        cptool_env.prep(s, [c[1] for c in cases if c[0] == s], tmp)
        rows.update({(s, json.loads(l)["cp_id"]): json.loads(l) for l in open(tmp)})
        tmp.unlink()
    for k, (s, pid, code, g) in enumerate(cases):
        inst = rows[(s, pid)]
        env = make_dataset_env(inst, **ENV_CFG)
        try:
            env.setup_environment()
            if k == 0 or (s == "lcb" and g.get("full") and "lcb_examples_checked" not in rows):
                net = env.execute("python3 -c \"import socket;socket.create_connection(('1.1.1.1',53),timeout=3)\" "
                                  "&& echo NET_OK || echo NET_BLOCKED")
                if "NET_BLOCKED" not in net.get("output", ""):
                    fails.append((pid, "network reachable"))
                ls = env.execute("ls -R /work; ls / | tr '\\n' ' '").get("output", "")
                if "problem.md" not in ls or "tests" in ls.split("/work:")[0]:
                    fails.append((pid, f"sandbox layout: {ls[:300]}"))
            if k == 0:  # 3. no file
                rw, _, ex = env.calculate_reward()
                if rw != 0.0 or not ex.get("no_file"):
                    fails.append((pid, f"no-file case scored {rw} {ex.get('no_file')}"))
            env.copy_text_to(code, "/work/solution.py")
            if s == "lcb" and g.get("full") and inst["public_tests"] and "lcb_examples_checked" not in rows:
                out = env.execute("python3 /work/run_examples.py", timeout=120).get("output", "")
                n = len(inst["public_tests"])
                if f"{n}/{n} examples passed" not in out:
                    fails.append((pid, f"run_examples on a full-credit program: {out[-300:]}"))
                rows["lcb_examples_checked"] = True
            rw, out, ex = env.calculate_reward()
            want = 1.0 if g["full"] else 0.0
            if rw != want or ex.get("passed") != g["passed"] or ex.get("total") != g["total"]:
                fails.append((pid, f"reward {rw} passed {ex.get('passed')}/{ex.get('total')} vs P1 "
                                   f"{want} {g['passed']}/{g['total']}"))
            print(f"{s} {pid[:12]}: P1 {g['passed']}/{g['total']} full {g['full']} -> env {ex.get('passed')}/"
                  f"{ex.get('total')} reward {rw}", flush=True)
        finally:
            env.cleanup()
    print(f"{len(cases)} programs; {len(fails)} failures")
    for f in fails:
        print("  FAIL", f)
    print("CPTOOL_CHECK_PASS" if not fails else "CPTOOL_CHECK_FAIL")
    if cptool_env._POOL["pool"]:
        cptool_env._POOL["pool"].close()
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
