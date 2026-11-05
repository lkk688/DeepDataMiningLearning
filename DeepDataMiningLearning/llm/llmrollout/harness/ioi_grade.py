#!/usr/bin/env python3
"""IOI grader: open-r1's scoring semantics (huggingface/ioi run_tests/scoring.py) on local docker containers.

What is kept from open-r1, so results are comparable with its published reference runs:
  * the compile / run scripts of run_tests/custom_setup (Batch and Communication tasks, checker or manager scoring,
    time limit via `timeout`, memory limit via `ulimit -v`);
  * per-test score = first token of the run script's stdout; status from the score and the feedback text
    (_extract_single_status); subtask score = min over its tests (x points, rounded to score_precision); subtask
    status = worst test status; early stop inside a subtask at the first 0 (test_batch_size=1); test results are
    cached across the subtasks of one submission; add_includes() on model submissions (their default; off for
    the official solutions, as in open-r1's reference run).
What differs: Piston compiled once per test; here a submission is compiled once and every test runs against the same
binaries, inside long-lived `agentrl/cpp-judge:0` containers (configs/cp/Dockerfile) with --network none, one CPU,
a memory cap and a pid cap each. Problems (lib/cp/prep_ioi.py) are mounted read-only.

  python ioi_grade.py validate [--limit N] [--workers 16] [--out runs/cp/ioi_validate.jsonl]
      grade every official/sample solution and compare status and subtask score with open-r1's reference result
  python ioi_grade.py grade --key 2024_nile --code sol.cpp [--subtask 01-equal] [--all-tests]
"""
import argparse, json, os, queue, shutil, subprocess, sys, threading, time, uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

A = Path(os.environ.get("AGENTRL_ROOT", "/data0/Developer/agentrl"))
IOI = A / "data/cp/ioi"
SETUP = A / "repos/ioi/run_tests/custom_setup"
IMAGE = os.environ.get("CPP_JUDGE_IMAGE", "agentrl/cpp-judge:0")
# Communication tasks time manager + stub processes together (FIFO round trips); on the GPU machine they run ~2-3x slower than
# open-r1's judge. Validation (TUTORIAL 13.1): score agreement 97.4% at 2x, 99.1% at 3x (9 reference-TLE subtask
# results then pass); Batch agrees 99.9% at 1x.
COMM_TL_SCALE = 3.0
STATUS_PRIO = {"CE": -1, "RE": 0, "WA": 1, "MLE": 2, "TLE": 3, "PA": 4, "AC": 5, "SKIPPED": 999}


def add_includes(code, problem_id):  # open-r1 run_tests/utils.py
    if not code:
        return code
    header = "#include <bits/stdc++.h>\n"
    if f'#include "{problem_id}.h"' not in code:
        header += f'#include "{problem_id}.h"\n'
    if "using namespace std;" not in code and "std::" not in code:
        header += "\nusing namespace std;\n\n"
    return header + code


def test_status(score, feedback):  # open-r1 scoring._extract_single_status
    if score == 0.0:
        for key, st in (("Compilation error", "CE"), ("Memory limit exceeded", "MLE"),
                        ("Time limit exceeded", "TLE"), ("Output isn't correct", "WA")):
            if key in feedback:
                return st
        return "RE"
    return "AC" if score == 1.0 else "PA"


def load_problem(key):
    return json.loads((IOI / "problems" / key / "problem.json").read_text())


class Pool:
    """N long-lived judge containers; `with pool.get() as box:` hands one out."""

    def __init__(self, n, scratch, cpus=1, memory="4g", image=None, mounts=None):
        self.scratch = Path(scratch); self.scratch.mkdir(parents=True, exist_ok=True)
        self.q, self.names = queue.Queue(), []
        if mounts is None:  # IOI: problems and open-r1's compile/run scripts
            mounts = [f"{IOI / 'problems'}:/problems:ro", f"{SETUP}:/setup:ro"]
        vols = [x for m in mounts for x in ("-v", m)]
        # a launcher can label its judges (AGENTRL_JUDGE_LABEL) and remove them by label when it exits, since worker
        # processes that create their own pools are not guaranteed to close them
        lab = os.environ.get("AGENTRL_JUDGE_LABEL")
        vols += ["--label", f"agentrl.judge={lab}"] if lab else []
        for _ in range(n):
            name = f"agentrl-judge-{uuid.uuid4().hex[:8]}"
            subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--init",
                            "--user", f"{os.getuid()}:{os.getgid()}", f"--cpus={cpus}", f"--memory={memory}",
                            f"--memory-swap={memory}", "--pids-limit=512",
                            "-v", f"{self.scratch}:/scratch", *vols, image or IMAGE, "sleep", "infinity"],
                           check=True, capture_output=True, timeout=120)
            self.names.append(name); self.q.put(name)

    def get(self):
        pool = self

        class _Lease:
            def __enter__(self):
                self.name = pool.q.get(); return self.name

            def __exit__(self, *exc):
                pool.q.put(self.name)
        return _Lease()

    def close(self):
        for n in self.names:
            subprocess.run(["docker", "rm", "-f", n], capture_output=True, timeout=60)


def dexec(box, script, timeout):
    """Run `script` in container `box`; returns (rc, stdout, stderr); rc 124 when our outer timeout fired."""
    try:
        p = subprocess.run(["docker", "exec", box, "bash", "-c", script], capture_output=True, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "exec", box, "bash", "-c", "pkill -9 -u $(id -u) -f 'graders/|checker' || true"],
                       capture_output=True, timeout=30)
        return 124, "", "outer timeout"


def grade(pool, key, code, subtasks=None, early_stop=True, fix_includes=True, tl_scale=None):
    """Grade one submission on the given subtasks (default: all). Returns {subtask: result dict}."""
    prob = load_problem(key)
    pid = prob["id"].lower()
    subs = [s for s in prob["subtasks"] if subtasks is None or s["subtask"] in subtasks]
    if fix_includes:
        code = add_includes(code, pid)
    work = f"w-{uuid.uuid4().hex[:12]}"
    host = pool.scratch / work
    shutil.copytree(IOI / "problems" / key / "files", host)
    (host / "graders").mkdir(exist_ok=True)
    (host / "graders" / f"{pid}.cpp").write_text(code)
    if tl_scale is None:
        tl_scale = COMM_TL_SCALE if prob["task_type"] == "Communication" else 1.0
    time_limit = prob["time_limit"] * tl_scale
    if tl_scale != 1.0:  # the run script reads the limit from grader_config.json
        cfg_path = host / "graders" / "grader_config.json"
        cfg = json.loads(cfg_path.read_text()); cfg["time_limit"] = round(time_limit, 3)
        cfg_path.write_text(json.dumps(cfg))
    results, cache = {}, {}
    try:
        with pool.get() as box:
            rc, out, err = dexec(box, f"cd /scratch/{work} && cp /setup/compile /setup/run . && bash compile", 180)
            compile_error = rc != 0
            ce_feedback = f"Compilation error exit code {rc}\n{err[-2000:]}"
            for s in subs:
                tests = []
                if early_stop and any(cache.get(n, {}).get("score", 1.0) == 0.0 for n in s["test_names"]):
                    # open-r1: a cached failure decides the subtask; nothing else of it is run
                    tests = [cache.get(n) or {"test": n, "score": 0.0, "status": "SKIPPED", "feedback": None}
                             for n in s["test_names"]]
                for name in ([] if tests else s["test_names"]):
                    if name in cache:
                        tests.append(cache[name])
                    elif compile_error:
                        tests.append({"test": name, "score": 0.0, "status": "CE", "feedback": ce_feedback})
                        cache[name] = tests[-1]
                    elif early_stop and any(t["score"] == 0.0 for t in tests):
                        tests.append({"test": name, "score": 0.0, "status": "SKIPPED", "feedback": None})
                    else:
                        tests.append(run_test(box, work, key, name, time_limit))
                        cache[name] = tests[-1]
                    if early_stop and tests[-1]["score"] == 0.0 and tests[-1]["status"] != "SKIPPED":
                        # remaining tests of this subtask are SKIPPED (open-r1 test_batch_size=1)
                        for rest in s["test_names"][len(tests):]:
                            tests.append(cache.get(rest) or {"test": rest, "score": 0.0, "status": "SKIPPED", "feedback": None})
                        break
                raw = min(t["score"] for t in tests) if tests else 0.0
                results[s["subtask"]] = {
                    "subtask": s["subtask"], "points": s["score"],
                    "score": round(raw, s["score_precision"]),
                    "weighted_score": round(raw * s["score"], s["score_precision"]),
                    "status": min((t["status"] for t in tests), key=lambda x: STATUS_PRIO[x]),
                    "tests": tests}
    finally:
        shutil.rmtree(host, ignore_errors=True)
    return results


def run_test(box, work, key, name, time_limit):
    t = f"/problems/{key}/tests/{name}"
    script = (f"cd /scratch/{work} && rm -f input.txt correct_output.txt && cp {t}.in input.txt && "
              f"{{ [ -s {t}.out ] && cp {t}.out correct_output.txt || true; }} && bash run")
    t0 = time.time()
    rc, out, err = dexec(box, script, time_limit + 30)
    if out.strip():
        try:
            score = float(out.split()[0])
        except ValueError:
            score, err = 0.0, f"unparseable score output: {out[:200]!r}\n{err}"
        feedback = err
    elif rc in (124, 137):
        score, feedback = 0.0, "Time limit exceeded"
    else:
        score, feedback = 0.0, f"Unknown error (rc {rc}) {err[-500:]}"
    return {"test": name, "score": score, "status": test_status(score, feedback), "feedback": feedback[-1000:],
            "wall": round(time.time() - t0, 2)}


def validate(a):
    rows = [json.loads(l) for l in open(IOI / "solutions.jsonl")]
    done = set()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not a.redo:
        done = {(r["key"], r["label"]) for r in map(json.loads, open(out))}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["key"], r["label"])].append(r)
    todo = [g for k, g in sorted(groups.items()) if k not in done]
    if a.retry_from:  # only the solutions that disagreed with the reference in an earlier run
        bad = {(r["key"], r["label"]) for r in map(json.loads, open(a.retry_from))
               if r["error"] or any(s["status"] != s["ref_status"] for s in r["subtasks"])}
        todo = [g for g in todo if (g[0]["key"], g[0]["label"]) in bad]
    if a.task_type:
        todo = [g for g in todo if load_problem(g[0]["key"])["task_type"] == a.task_type]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(groups)} solutions ({len(rows)} solution x subtask rows); grading {len(todo)}", flush=True)
    pool = Pool(a.workers, A / "runs/cp/judge_scratch", cpus=a.cpus)
    lock = threading.Lock()

    def one(g):
        key, label, code = g[0]["key"], g[0]["label"], g[0]["code"]
        t0 = time.time()
        try:
            # official solutions are graded as written: open-r1's reference run did not add includes
            # (2020 plants-original-ac.cpp only compiles without the bits/stdc++.h header)
            scale = a.tl_scale_comm if load_problem(key)["task_type"] == "Communication" else a.tl_scale
            res = grade(pool, key, code, subtasks={r["subtask"] for r in g}, fix_includes=False, tl_scale=scale)
            err = None
        except Exception as e:  # noqa: BLE001 - recorded, the validation continues
            res, err = {}, repr(e)[:500]
        rec = {"key": key, "label": label, "wall": round(time.time() - t0, 1), "error": err, "subtasks": []}
        for r in g:
            got = res.get(r["subtask"], {})
            rec["subtasks"].append({"subtask": r["subtask"], "ref_status": r["ref_status"], "status": got.get("status"),
                                    "ref_score": r["ref_subtask_score"], "score": got.get("score"),
                                    "tests": [(t["test"], t["status"], t["score"], t.get("wall")) for t in got.get("tests", [])]})
        with lock, open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    try:
        n = 0
        with ThreadPoolExecutor(a.workers) as ex:
            for rec in ex.map(one, todo):
                n += 1
                if n % 25 == 0:
                    print(f"  {n}/{len(todo)} graded", flush=True)
    finally:
        pool.close()
    summarize(out)


def summarize(path):
    """Agreement with open-r1's reference at three levels, overall and per task type:
    score (what a partial-credit reward uses), full credit (what a binary reward uses), status label."""
    recs = [json.loads(l) for l in open(path)]
    ttype = {}
    for r in recs:
        if r["key"] not in ttype:
            ttype[r["key"]] = load_problem(r["key"])["task_type"]
    agree, total, conf = Counter(), Counter(), Counter()
    for r in recs:
        for s in r["subtasks"]:
            for g in ("all", ttype[r["key"]]):
                total[g] += 1
                agree[(g, "status")] += s["ref_status"] == s["status"]
                agree[(g, "score")] += s["score"] is not None and abs(s["score"] - s["ref_score"]) < 1e-6
                agree[(g, "full")] += (s["ref_score"] >= 1.0) == ((s["score"] or 0) >= 1.0)
            conf[(s["ref_status"], s["status"])] += 1
    print(f"{len(recs)} solutions; errors {sum(1 for r in recs if r['error'])}")
    for g in ["all"] + sorted(k for k in total if k != "all"):
        n = total[g]
        print(f"  {g:>13}: {n} subtask results; agree on score {agree[(g, 'score')] / n:.1%}, "
              f"full credit {agree[(g, 'full')] / n:.1%}, status {agree[(g, 'status')] / n:.1%}")
    print("ref -> ours (disagreements):")
    for (ref, got), n in conf.most_common():
        if ref != got:
            print(f"  {ref:>4} -> {got}: {n}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("validate"); v.add_argument("--limit", type=int); v.add_argument("--workers", type=int, default=16)
    v.add_argument("--out", default=str(A / "runs/cp/ioi_validate.jsonl")); v.add_argument("--redo", action="store_true")
    v.add_argument("--retry-from", help="grade only solutions that disagreed in this earlier output")
    v.add_argument("--tl-scale", type=float, default=1.0, help="multiply every time limit (slower judge hardware)")
    v.add_argument("--tl-scale-comm", type=float, default=COMM_TL_SCALE, help="time-limit factor for Communication tasks")
    v.add_argument("--task-type", choices=["Batch", "Communication"], help="grade only this task type")
    v.add_argument("--cpus", type=float, default=1.0, help="CPUs per judge container")
    s = sp.add_parser("summary"); s.add_argument("--out", default=str(A / "runs/cp/ioi_validate.jsonl"))
    g = sp.add_parser("grade"); g.add_argument("--key", required=True); g.add_argument("--code", required=True)
    g.add_argument("--subtask", action="append"); g.add_argument("--all-tests", action="store_true")
    a = ap.parse_args()
    if a.cmd == "validate":
        validate(a)
    elif a.cmd == "summary":
        summarize(a.out)
    else:
        pool = Pool(1, A / "runs/cp/judge_scratch")
        try:
            res = grade(pool, a.key, Path(a.code).read_text(), subtasks=set(a.subtask) if a.subtask else None,
                        early_stop=not a.all_tests)
        finally:
            pool.close()
        for r in res.values():
            print(f"{r['subtask']:>24} {r['status']:>4} {r['weighted_score']:>6}/{r['points']:<5} "
                  + " ".join(f"{t['status']}" for t in r["tests"]))
        print("total", sum(r["weighted_score"] for r in res.values()))


if __name__ == "__main__":
    main()
