"""tallybench's agentic benchmarks (BixBench, Biomni Eval1, BiomniBench-DA, ...) under either agent harness: a copy of
tallybench's BatchAgent release (`tbagent.release`) runs scripts/agentic_eval.py once per task, `tbagent.npar` tasks at
a time (its run_per_task.sh: one process runs one rollout at a time), the k rollouts of a task in series. The task, its
workspace, sandbox image, judge and temperature are the dataset's; `tbagent.harness` picks the agent: batchagent
(tallybench's own, profile `tbagent.harness_profile`) or mimoagent (tallybench/harness/mimo.py, in this site's
mimoagent environment). Two variants that differ only in `tbagent.harness` compare the harnesses on the same tasks.
With `tbagent.memory` set, each task starts with its memory cluster's text as its goal prefix and its rollouts update
that cluster when it ends (memory/adapters/tallybench.py), for either harness.

Writes tbagent_<label>/<bench>/ (t-<task>/ per task, logs/, merged.json from scripts/merge_task_summaries.py) and one
line per bench to tbagent.jsonl: wall time, pass rate, rollouts, and the server's token counters before and after.
A task whose log shows the server failing it (LLMUnavailableError, a request timeout) is moved whole to
VOID_<reason>/ before merging: tallybench's rule is that such a task is rerun, never scored as wrong or deleted.

The judge key comes from the environment (`tbagent.judge_key_env`, e.g. run the experiment under `bash -ic`); it is
never put on a command line. tallybench's tasks and trajectories are for system research only, not for training or
tuning a model.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from .agent import COUNTERS, counters
from .common import append_jsonl, client_python, run_logged

VOID = {"LLMUnavailableError": "LLMUnavailable", "Request timed out": "timeout"}


def release(spec) -> Path:
    return Path(spec.tbagent.release or spec.root() / "batchagent_v61").expanduser()


def tb_env(spec, url: str) -> dict:
    """agentic_eval's environment: the release on the import path, the dataset roots (`tbagent.data_env`), the
    harness switches (`tbagent.harness_env`), the model endpoint's key variable, the client python first on PATH
    (run_per_task.sh calls python3)."""
    rel, py = release(spec), Path(client_python(spec))
    return {**os.environ, **{k: str(v) for k, v in {**spec.tbagent.data_env, **spec.tbagent.harness_env}.items()},
            "BATCHAGENT_ROOT": str(rel), "PYTHONPATH": f"{rel / 'BatchAgent'}:{rel}",
            "TB_FLASH_KEY": "EMPTY", "AGENT_LLM_STREAM_IDLE_TIMEOUT_S": str(spec.tbagent.stream_idle_s),
            "TB_MIMO_PYTHON": str(spec.mimoagent() / ".venv/bin/python"),
            "PATH": f"{py.parent}:{os.environ.get('PATH', '')}"}


def list_tasks(spec, env: dict, dataset: str) -> dict[str, str]:
    """{task id: goal} of every task the dataset's adapter lists for split test (as run_per_task.sh lists them)."""
    import subprocess
    code = ("import argparse, importlib.util, json\n"
            "s = importlib.util.spec_from_file_location('ae', 'scripts/agentic_eval.py'); ae = importlib.util.module_from_spec(s)\n"
            "s.loader.exec_module(ae)\n"
            f"ns = argparse.Namespace(dataset={dataset!r}, judge=False, judge_model='', judge_base_url='', judge_key_env='',"
            " data_root='', variant='checklist')\n"
            "for t in ae.build_dataset(ns).tasks('test'): print(json.dumps([t.id, t.goal]))\n")
    out = subprocess.run([client_python(spec), "-c", code], cwd=release(spec), env=env, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"listing {dataset} failed: {out.stderr[-800:]}")
    return dict(json.loads(line) for line in out.stdout.splitlines() if line.startswith("["))


def pick(ids: list[str], n: int = 0, per: int = 0) -> list[str]:
    """The first n ids in sorted order, or the first `per` of each family (id minus its trailing -<number>)."""
    ids = sorted(ids)
    if per > 0:
        fam: dict[str, list] = {}
        for t in ids:
            fam.setdefault(re.sub(r"-\d+$", "", t), []).append(t)
        ids = [t for f in sorted(fam) for t in fam[f][:per]]
    return ids[:n] if n > 0 else ids


def agent_args(spec, url: str, bench: dict) -> list[str]:
    """agentic_eval flags after the task selection: model endpoint, harness, sandbox, turn cap, judge."""
    t = spec.tbagent
    args = ["-k", str(bench.get("k", 2)), "--max-turns", str(bench.get("max_turns", 40)),
            "--model", spec.served_name(), "--api-key-env", "TB_FLASH_KEY", "--base-url", url + "/v1",
            "--temperature", str(t.temperature), "--image", t.image, "--harness", t.harness]
    if t.harness == "batchagent":
        args += ["--harness-profile", t.harness_profile]
        for s in ["agent.record_requests=true", *t.harness_set]:
            args += ["--harness-set", s]
    else:
        args += ["--mimo-agent", t.mimo_agent, "--mimo-context", str(spec.server.context_len),
                 "--mimo-max-tokens", str(t.mimo_max_tokens)]
    if bench.get("judge"):
        args += ["--judge", "--judge-base-url", t.judge_base_url, "--judge-model", t.judge_model,
                 "--judge-key-env", t.judge_key_env]
    return args + [str(a) for a in bench.get("args", [])]


def void_failed(out: Path) -> dict:
    """Move every task the server failed (VOID markers in its log) to VOID_<reason>/; returns {reason: count}."""
    moved: dict[str, int] = {}
    for log in sorted((out / "logs").glob("*.log")):
        text = log.read_text(errors="replace")
        reason = next((r for marker, r in VOID.items() if marker in text), None)
        task = out / f"t-{log.stem}"
        if reason and task.exists():
            dest = out / f"VOID_{reason}"
            dest.mkdir(exist_ok=True)
            shutil.move(str(task), str(dest / task.name))
            shutil.move(str(log), str(dest / log.name))
            moved[reason] = moved.get(reason, 0) + 1
    return moved


def run_with_memory(spec, url: str, bench: dict, goals: dict, ids: list, bench_out: Path, log: Path, env: dict) -> int:
    """run_per_task.sh with memory: the same agentic_eval call per task, `npar` at a time, each task given its cluster's
    memory as its goal prefix when it starts, and its rollouts written back to that cluster when it ends. The write-back
    (side calls) runs in a writer pool, so the task's slot takes the next task at once; a next task of the same group
    waits for it in mem.prefix."""
    import hashlib
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from ..memory.adapters.tallybench import TBMemory
    t, rel = spec.tbagent, release(spec)
    mem = TBMemory(url + "/v1", spec.served_name(), **t.memory)
    tag = hashlib.md5(str(bench_out.resolve()).encode()).hexdigest()[:6]
    (bench_out / "logs").mkdir(exist_ok=True); (bench_out / "prefix").mkdir(exist_ok=True)
    args = agent_args(spec, url, bench)

    def one(task: str) -> int:
        tdir = bench_out / f"t-{task}"
        if (tdir / ".done").exists():
            return 0
        prefix = mem.prefix(task, goals[task])
        pmap = bench_out / "prefix" / f"{task}.json"
        pmap.write_text(json.dumps({task: prefix}, ensure_ascii=False))
        cmd = [client_python(spec), "-u", "scripts/agentic_eval.py", "--dataset", bench["dataset"], "--split", "test",
               "--only", task, "--concurrency", "1", "--out", tdir, "--name-suffix", tag + task,
               "--goal-prefix-map", pmap, *args]
        with open(bench_out / "logs" / f"{task}.log", "w") as f:
            rc = subprocess.run([str(c) for c in cmd], cwd=rel, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            (tdir / ".done").touch()
        mem.claim(task, goals[task])
        writes.append(writer.submit(write_back, task, prefix, tdir, rc))
        return rc

    def write_back(task: str, prefix: str, tdir: Path, rc: int) -> None:
        t0 = time.time()
        n = mem.finish(task, goals[task], prefix, sorted(tdir.glob(f"*/{task}/*/.session")))
        with open(log, "a") as f:
            f.write(f"[memory] {task}: rc {rc}, prefix {len(prefix)} chars, {n} rollouts written back"
                    f" in {time.time() - t0:.0f}s\n")

    # with groups (memory `group`), the first task of every group goes first, then the second of each, ...: in id order
    # a group's tasks start together, before any of them has written memory (nonv50, 2026-11-15: 11-14 of the 48
    # tasks with an earlier sibling started with that sibling's memory)
    seen, rank = {}, {}
    for x in ids:
        g = mem.group_of(x)
        rank[x], seen[g] = seen.get(g, 0), seen.get(g, 0) + 1
    order = sorted(ids, key=rank.get)                 # stable: id order within a rank; no groups: ids unchanged
    writes: list = []
    with ThreadPoolExecutor(t.npar) as writer:
        with ThreadPoolExecutor(t.npar) as pool:
            rcs = list(pool.map(one, order))
    for w in writes:
        w.result()                                    # a failed write-back raises here, as it did inside the task
    mem.save(bench_out / "memory.json")
    return max(rcs, default=0)


def run(spec, url, out):
    t = spec.tbagent
    env = tb_env(spec, url)
    if any(b.get("judge") for b in t.benches) and not os.environ.get(t.judge_key_env):
        raise RuntimeError(f"a judged bench needs ${t.judge_key_env} in the environment (run under bash -ic)")
    rel, root, log = release(spec), out / f"tbagent_{spec.label}", out / f"tbagent.{spec.label}.log"
    results = []
    for b in t.benches:
        goals = list_tasks(spec, env, b["dataset"])
        ids = [str(x) for x in b.get("ids", [])] or pick(list(goals), b.get("n", 0), b.get("per", 0))
        bench_out = root / b["name"]
        bench_out.mkdir(parents=True, exist_ok=True)
        before, t0 = counters(url), time.time()
        if t.memory:
            rc = run_with_memory(spec, url, b, goals, ids, bench_out, log, env)
        else:
            cmd = ["bash", rel / "scripts/run_per_task.sh", b["dataset"], "test", t.npar, bench_out, "--",
                   *agent_args(spec, url, b)]
            rc = run_logged(cmd, log, cwd=rel, env={**env, "TB_TASKS": ",".join(ids)})
        wall, after = round(time.time() - t0), counters(url)
        voided = void_failed(bench_out)
        run_logged([client_python(spec), rel / "scripts/merge_task_summaries.py", bench_out], log, cwd=rel, env=env)
        merged = json.loads((bench_out / "merged.json").read_text()) if (bench_out / "merged.json").exists() else {}
        per, n = merged.get("per_rollout", []), max(merged.get("n_rollouts") or 0, 1)
        # merged.json's pass_rate is over decided rollouts only; a harness that ends without an answer more often
        # (mimoagent has no deliverable last call) would look better there, so also count a missing answer as a fail
        row = {"label": spec.label, "bench": b["name"], "dataset": b["dataset"], "harness": t.harness,
               "memory": t.memory or None, "tasks": len(ids), "npar": t.npar, "wall_s": wall, "rc": rc, "voided": voided,
               **{k: merged.get(k) for k in ("n_rollouts", "n_decided", "pass_rate", "mean_score", "errors")},
               "pass_all": sum(bool(r.get("passed")) for r in per) / n,
               "no_answer": sum(not r.get("decided") for r in per) / n,
               **{f"delta_{k}": after.get(k, 0) - before.get(k, 0) for k in COUNTERS}}
        append_jsonl(out / "tbagent.jsonl", row)
        results.append(row)
    return {"workload": "tbagent", "rc": max((r["rc"] for r in results), default=0),
            "wall_s": sum(r["wall_s"] for r in results)}
