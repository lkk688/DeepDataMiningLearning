"""Solve every problem within a token budget under a rollout policy: harness/solve.py runs `solve.rows` against the
server, the attempts of a problem one after another as `policy` decides (harness/policies.py: rerun,
restart_at_stuck, branch_at_stuck), `solve.workers` problems at a time. Two variants that differ only in `policy`
compare the policies at equal output tokens per problem.

Writes attempts_<label>.jsonl (one line per attempt) and problems_<label>.jsonl (one per problem: solved, tokens to
solve) here, every attempt's trajectory under solve.traj_dir (default traj_<label>/), and the wall time and the server's
token counters to solve.jsonl. report.py turns them into P(solved within T) per policy.

Runs end on their own (see workloads/agent.py): never kill a running harness.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict

from .agent import COUNTERS, HARNESS, counters, grader_config, harness_config, harness_env, remove_judges
from .common import append_jsonl, run_logged


def run(spec, url, out):
    s = spec.solve
    env = harness_env(spec.root(), url + "/v1", spec.served_name(), spec.label, grader_config(spec),
                      spec.patch.episode_hints)
    cmd = ["uv", "run", "--no-sync", "python", HARNESS / "solve.py", "--rows", s.rows,
           "-c", harness_config(s.harness_config), "--policy", json.dumps(asdict(spec.policy)),
           "--traj-dir", spec.traj_dir(), "--attempts", out / f"attempts_{spec.label}.jsonl",
           "--problems", out / f"problems_{spec.label}.jsonl", "-w", str(s.workers), "--limit", str(s.limit)]
    before, t0 = counters(url), time.time()
    try:
        rc = run_logged(cmd, out / f"solve.{spec.label}.log", cwd=spec.mimoagent(), env=env)
    finally:
        remove_judges(env)
    wall, after = round(time.time() - t0), counters(url)
    append_jsonl(out / "solve.jsonl", {"label": spec.label, "wall_s": wall, "rc": rc, "rows": s.rows,
                                       "workers": s.workers, "policy": asdict(spec.policy),
                                       "traj_dir": str(spec.traj_dir()),
                                       **{f"delta_{k}": after.get(k, 0) - before.get(k, 0) for k in COUNTERS}})
    return {"workload": "solve", "rc": rc, "wall_s": wall}
