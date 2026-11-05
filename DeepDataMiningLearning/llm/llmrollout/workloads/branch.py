"""Branched rollouts from failure states: harness/branch.py continues each state of `branch.states` m times against
the server (the m branches of a state run together and share its prefix), optionally through the episode gate.
Records wall time and the server's token counters before and after to branch.jsonl; every continuation (reward,
tests passed, exit, tokens, the continued messages) to branch_<label>.jsonl. A state is rescued when any of its
branches passes every hidden test.

Runs end on their own (see workloads/agent.py): never kill a running harness.
"""
from __future__ import annotations

import subprocess
import time

from .agent import COUNTERS, HARNESS, counters, harness_config, harness_env, start_gate
from .common import append_jsonl, run_logged


def states_from_agent(spec, out, env):
    """branch.from_agent: the states of this variant's agent run (agent_<label>/), written to states_<label>.jsonl."""
    b, path = spec.branch, out / f"states_{spec.label}.jsonl"
    cmd = ["uv", "run", "--no-sync", "--with", "tokenizers", "python", HARNESS / "branch.py", "states",
           out / f"agent_{spec.label}", "--rows", spec.agent.rows, "--tokenizer", spec.tokenizer_json(),
           "--budget", str(b.budget), "--kinds", b.kinds, "--min-left", str(b.min_left), "--max-per-rollout", "1",
           "--out", path]
    rc = run_logged(cmd, out / f"states.{spec.label}.log", cwd=spec.mimoagent(), env=env)
    if rc != 0:
        raise RuntimeError(f"branch.py states failed (see states.{spec.label}.log)")
    return path


def run(spec, url, out):
    b = spec.branch
    gate, target = None, url
    if spec.gate.enabled:
        gate, target = start_gate(spec, url, out)
    results = out / f"branch_{spec.label}.jsonl"
    env = harness_env(spec.root(), target + "/v1", spec.served_name(), spec.label, b.judges)
    states = states_from_agent(spec, out, env) if b.from_agent else b.states
    cmd = ["uv", "run", "--no-sync", "python", HARNESS / "branch.py", "run", "--states", states,
           "--out", results, "-m", str(b.m), "-w", str(b.workers),
           "-c", harness_config(b.harness_config)]
    before, t0 = counters(url), time.time()
    try:
        rc = run_logged(cmd, out / f"branch.{spec.label}.log", cwd=spec.mimoagent(), env=env)
    finally:
        if gate is not None:
            gate.terminate()
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=agentrl.judge={env['AGENTRL_JUDGE_LABEL']}"],
                             capture_output=True, text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
    wall, after = round(time.time() - t0), counters(url)
    append_jsonl(out / "branch.jsonl", {"label": spec.label, "wall_s": wall, "rc": rc, "states": str(states), "m": b.m,
                                        "workers": b.workers, "gate": spec.gate.enabled,
                                        **{f"delta_{k}": after.get(k, 0) - before.get(k, 0) for k in COUNTERS}})
    return {"workload": "branch", "rc": rc, "wall_s": wall}
