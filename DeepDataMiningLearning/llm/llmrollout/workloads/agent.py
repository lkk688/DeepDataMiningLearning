"""Multi-turn agent episodes: the cptool harness (harness/: mimoagent, tools in a Docker sandbox, hidden-test grading)
runs every row of `agent.rows` to completion against the server, optionally through the episode gate (gate.py).
Records wall time and the server's token counters before and after (prompt, cached, generated) to agent.jsonl;
the trajectories go to agent_<label>/ (and to agent.teacher_dir if set).

Runs end on their own: mimoagent removes each sandbox when its episode ends, and this run's judge containers are
removed by label afterwards. Sandboxes share their label with other runs, so never kill a running harness.

Standalone, against a server that is already up:
    python -m llmrollout.workloads.agent --url http://127.0.0.1:30078 --model Qwen3.8-Flash-Next --rows rows.jsonl \
        --out runs/agent_try [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from ..config import PKG
from .common import append_jsonl, client_python, run_logged

HARNESS = PKG / "harness"
COUNTERS = ("prompt_tokens_total", "cached_tokens_total", "generation_tokens_total", "num_requests_total")


def counters(url: str) -> dict:
    """SGLang's cumulative token counters (/metrics; the server needs --enable-metrics)."""
    try:
        text = urllib.request.urlopen(url + "/metrics", timeout=30).read().decode()
    except Exception:
        return {}
    out = {}
    for name in COUNTERS:
        vals = re.findall(rf"^sglang:{name}\{{[^}}]*\}} ([0-9.e+]+)$", text, re.M)
        out[name] = sum(float(v) for v in vals)
    return out


def harness_env(root: Path, base_url: str, model: str, label: str, grader: dict, kv_hints: bool = False) -> dict:
    """Environment of one harness run: the model endpoint (read by harness/configs/*.yaml), uv on PATH, the data root
    the graders read tests from, the grader (graders/: $LLMROLLOUT_GRADER), the label of its judge containers, and
    whether the agent sends KV hints (patch.episode_hints)."""
    return {**os.environ, "LLMROLLOUT_KV_HINTS": "1" if kv_hints else "0", "OPENAI_BASE_URL": base_url, "OPENAI_API_KEY": "none", "MIMOAGENT_MODEL_NAME": model,
            "AGENTRL_ROOT": str(root), "PATH": f"{root / 'tools/bin'}:{os.environ.get('PATH', '')}",
            "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", str(root / "tools/uv-cache")),
            "UV_PYTHON_INSTALL_DIR": os.environ.get("UV_PYTHON_INSTALL_DIR", str(root / "tools/uv-python")),
            "AGENTRL_JUDGE_LABEL": f"llmrollout-{label}", "LLMROLLOUT_GRADER": json.dumps(grader),
            "CPTOOL_JUDGES": str(grader.get("judges", 8))}


def grader_config(spec) -> dict:
    from dataclasses import asdict
    return asdict(spec.grader)


def remove_judges(env: dict) -> None:
    """Remove this run's judge containers (by its label) once the harness has returned."""
    ids = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=agentrl.judge={env['AGENTRL_JUDGE_LABEL']}"],
                         capture_output=True, text=True).stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)


def harness_config(path: str) -> Path:
    """A harness config: "" = harness/configs/cptool-api.yaml; a relative path is relative to the package."""
    return PKG / path if path and not Path(path).is_absolute() else Path(path or HARNESS / "configs/cptool-api.yaml")


def run_harness(mimoagent: Path, env: dict, rows: str, out_dir: Path, log: Path, k=1, workers=16, config="") -> int:
    """One harness run: mimoagent's batch CLI (harness/cli.py) in mimoagent's uv environment, as installed (--no-sync:
    other jobs may share it). Removes this run's judge containers when it returns."""
    cmd = ["uv", "run", "--no-sync", "python", HARNESS / "cli.py", "-c", harness_config(config),
           "--dataset", Path(rows).resolve(), "--num-rollouts", str(k), "-w", str(workers), "-o", out_dir]
    try:
        return run_logged(cmd, log, cwd=mimoagent, env=env)
    finally:
        remove_judges(env)


def start_gate(spec, url: str, out: Path):
    g = spec.gate
    cmd = [client_python(spec), "-I", PKG / "gate.py", "--upstream", url, "--port", g.port, "--start", g.start,
           "--lo", g.lo, "--hi", g.hi, "--live-s", g.live_s, "--tick-s", g.tick_s, "--signal", g.signal,
           "--max-loss", g.max_loss, "--min-hit", g.min_hit,
           "--policy", g.policy, "--alpha", g.alpha, "--ctx", g.ctx, "--kv-pool", g.kv_pool,
           "--log", out / f"gate.{spec.label}.log"]
    proc = subprocess.Popen([str(c) for c in cmd], stdout=open(out / f"gate.{spec.label}.err", "w"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    gate_url = f"http://127.0.0.1:{g.port}"
    for _ in range(20):
        try:
            urllib.request.urlopen(gate_url + "/v1/models", timeout=5).read()
            return proc, gate_url
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"gate did not start (see gate.{spec.label}.err)")


def run(spec, url, out):
    a = spec.agent
    gate, target = None, url
    if spec.gate.enabled:
        gate, target = start_gate(spec, url, out)
    before, t0 = counters(url), time.time()
    run_dir = out / f"agent_{spec.label}"
    env = harness_env(spec.root(), target + "/v1", spec.served_name(), spec.label, grader_config(spec),
                      spec.patch.episode_hints)
    try:
        rc = run_harness(spec.mimoagent(), env, a.rows, run_dir, out / f"agent.{spec.label}.log", a.k, a.workers,
                         a.harness_config)
    finally:
        if gate is not None:
            gate.terminate()
    wall, after = round(time.time() - t0), counters(url)
    row = {"label": spec.label, "wall_s": wall, "rc": rc, "rows": a.rows, "workers": a.workers,
           "gate": spec.gate.enabled, **{f"delta_{k}": after.get(k, 0) - before.get(k, 0) for k in COUNTERS}}
    append_jsonl(out / "agent.jsonl", row)
    if a.teacher_dir:
        dest = Path(a.teacher_dir) / f"{a.teacher_prefix}{spec.label}"
        shutil.copytree(run_dir, dest, dirs_exist_ok=True)
        if a.teacher_readme:
            shutil.copy(a.teacher_readme, dest / "README.md")
    return {"workload": "agent", "rc": rc, "wall_s": wall}


def main():
    ap = argparse.ArgumentParser(description="run the cptool harness against a server that is already up")
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--judges", type=int, default=8); ap.add_argument("--config", default="")
    ap.add_argument("--grader", default="cp_stdio", help="graders/ name (cp_stdio | cp_remote | cp_ioi)")
    ap.add_argument("--agentrl-root", default="/data0/Developer/agentrl"); ap.add_argument("--mimoagent", default="")
    x = ap.parse_args()
    root, out = Path(x.agentrl_root), Path(x.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    env = harness_env(root, x.url.rstrip("/") + "/v1", x.model, out.name, {"name": x.grader, "judges": x.judges})
    rc = run_harness(Path(x.mimoagent or root / "repos/mimoagent"), env, x.rows, out, out.with_suffix(".log"),
                     x.k, x.workers, x.config)
    print(f"harness rc={rc}: {out}")


if __name__ == "__main__":
    main()
