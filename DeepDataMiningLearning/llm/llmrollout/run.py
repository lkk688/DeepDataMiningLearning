"""llmrollout entry point: one config file -> for each variant, a server on one GPU, the workloads against it, stop.

    python -m llmrollout -c llmrollout/configs/flashnext_branch_slots.yaml --site llmrollout/configs/sites/h200_shared.yaml \
        server.gpu=6                                                                            # run every variant
    python -m llmrollout -c ... server.gpu=6 --only patched                                     # some variants
    python -m llmrollout -c ... server.gpu=6 --dry-run      # resolve and validate, print each server command
    python -m llmrollout --list                              # model presets, engines, workloads

The output folder (out_dir, default <paths.runs>/<name>) holds, per variant: config.<label>.yaml (the resolved spec),
server.<label>.log, the workloads' logs and rows (rollouts.jsonl, passk.jsonl, agent.jsonl, agent_<label>/), and
<label>.done. A variant that is already done is skipped, so a run can be resumed or extended with new variants.
queue.log records what ran. REPORT.md (report.py) is rewritten after every variant and at the end: dates, git commit,
config, what differs between the variants, and the results; `python -m llmrollout.summarize <out>` prints the tables.
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import report
from .config import ENGINES, PKG, PRESETS, WORKLOADS, load_specs, save_config
from .servers import make_server
from .servers.sglang import patch_env
from .workloads import WORKLOADS as RUNNERS


def log_line(out: Path, text: str) -> None:
    line = f"{datetime.now():%H:%M:%S} {text}"
    print(line, flush=True)
    with open(out / "queue.log", "a") as f:
        f.write(line + "\n")


def meta(spec) -> dict:
    git = subprocess.run(["git", "-C", str(PKG), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    commit = git.stdout.strip()
    if not commit and (PKG / "GIT_COMMIT").exists():      # a copy made by tools/sync.sh
        commit = (PKG / "GIT_COMMIT").read_text().strip()
    return {"label": spec.label, "started": datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
            "python": platform.python_version(), "git": commit or None, "argv": sys.argv}


def hooks(spec, which: str, out: Path) -> None:
    """server.pre_start / server.post_stop: shell commands, {clients} = the clients folder; output kept in queue.log."""
    for cmd in getattr(spec.server, which):
        cmd = cmd.format(clients=spec.clients())
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        log_line(out, f"{spec.label} {which} rc={r.returncode}: {cmd} {r.stdout.strip()[-200:]}")


def write_report(out: Path) -> None:
    try:
        log_line(out, f"report: {report.write(out)}")
    except Exception as e:  # noqa: BLE001 - a report problem never stops the queue
        log_line(out, f"report failed: {e!r}")


def run_variant(spec) -> str:
    out = spec.out()
    out.mkdir(parents=True, exist_ok=True)
    done = out / f"{spec.label}.done"
    if done.exists():
        log_line(out, f"{spec.label} already done ({done.read_text().strip()}), skipped")
        return "skipped"
    save_config(spec, out / f"config.{spec.label}.yaml")
    (out / f"meta.{spec.label}.json").write_text(json.dumps(meta(spec), indent=2))
    server = make_server(spec, out)
    log_line(out, f"{spec.label} start: {spec.server.engine} on GPU {spec.server.gpu}, workloads {spec.workloads}")
    status = "ok"
    try:
        hooks(spec, "pre_start", out)               # e.g. return pooled memory on a unified-memory board
        server.start()
        if not server.wait_ready():
            log_line(out, f"{spec.label} not ready: {server.last_error()}")
            status = "not-ready"
            return status
        log_line(out, f"{spec.label} ready: {server.summary()}")
        for w in spec.workloads:
            t0 = time.time()
            res = RUNNERS[w](spec, server.url, out)
            log_line(out, f"{spec.label} {w} done in {time.time() - t0:.0f} s: {res}")
            if res.get("rc"):
                status = f"{w}-rc{res['rc']}"
    except Exception as e:  # noqa: BLE001 - recorded, the server is stopped, the next variant runs
        status = f"error: {e!r}"[:200]
        log_line(out, f"{spec.label} {status}")
    finally:
        server.stop()
        hooks(spec, "post_stop", out)
        done.write_text(status + "\n")
        write_report(out)
    return status


def main():
    ap = argparse.ArgumentParser(prog="python -m llmrollout", description=__doc__.split("\n\n")[0])
    ap.add_argument("-c", "--config", help="experiment YAML")
    ap.add_argument("--site", help="site YAML (configs/sites/): paths and docker options of this machine")
    ap.add_argument("overrides", nargs="*", help="key.sub=value (applied to every variant)")
    ap.add_argument("--only", nargs="+", default=[], help="run only these variant labels")
    ap.add_argument("--dry-run", action="store_true", help="resolve and validate; print each server command")
    ap.add_argument("--list", action="store_true", help="model presets, engines and workloads")
    a = ap.parse_args()
    if a.list:
        print("engines  :", ", ".join(ENGINES))
        print("workloads:", ", ".join(WORKLOADS))
        for k, v in PRESETS.items():
            print(f"preset {k:10s} {v['dir']} (served as {v['name']})")
        return
    if not a.config:
        ap.error("-c/--config is required")
    specs = load_specs(a.config, a.overrides, a.site)
    if a.only:
        unknown = set(a.only) - {s.label for s in specs}
        if unknown:
            ap.error(f"unknown variant(s) {sorted(unknown)}; labels: {[s.label for s in specs]}")
        specs = [s for s in specs if s.label in a.only]
    if a.dry_run:
        for s in specs:
            env = patch_env(s.patch) if s.server.engine == "sglang" else {}
            print(f"# {s.label} -> {s.out()}  workloads={s.workloads}  patch env={env}")
            print(" ".join(map(str, make_server(s, s.out(), dry=True).command())))
        return
    for s in specs:
        run_variant(s)
    if specs:
        write_report(specs[0].out())


if __name__ == "__main__":
    main()
