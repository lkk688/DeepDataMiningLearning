"""Helpers shared by the workloads."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def client_python(spec) -> str:
    return str(Path(spec.paths.client_python).expanduser()) if spec.paths.client_python else sys.executable


def run_logged(cmd: list[str], log: Path, cwd=None, env=None) -> int:
    """Run a command to completion, appending its output to `log`; returns the exit code."""
    with open(log, "a") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n"); f.flush()
        return subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
