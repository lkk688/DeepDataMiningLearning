"""Graders: score an episode's answer outside the sandbox, so hidden tests never reach the model.

Which grader a run uses is configuration: the experiment's `grader:` section (config.GraderSpec) reaches the harness
as the JSON in $LLMROLLOUT_GRADER, and a dataset row may name its own (`"grader": "cp_ioi"`), so one run can mix
datasets that are graded differently.

    name        module:class              answer              what a row needs
    cp_stdio    cp_stdio:StdioGrader      /work/solution.py   cp_set, cp_id (func_name for call-based problems)
    cp_remote   cp_stdio:RemoteGrader     /work/solution.py   the same; grading goes to judge_server.py (url)
    cp_ioi      cp_ioi:IOIGrader          /work/solution.cpp  ioi_key

A grader is a class built from its config (name, judges, mode, budget_s, url, ...; keys it does not use are
ignored) with
    answer_file                         the file in the sandbox that is the answer
    grade(instance, answer: bytes)  ->  {"reward": 0.0 | 1.0, "resolved": bool, "frac": float, "passed": int,
                                         "total": int, "detail": str, "infra": str ("" unless the judge failed),
                                         "grader": name}
    close()                             release judge containers
"infra" set means the judge failed, not the answer: callers mask the result instead of scoring a false 0.
To add one: a module in this folder with such a class, and a line in REGISTRY (or `register()` at run time).

The modules import each other by file name (this folder is put on sys.path), because they also run on their own:
cp_stdio.py / cp_ioi.py validate and grade from the command line, judge_server.py as a service, lcb_runner.py inside
the judge container, cp_reward.py inside verl.
"""
import importlib
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

REGISTRY = {"cp_stdio": "cp_stdio:StdioGrader", "cp_remote": "cp_stdio:RemoteGrader", "cp_ioi": "cp_ioi:IOIGrader"}
DEFAULT = {"name": "cp_stdio", "mode": "per_test", "judges": 8, "budget_s": 90}
_LIVE, _LOCK = {}, threading.Lock()


def register(name: str, target: str) -> None:
    """Add a grader: `target` is "module:Class" with the module in this folder (or importable)."""
    REGISTRY[name] = target


def config_from_env() -> dict:
    """The run's grader config: $LLMROLLOUT_GRADER (JSON), else the older CPTOOL_JUDGE_URL / CPTOOL_JUDGES."""
    cfg = dict(DEFAULT)
    if os.environ.get("CPTOOL_JUDGES"):
        cfg["judges"] = int(os.environ["CPTOOL_JUDGES"])
    if os.environ.get("CPTOOL_JUDGE_URL"):
        cfg.update(name="cp_remote", url=os.environ["CPTOOL_JUDGE_URL"])
    cfg.update(json.loads(os.environ.get("LLMROLLOUT_GRADER") or "{}"))
    return cfg


def get(name: str = "", **overrides):
    """The process's grader `name` ("" = the run's), built once and shared by every thread."""
    cfg = {**config_from_env(), **overrides}
    name = name or cfg["name"]
    with _LOCK:
        if name not in _LIVE:
            if name not in REGISTRY:
                raise ValueError(f"unknown grader {name!r}; known: {sorted(REGISTRY)}")
            mod, cls = REGISTRY[name].split(":")
            _LIVE[name] = getattr(importlib.import_module(mod), cls)(**{**cfg, "name": name})
        return _LIVE[name]


def for_instance(instance: dict):
    """The grader of a dataset row: its own `grader` field, else the run's."""
    return get(instance.get("grader") or "")


def close_all() -> None:
    with _LOCK:
        for g in _LIVE.values():
            try:
                g.close()
            except Exception:  # noqa: BLE001 - best effort at exit
                pass
        _LIVE.clear()
