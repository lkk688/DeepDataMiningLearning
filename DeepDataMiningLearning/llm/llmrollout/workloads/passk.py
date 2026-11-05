"""pass@k: k sampled answers per task, checked by a verifier (clients/passk_eval.py; GSM8K final number, HumanEval
unit tests in a subprocess), `passk.conc` requests in flight. Records pass@1, pass@k, verified-correct samples per
minute and TTFT to passk.jsonl, and greedy repeatability (alone vs batched) when `determinism` is in the suites."""
from __future__ import annotations

import json

from .common import NO_THINK, client_python, run_logged


def run(spec, url, out):
    p = spec.passk
    cmd = [client_python(spec), "passk_eval.py", "--url", url, "--model", spec.served_name(), "--label", spec.label,
           "--out", out / "passk.jsonl", "--suites", *p.suites, "--tasks", str(p.tasks), "--k", str(p.k),
           "--conc", str(p.conc), "--max-tokens", str(p.max_tokens), "--extra", json.dumps(NO_THINK)]
    rc = run_logged(cmd, out / f"passk.{spec.label}.log", cwd=spec.clients())
    return {"workload": "passk", "rc": rc}
