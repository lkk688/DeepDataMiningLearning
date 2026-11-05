"""Concurrency sweep: for each N, N independent short prompts and N samples (T=0.7, distinct seeds) of one shared
`sweep.prefix`-token context, the shape of a pass@k or branching harvest. Records aggregate tok/s, every request's
TTFT and decode speed (clients/rollout_client.py) to rollouts.jsonl, keyed by the variant's label."""
from __future__ import annotations

import json
import os

from .common import NO_THINK, client_python, run_logged


def run(spec, url, out):
    sw = spec.sweep
    env = {**os.environ, "TOKENIZER_JSON": spec.tokenizer_json()}
    cmd = [client_python(spec), "rollout_client.py", "--url", url, "--model", spec.served_name(),
           "--label", spec.label, "--out", out / "rollouts.jsonl", "--n", *map(str, sw.ns),
           "--prefix", str(sw.prefix), "--max-tokens", str(sw.max_tokens), "--extra", json.dumps(NO_THINK)]
    rc = run_logged(cmd, out / f"sweep.{spec.label}.log", cwd=spec.clients(), env=env)
    return {"workload": "sweep", "rc": rc}
