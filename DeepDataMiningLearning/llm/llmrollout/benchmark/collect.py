"""Collect a run folder into this benchmark: the raw rows as they are, plus servers.json (one record per variant, read
from its server log) and, for agent runs, agent.json.

  servers.json  label -> engine, the launch arguments that matter (memory, concurrency, MTP, KV/state split,
                schedule policy), capacity (state-slot cap and pool, KV tokens) and what the run reached (peak running
                requests, peak slots in use, MTP acceptance length, prefix-cache hit share)
  agent.json    label -> wall time, token counters before/after (generated, prompt, served from cache), episodes
                and how they ended, solved

Works on llmrollout output folders (server.<label>.log, agent.jsonl) and on the earlier script layout
(server_<label>.log; agent runs as mt_<label>.m0/.m1/.wall_s with mt_out_<label>/).

    python collect.py <run folder> <destination folder> [--labels a b ...]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import statistics
from collections import Counter
from pathlib import Path

SGLANG_ARGS = ("mem_fraction_static", "max_running_requests", "mamba_full_memory_ratio", "max_mamba_cache_size",
               "mamba_radix_cache_strategy", "mamba_ssm_dtype", "speculative_algorithm", "speculative_num_steps",
               "schedule_policy", "kv_cache_dtype", "context_length", "enable_linear_replayssm_spec",
               "enable_hierarchical_cache", "hicache_size", "radix_eviction_policy", "page_size")
VLLM_ARGS = ("gpu_memory_utilization", "max_num_seqs", "max_model_len", "kv_cache_memory_bytes", "kv_cache_dtype",
             "speculative_config", "moe_backend", "mamba_block_size", "mamba_ssm_cache_dtype", "enable_prefix_caching")


def ints(pattern, text):
    return [int(x.replace(",", "")) for x in re.findall(pattern, text)]


def sglang_record(log: str) -> dict:
    m = re.search(r"server_args=(\{.*?\})\n", log)
    args = {}
    if m:
        try:
            args = ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            args = {}
    cap = re.search(r"capped to (\d+) by the mamba state cache \(max_mamba_cache_size=(\d+), (\d+) state", log)
    pool = re.search(r"max_mamba_cache_size: (\d+)", log)
    acc = [float(x) for x in re.findall(r"accept len: ([\d.]+)", log)]
    new, cached = sum(ints(r"#new-token: (\d+)", log)), sum(ints(r"#cached-token: (\d+)", log))
    return {"engine": "sglang", "args": {k: args.get(k) for k in SGLANG_ARGS if k in args},
            "slot_cap": int(cap.group(1)) if cap else None, "slots_per_request": int(cap.group(3)) if cap else None,
            "slot_pool": int(pool.group(1)) if pool else None,
            "kv_tokens": max(ints(r"max_total_num_tokens=(\d+)", log), default=None),
            "peak_running": max(ints(r"#running-req: (\d+)", log), default=0),
            "peak_slots_used": max(ints(r"mamba num: (\d+)", log), default=0),
            "mtp_accept_len": round(statistics.mean(acc), 2) if acc else None,
            "prefix_hit_share": round(cached / (cached + new), 3) if cached + new else None,
            "crashed": bool(re.search(r"Traceback|OutOfMemoryError|Not enough space for mamba|Can not alloc mamba", log))}


def vllm_record(log: str) -> dict:
    m = re.search(r"non-default args: (\{.*\})", log)
    args = {}
    if m:
        try:
            args = ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            args = {}
    kv, hit = ints(r"GPU KV cache size: ([\d,]+) tokens", log), re.findall(r"Prefix cache hit rate: ([\d.]+)%", log)
    acc = re.findall(r"Mean acceptance length: ([\d.]+)", log)
    return {"engine": "vllm", "args": {k: str(args[k]) for k in VLLM_ARGS if k in args},
            "kv_tokens": kv[-1] if kv else None, "peak_running": max(ints(r"Running: (\d+) reqs", log), default=0),
            "mtp_accept_len": float(acc[-1]) if acc else None,
            "prefix_hit_share": round(float(hit[-1]) / 100, 3) if hit else None,
            "crashed": bool(re.search(r"Traceback|OutOfMemoryError", log))}


def server_logs(run: Path) -> dict:
    out = {}
    for p in sorted(run.glob("server.*.log")) + sorted(run.glob("server_*.log")):
        label = p.name[len("server."):-len(".log")] if p.name.startswith("server.") else p.name[len("server_"):-len(".log")]
        out[label] = p
    return out


def counters(path: Path) -> dict:
    out = {}
    for line in open(path):
        m = re.match(r"(sglang:\w+)\{[^}]*\} ([0-9.e+]+)", line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0) + float(m.group(2))
    return out


def agent_records(run: Path) -> dict:
    rows = {}
    for r in map(json.loads, open(run / "agent.jsonl")) if (run / "agent.jsonl").exists() else []:   # llmrollout
        rows[r["label"]] = {"wall_s": r["wall_s"], "generated": r.get("delta_generation_tokens_total", 0),
                            "prompt": r.get("delta_prompt_tokens_total", 0), "cached": r.get("delta_cached_tokens_total", 0),
                            "results": run / f"agent_{r['label']}/results.jsonl"}
    for w in sorted(run.glob("mt_*.wall_s")):                                                    # earlier layout
        label = w.name[3:-len(".wall_s")]
        a, b = counters(run / f"mt_{label}.m0"), counters(run / f"mt_{label}.m1")
        d = {k: b.get(f"sglang:{k}", 0) - a.get(f"sglang:{k}", 0) for k in
             ("generation_tokens_total", "prompt_tokens_total", "cached_tokens_total")}
        rows[label] = {"wall_s": int(w.read_text()), "generated": d["generation_tokens_total"],
                       "prompt": d["prompt_tokens_total"], "cached": d["cached_tokens_total"],
                       "results": run / f"mt_out_{label}/results.jsonl"}
    out = {}
    for label, r in rows.items():
        status = Counter(json.loads(l)["exit_status"] for l in open(r["results"])) if r["results"].exists() else Counter()
        out[label] = {"wall_s": r["wall_s"], "generated_tokens": int(r["generated"]), "prompt_tokens": int(r["prompt"]),
                      "cached_prompt_tokens": int(r["cached"]),
                      "generated_tokens_per_hour": int(r["generated"] / max(r["wall_s"], 1) * 3600),
                      "cached_share": round(r["cached"] / r["prompt"], 3) if r["prompt"] else None,
                      "prefill_recomputed": int(r["prompt"] - r["cached"]), "episodes": sum(status.values()),
                      "solved": sum(n for s, n in status.items() if s.endswith("Pass")), "exit_status": dict(status)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("dest"); ap.add_argument("--labels", nargs="*", default=[])
    a = ap.parse_args()
    run, dest = Path(a.run), Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    keep = set(a.labels)
    for name in ("rollouts.jsonl", "passk.jsonl"):
        if (run / name).exists():
            rows = [l for l in open(run / name) if not keep or json.loads(l)["label"] in keep]
            if rows:
                (dest / name).write_text("".join(rows))
    servers = {}
    for label, p in server_logs(run).items():
        bare = label[3:] if label.startswith("mt_") else label     # earlier layout: agent servers are server_mt_<label>
        if keep and label not in keep and bare not in keep:
            continue
        text = p.read_text(errors="replace")
        servers[label] = sglang_record(text) if ("max_total_num_tokens" in text or "server_args=" in text) else vllm_record(text)
    (dest / "servers.json").write_text(json.dumps(servers, indent=1) + "\n")
    agent = {k: v for k, v in agent_records(run).items() if not keep or k in keep}
    if agent:
        (dest / "agent.json").write_text(json.dumps(agent, indent=1) + "\n")
    for cfg in run.glob("config.*.yaml"):                                                        # llmrollout runs
        shutil.copy(cfg, dest / cfg.name)
    print(f"{run} -> {dest}: {len(servers)} servers, {len(agent)} agent runs")


if __name__ == "__main__":
    main()
