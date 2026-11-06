"""Tabulate an llmrollout output folder, one block per variant:

  server  from server.<label>.log. SGLang: state-slot cap, slot pool, KV tokens, peak running requests, peak slots in
          use, mean MTP acceptance length, prefix-hit share (cached / (cached + new) prefill tokens).
          vLLM: KV cache size, last prefix-cache hit rate, peak running requests.
  sweep   rollouts.jsonl: aggregate tok/s and TTFT (median, max) per test and N.
  passk   passk.jsonl: pass@1, pass@k, verified-correct samples per minute, TTFT.
  agent   agent.jsonl + agent_<label>/results.jsonl: wall time, generated tokens per hour, share of prompt tokens
          served from the cache, prefill recomputed, solved episodes. "ModelQueryError" episodes ran out of context;
          the harness still grades their last solution.
  branch  branch.jsonl + branch_<label>.jsonl: continuations, solved, states and problems rescued (any branch passes),
          rescued problems per GPU-hour, generated tokens per hour, cached share of prompt tokens.
  solve   solve.jsonl + problems_<label>.jsonl: problems solved under the variant's policy, output tokens spent,
          generated tokens per hour, cached share (report.py has P(solved within T) and the paired differences).

    python -m llmrollout.summarize <out_dir>
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def ints(pattern, text):
    return [int(x.replace(",", "")) for x in re.findall(pattern, text)]


def server_line(log: str) -> str:
    if "#running-req" in log or "max_total_num_tokens" in log:          # SGLang
        cap = re.search(r"capped to (\d+) by the mamba state cache \(max_mamba_cache_size=(\d+), (\d+) state", log)
        pool = re.search(r"max_mamba_cache_size: (\d+)", log)
        acc = [float(x) for x in re.findall(r"accept len: ([\d.]+)", log)]
        new, cached = sum(ints(r"#new-token: (\d+)", log)), sum(ints(r"#cached-token: (\d+)", log))
        kv = max(ints(r"max_total_num_tokens=(\d+)", log), default="-")
        running = max(ints(r"#running-req: (\d+)", log), default=0)
        slots = max(ints(r"mamba num: (\d+)", log), default=0)
        capped = f"cap {cap.group(1)} ({cap.group(3)} slots/req)" if cap else "not slot-bound"
        return (f"sglang: {capped}, slots {pool.group(1) if pool else '-'}, kv {kv} tokens, peak running {running},"
                f" peak slots {slots}, accept {statistics.mean(acc) if acc else 0:.2f},"
                f" hits {cached / max(cached + new, 1):.1%}")
    kv, hit = ints(r"GPU KV cache size: ([\d,]+) tokens", log), re.findall(r"Prefix cache hit rate: ([\d.]+)%", log)
    acc = re.findall(r"Mean acceptance length: ([\d.]+)", log)
    running = max(ints(r"Running: (\d+) reqs", log), default=0)
    return (f"vllm: kv {kv[-1] if kv else '-'} tokens, hit {hit[-1] + '%' if hit else '-'},"
            f" peak running {running}, accept {acc[-1] if acc else '-'}")


def jsonl(path: Path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def main(out: Path):
    labels = [p.name[:-5] for p in sorted(out.glob("*.done"))]
    sweep, passk, agent, branch, solve = defaultdict(dict), defaultdict(list), {}, {}, {}
    for r in jsonl(out / "rollouts.jsonl"):
        t = sorted(r["ttft_s"])
        sweep[r["label"]][(r["test"], r["n"])] = (r["aggregate_tok_s"], t[len(t) // 2], t[-1])
    for r in jsonl(out / "passk.jsonl"):
        passk[r["label"]].append(r)
    for r in jsonl(out / "agent.jsonl"):
        agent[r["label"]] = r
    for r in jsonl(out / "branch.jsonl"):
        branch[r["label"]] = r
    for r in jsonl(out / "solve.jsonl"):
        solve[r["label"]] = r
    for label in labels:
        status = (out / f"{label}.done").read_text().strip()
        log = out / f"server.{label}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        crash = " CRASH" if re.search(r"Not enough space for mamba|Can not alloc mamba|OutOfMemoryError|Traceback", text) else ""
        print(f"{label}  [{status}]{crash}\n  {server_line(text) if text else '(no server log)'}")
        for (test, n), (agg, p50, mx) in sorted(sweep.get(label, {}).items()):
            print(f"  sweep {test:11s} n={n:3d}  {agg:7.1f} tok/s  ttft p50 {p50:6.2f} s  max {mx:6.2f} s")
        for r in passk.get(label, []):
            if r["suite"] == "determinism":
                print(f"  passk determinism  repeat {r['repeat_identical']}/{r['tasks']}  batched {r['batched_identical']}/{r['tasks']}")
            else:
                k = r["k"]
                print(f"  passk {r['suite']:10s} pass@1 {r['pass@1']:.3f}  pass@{k} {r[f'pass@{k}']:.3f}"
                      f"  {r['correct_per_min']:6.1f} correct/min  ttft p50 {r['ttft_s_p50']} s  errors {r['errors']}")
        if label in branch:
            b = branch[label]
            gen, prompt, cached = (b.get(f"delta_{k}_tokens_total", 0) for k in ("generation", "prompt", "cached"))
            rows = [r for r in jsonl(out / f"branch_{label}.jsonl") if "error" not in r]
            solved = [r for r in rows if r.get("reward") == 1.0]
            states = {r["state_id"] for r in solved}
            problems = {s.split("/")[0] for s in states}
            hours = max(b["wall_s"], 1) / 3600
            print(f"  branch {b['wall_s']} s, {len(rows)} continuations ({sum('error' in r for r in jsonl(out / f'branch_{label}.jsonl'))} errors),"
                  f" {len(solved)} solved, {len(states)} states / {len(problems)} problems rescued"
                  f" ({len(problems) / hours:.1f} problems per GPU-hour), {int(gen / hours):,} generated tok/h,"
                  f" cached {cached / max(prompt, 1):.1%} of {int(prompt):,} prompt tokens")
        if label in solve:
            v = solve[label]
            gen, prompt, cached = (v.get(f"delta_{k}_tokens_total", 0) for k in ("generation", "prompt", "cached"))
            probs = jsonl(out / f"problems_{label}.jsonl")
            spent = sum(r["spent"] for r in probs)
            print(f"  solve {v['wall_s']} s, policy {v['policy']['name']}, {sum(r['solved'] for r in probs)}/{len(probs)}"
                  f" problems solved, {spent:,} output tokens ({spent / max(len(probs), 1):,.0f}/problem),"
                  f" {int(gen / max(v['wall_s'], 1) * 3600):,} generated tok/h, cached {cached / max(prompt, 1):.1%}")
        if label in agent:
            a = agent[label]
            gen, prompt, cached = (a.get(f"delta_{k}_tokens_total", 0) for k in ("generation", "prompt", "cached"))
            status_counts = Counter(r["exit_status"] for r in jsonl(out / f"agent_{label}/results.jsonl"))
            passed = sum(n for s, n in status_counts.items() if s.endswith("Pass"))
            print(f"  agent {a['wall_s']} s, {int(gen / max(a['wall_s'], 1) * 3600):,} generated tok/h,"
                  f" cached {cached / max(prompt, 1):.1%} of {int(prompt):,} prompt tokens,"
                  f" recomputed {int(prompt - cached):,}, solved {passed}/{sum(status_counts.values())}"
                  f"{' (gate)' if a.get('gate') else ''}")
            print(f"        {dict(status_counts)}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
