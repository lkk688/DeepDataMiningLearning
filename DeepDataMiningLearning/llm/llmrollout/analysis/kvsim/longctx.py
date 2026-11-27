"""Longer contexts: the same episodes with every prompt scaled (x2 ~ 64K, x4 ~ 128K max context), tool times and
generated tokens unchanged. Stock FCFS vs LPM at several caps, and the smaller-state KV gain."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvsim import Params, simulate
from experiments import workload, row, CAL, CAPS

base = workload("flashnext_two_agents_history_tbagent_ba_history.jsonl", reps=2)
for scale in (2, 4):
    W = [[dict(eid=e["eid"], turns=[dict(t, prompt=min(126_000, t["prompt"] * scale)) for t in e["turns"]]) for e in g] for g in base]
    mx = max(max(t["prompt"] for t in e["turns"]) for g in W for e in g)
    print(f"== prompts x{scale}, capped at 126K (max prompt {mx//1000}K); columns: episodes per server {CAPS}", flush=True)
    for name, kw in (("stock: LRU, FCFS", dict(policy="fcfs", ttl=0)), ("LRU, LPM", dict(policy="lpm", ttl=0)),
                     ("LPM + smaller state (+88K KV)", dict(policy="lpm", ttl=0, kv_pool=207_872 + 88_000))):
        print(row(name, [simulate(W, Params(reuse="replay", **{**CAL, **kw}), c) for c in CAPS]), flush=True)
