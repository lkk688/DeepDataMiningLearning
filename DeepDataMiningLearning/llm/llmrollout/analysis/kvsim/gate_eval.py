"""The gate's AIMD bound against fixed caps, on a stock (FCFS) and an LPM server."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvsim import Params, simulate
from experiments import workload, CAL

W = workload("flashnext_two_agents_history_tbagent_ba_history.jsonl")
for sname, kw in (("stock FCFS", dict(policy="fcfs", ttl=0)), ("LPM", dict(policy="lpm", ttl=0))):
    P = Params(reuse="replay", **{**CAL, **kw})
    for c in (6, 8, 12):
        r = simulate(W, P, c)
        print(f"{sname:10s} fixed cap {c:2d}: {r['eps_h']:5.1f} rollouts/h, hit {r['hit']:.0%}, turn latency {r['lat_mean']:4.0f} s", flush=True)
    for start in (12, 24):
        for ml in (0.15, 0.25, 0.4):
            r = simulate(W, P, start, admit="aimd", gate=dict(max_loss=ml))
            print(f"{sname:10s} AIMD start {start:2d} max_loss {ml}: {r['eps_h']:5.1f} rollouts/h, hit {r['hit']:.0%}, "
                  f"turn latency {r['lat_mean']:4.0f} s, mean L {r['L_mean']:.1f}", flush=True)
