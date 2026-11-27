"""Out-of-sample check: the calibrated simulator against two nonv50 runs at 8 episodes per server (not used to fit)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvsim import Params, simulate, load_groups
from serverlog import parse

P = "/data0/Developer/agentrl/runs/perf"
CAL = dict(prefill_rate=18000, client_overhead=0.8, q_prev=0.5, reserve=8192, ttl=30, ttl_min_running=8)
RUNS = [("base BatchAgent (no replay)", "flashnext_two_agents_tbagent_batchagent.jsonl", "noreplay",
         f"{P}/flashnext_two_agents/server.batchagent.log", f"{P}/flashnext_two_agents/tbagent.jsonl", "batchagent"),
        ("history fix (replay)", "flashnext_two_agents_history_tbagent_ba_history.jsonl", "replay",
         f"{P}/flashnext_two_agents_history/server.ba_history.log", f"{P}/flashnext_two_agents_history/tbagent.jsonl", "ba_history")]
for name, trace, rule, log, tj, label in RUNS:
    dec, pre = parse(log) if os.path.exists(log) else ([], [])
    new = sum(x["new"] for x in pre); cached = sum(x["cached"] for x in pre)
    wall = next((json.loads(l)["wall_s"] / 3600 for l in open(tj) if json.loads(l)["label"] == label), float("nan"))
    qm = sum(x["queue"] for x in dec) / max(1, len(dec))
    r = simulate(load_groups(trace), Params(reuse=rule, **CAL), 8)
    print(f"{name}: wall {r['wall_h']:.2f} h (meas {wall:.2f}), hit {r['hit']:.1%} (meas {cached/max(1,new+cached):.1%}), "
          f"queue {r['queue']:.2f} (meas {qm:.2f}), gen {r['gen_tok_h']/1e6:.2f}M/h, uncached prefill {r['prefill_M']:.2f}M (meas {new/1e6:.2f}M)")
