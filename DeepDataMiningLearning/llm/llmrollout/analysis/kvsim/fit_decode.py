"""Fit the decode step time from server logs: step ms = a + b*running + c*KV tokens (K)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serverlog import parse

P = "/data0/Developer/agentrl/runs/perf"
LOGS = {**{f"np{n}": f"{P}/batchagent_np/server_np{n}.log" for n in (4, 8, 12)},
        "base": f"{P}/flashnext_two_agents/server.batchagent.log",
        "stack2": f"{P}/flashnext_two_agents_stack_v2/server.ba_hist_mem.log"}
X, Y = [], []
for k, p in LOGS.items():
    if not os.path.exists(p):
        print("missing", p); continue
    dec, pre = parse(p)
    d = [x for x in dec if x["thr"] > 5 and x["running"] > 0]
    for x in d:
        X.append([1, x["running"], x["full"] / 1e3]); Y.append(x["running"] / x["thr"] * 1e3)
    new = sum(x["new"] for x in pre); cached = sum(x["cached"] for x in pre)
    print(f"{k}: decode lines {len(d)}, prefill lines {len(pre)}, hit {100*cached/max(1,new+cached):.1f}%, "
          f"running {np.mean([x['running'] for x in dec]):.2f}, queue {np.mean([x['queue'] for x in dec]):.2f}, "
          f"uncached prefill {new/1e6:.2f}M")
X, Y = np.array(X), np.array(Y)
c, *_ = np.linalg.lstsq(X, Y, rcond=None)
pred = X @ c
r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
print(f"step ms = {c[0]:.2f} + {c[1]:.3f}*running + {c[2]:.4f}*KV(K tokens)  R2 {r2:.3f} n {len(Y)} median |err| {np.median(abs(Y-pred)):.2f} ms")
