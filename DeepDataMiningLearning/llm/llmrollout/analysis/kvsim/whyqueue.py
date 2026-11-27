"""What is full while requests queue (sweep logs)."""
import sys
import numpy as np
sys.path.insert(0, ".")
from serverlog import parse

def med(L, k):
    return np.median([x[k] for x in L]) if L else float("nan")

for n in (4, 8, 12):
    dec, pre = parse(f"/data0/Developer/agentrl/runs/perf/batchagent_np/server_np{n}.log")
    q = [x for x in dec if x["queue"] > 0]
    nq = [x for x in dec if x["queue"] == 0]
    print(f"np{n}: decode lines {len(dec)}, with queue {len(q)}")
    if q:
        print(f"   queued:   KV usage med {med(q,'usage'):.2f} p90 {np.percentile([x['usage'] for x in q], 90):.2f}, "
              f"mamba usage med {med(q,'mamba_use'):.2f} p90 {np.percentile([x['mamba_use'] for x in q], 90):.2f}, "
              f"mamba num med {med(q,'mamba'):.0f}, running med {med(q,'running'):.0f}")
    print(f"   no queue: KV usage med {med(nq,'usage'):.2f}, mamba usage med {med(nq,'mamba_use'):.2f}, running med {med(nq,'running'):.0f}")
    print(f"   prefill lines: mamba usage med {med(pre,'mamba_use'):.2f} p90 {np.percentile([x['mamba_use'] for x in pre], 90):.2f}, "
          f"KV usage med {med(pre,'usage'):.2f} p90 {np.percentile([x['usage'] for x in pre], 90):.2f}")
