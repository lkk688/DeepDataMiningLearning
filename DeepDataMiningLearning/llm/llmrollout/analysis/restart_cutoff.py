"""Fixed restart cutoff c: a rollout not solved by c output tokens is stopped and a fresh one started. From the online
run (stop on pass, so a solved rollout's tokens = its solve time). Equal budget per problem, attempts drawn with
replacement from the problem's rollouts; also the pooled solves per M tokens.
  python3 analysis/restart_cutoff.py turns.jsonl
"""
import json, sys
import numpy as np
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1]) if '"online"' in l]
roll = {}
for r in rows:
    a = roll.setdefault(r["src"], {"pid": r["pid"], "tot": 0, "ok": r["final"]})
    a["tot"] = max(a["tot"], r["tok"])
by = defaultdict(list)
for a in roll.values():
    by[a["pid"]].append((a["tot"], a["ok"]))
rng = np.random.default_rng(0)
def p_solved(att, B, draws=400):
    out = []
    for a in att.values():
        hit = 0
        for _ in range(draws):
            s = 0
            while True:
                c, ok = a[rng.integers(len(a))]; s += c
                if s > B: break
                if ok: hit += 1; break
        out.append(hit / draws)
    return np.array(out)
print("%d rollouts, %d problems" % (len(roll), len(by)))
cuts = [16384, 24576, 32768, 40960, 49152, 10**9]
ref = None
print("cutoff   solves/M   P@64K          P@128K         P@192K")
for c in cuts:
    att = {p: [(min(t, c), int(ok and t <= c)) for t, ok in v] for p, v in by.items()}
    a = [x for v in att.values() for x in v]
    rate = sum(o for _, o in a) / sum(t for t, _ in a) * 1e6
    ps = [p_solved(att, B) for B in (65536, 131072, 196608)]
    if ref is None and c == 10**9: pass
    print(("%5s" % ("none" if c == 10**9 else f"{c // 1024}K")) + f"   {rate:7.2f}   " + "   ".join(f"{p.mean():.3f}" for p in ps))
