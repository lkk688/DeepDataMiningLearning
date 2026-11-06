"""Branch-method screen (configs/flashnext_branch_methods.yaml): stuck vs peak vs fresh_file, paired by source rollout.

  python3 analysis/branch_methods.py <states.jsonl> <branch_<label>.jsonl>
Per kind: continuations, solved rate, any-of-m per state, tokens per continuation, solves per million output tokens,
split by whether the source rollout's own continuation solved; paired differences between kinds; exit statuses.
"""
import json, statistics, sys
from collections import Counter, defaultdict

states = {json.loads(l)["state_id"]: json.loads(l) for l in open(sys.argv[1])}
res = defaultdict(list)
for l in open(sys.argv[2]):
    r = json.loads(l)
    if "error" not in r:
        res[r["state_id"]].append(r)
src = defaultdict(dict)   # source rollout -> kind -> state_id
for sid, s in states.items():
    src[s["src"]][s["kind"]] = sid
KINDS = ("stuck", "peak", "fresh_file")
print(f"{len(src)} source rollouts, {sum(len(v) for v in res.values())} continuations")
for group, keep in (("all", lambda s: True), ("continuation solved", lambda s: s["src_resolved"]),
                    ("continuation failed", lambda s: not s["src_resolved"])):
    print(f"\n{group}:")
    print("  kind        n   solved  rate   any-of-m  tokens/cont  solves/M  ModelQueryError  context events")
    for k in KINDS:
        rs, anyok, n_src = [], 0, 0
        for v in src.values():
            s = states[v[k]]
            if not keep(s):
                continue
            n_src += 1
            rr = res.get(v[k], [])
            rs += rr
            anyok += any(r.get("reward") == 1.0 for r in rr)
        if not rs:
            continue
        ok = sum(r.get("reward") == 1.0 for r in rs)
        tok = sum(r.get("out_tokens") or 0 for r in rs)
        mqe = sum(r.get("exit") == "ModelQueryError" for r in rs)
        ev = Counter(e.split()[0] for r in rs for e in (r.get("events") or []))
        print(f"  {k:10s} {len(rs):3d}  {ok:4d}   {ok / len(rs):.2f}   {anyok:3d}/{n_src:<3d}  {tok / len(rs):10,.0f}  "
              f"{ok / tok * 1e6 if tok else 0:7.1f}   {mqe:5d}   {dict(ev)}")
# paired: per source, solved-rate difference between kinds
print("\npaired per source (mean solved rate difference, sources where it differs +/-):")
for a, b in (("peak", "stuck"), ("fresh_file", "stuck"), ("fresh_file", "peak")):
    d = []
    for v in src.values():
        ra, rb = res.get(v[a], []), res.get(v[b], [])
        if ra and rb:
            d.append(statistics.mean(r.get("reward") == 1.0 for r in ra) - statistics.mean(r.get("reward") == 1.0 for r in rb))
    print(f"  {a} - {b}: {statistics.mean(d):+.3f}  (+{sum(x > 0 for x in d)} / -{sum(x < 0 for x in d)} of {len(d)})")
print("\nexits:", {k: dict(Counter(r.get("exit") for v in src.values() for r in res.get(v[k], []))) for k in KINDS})
