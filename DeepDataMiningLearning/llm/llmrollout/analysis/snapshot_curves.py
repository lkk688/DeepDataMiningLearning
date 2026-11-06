"""Read snapshot curves (harness/snapshot.py): how good were rollouts along the way, and what would pruning and
branching rules have done? Prints a report; every number is computed from curves.jsonl.
  python3 analysis/snapshot_curves.py <snapshots>/curves.jsonl
"""
import json, statistics, sys
from collections import Counter

rows = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in rows if "error" not in r and r["steps"]]
print(f"{len(rows)} rollouts, {len(rows) - len(ok)} replay errors, {len({r['instance_id'] for r in ok})} problems")
win = [r for r in ok if r["final"]["resolved"]]
lose = [r for r in ok if not r["final"]["resolved"]]
print(f"final: {len(win)} solved, {len(lose)} failed;  replayed final frac matches the recorded one within 0.02 on "
      f"{sum(abs(r['steps'][-1]['frac'] - (r['final']['frac'] or 0)) < 0.02 for r in ok)}/{len(ok)}")

def peak(r):
    return max(s["frac"] for s in r["steps"])

# 1. failed rollouts that were right or nearly right earlier
print("\n1. failed rollouts: best pass fraction reached along the way vs the final one")
for th in (1.0, 0.9, 0.7, 0.5):
    n = sum(peak(r) >= th - 1e-9 for r in lose)
    print(f"   reached >= {th:.1f} at some point: {n}/{len(lose)} ({n / max(len(lose), 1):.0%})")
drops = [peak(r) - r["steps"][-1]["frac"] for r in lose]
print(f"   dropped from their best by >= 0.2: {sum(d >= 0.2 for d in drops)}/{len(lose)};  ended at their best: "
      f"{sum(d < 1e-9 for d in drops)}/{len(lose)};  final frac 0 (no working file at the end): "
      f"{sum(r['steps'][-1]['frac'] == 0 for r in lose)}/{len(lose)}")

# 2. early prediction: pass fraction after T output tokens vs the final outcome
def frac_at(r, t):
    f = 0.0
    for s in r["steps"]:
        if s["tokens"] > t:
            break
        f = s["frac"]
    return f

print("\n2. pass fraction after T output tokens -> P(final success)   (rollouts still running at T only)")
for t in (8192, 16384, 24576, 32768, 40960, 49152):
    alive = [r for r in ok if r["total_tokens"] > t]
    if not alive:
        continue
    groups = {"0": [r for r in alive if frac_at(r, t) == 0], "(0,0.5)": [r for r in alive if 0 < frac_at(r, t) < 0.5],
              "[0.5,1)": [r for r in alive if 0.5 <= frac_at(r, t) < 1], "1": [r for r in alive if frac_at(r, t) >= 1]}
    cells = "  ".join(f"{k}: {sum(r['final']['resolved'] for r in g)}/{len(g)}" for k, g in groups.items())
    print(f"   T={t // 1024:2d}K  running {len(alive):3d}   {cells}")

# 3. pruning rule: stop a rollout whose answer still passes nothing after T tokens
print("\n3. prune 'pass fraction still 0 after T tokens': tokens saved vs solved rollouts lost")
total = sum(r["total_tokens"] for r in ok)
for t in (16384, 24576, 32768, 40960):
    pruned = [r for r in ok if r["total_tokens"] > t and frac_at(r, t) == 0]
    saved = sum(r["total_tokens"] - t for r in pruned)
    lost = sum(r["final"]["resolved"] for r in pruned)
    print(f"   T={t // 1024:2d}K  pruned {len(pruned):3d}  tokens saved {saved / total:.0%}  solved rollouts lost "
          f"{lost}/{len(win)}  problems that lose every solve: "
          f"{len({r['instance_id'] for r in win} - {r['instance_id'] for r in win if r not in pruned})}")

# 4. where failed-but-once-better rollouts peaked: the natural branch point
better = [r for r in lose if peak(r) - r["steps"][-1]["frac"] >= 0.2]
if better:
    pos = [next(s["tokens"] for s in r["steps"] if s["frac"] == peak(r)) / max(r["total_tokens"], 1) for r in better]
    print(f"\n4. failed rollouts that were >= 0.2 better earlier: {len(better)}; their best came at "
          f"{statistics.median(pos):.0%} of their tokens (median), peak frac median {statistics.median(peak(r) for r in better):.2f}")

# 5. tokens spent after the answer first passed everything
after = [r["total_tokens"] - next(s["tokens"] for s in r["steps"] if s["frac"] >= 1) for r in ok if peak(r) >= 1]
if after:
    print(f"\n5. rollouts that reached a full pass: {len(after)}; output tokens spent after that point: median {statistics.median(after):,.0f}, "
          f"{sum(after) / total:.0%} of all tokens")

# per problem: how many of its 4 rollouts solved, and how many failed ones had been right
print("\n6. per problem (4 rollouts each): solved rollouts -> problems;  failed rollouts that reached 1.0 earlier:",
      sum(peak(r) >= 1 for r in lose))
print("  ", dict(sorted(Counter(sum(r["final"]["resolved"] for r in ok if r["instance_id"] == p) for p in {r["instance_id"] for r in ok}).items())))
