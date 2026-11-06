"""What to do at a stuck point? Offline policy simulation on the 24 stuck states of the branch-method screen.

From the stuck point on (the prefix is sunk), a policy spends tokens on
  branch   a continuation from the stuck state (the measured stuck-kind branches, drawn without replacement)
  fresh    a fresh rollout of the problem (drawn with replacement; stop-on-pass, so a pass costs its tokens to the pass)
Policies: restart now; k branches then restart (k = 1, 2); branches only. P(solved within T tokens after the stuck
point) averaged over states, split by how the state turned out, bootstrap over states for the difference to
"restart now". Pools: fresh rollouts at 131K for the 17 failed-continuation problems, the 65K online rollouts for
the other 7 (no 131K run there; those states are rarely restarted). --pool-peak adds the peak branches (as good
as stuck in the screen) to get 4 branch samples per state.
  python3 analysis/stuck_policy.py <states.jsonl> <branch_methods.jsonl> <fresh 131K agent dir> <65K agent dir> [--pool-peak]
"""
import glob, json, random, sys
from collections import defaultdict
from pathlib import Path

pool_peak = "--pool-peak" in sys.argv
argv = [a for a in sys.argv if not a.startswith("--")]
states = {json.loads(l)["state_id"]: json.loads(l) for l in open(argv[1])}
src = {}                                        # source rollout -> {pid, good}
for s in states.values():
    src.setdefault(s["src"], {"pid": s["instance"]["instance_id"], "good": bool(s["src_resolved"]),
                              "sids": set()})["sids"].add(s["state_id"])
kinds = {"stuck", "peak"} if pool_peak else {"stuck"}
br = defaultdict(list)                          # source rollout -> [(tokens, solved)]
for l in open(argv[2]):
    r = json.loads(l)
    s = states.get(r.get("state_id"))
    if s and "error" not in r and s["kind"] in kinds:
        br[s["src"]].append((r.get("out_tokens") or 0, r.get("reward") == 1.0))


def agent_runs(d):
    out = defaultdict(list)
    for f in glob.glob(str(Path(d) / "*/rollout_*/reward_extra_info.json")):
        e = json.load(open(f))
        out[Path(f).parent.parent.name].append((e.get("agent_output_tokens") or 0, bool(e.get("resolved"))))
    return out


new, old = agent_runs(argv[3]), agent_runs(argv[4])
fresh = {v["pid"]: (new.get(v["pid"]) or old.get(v["pid"])) for v in src.values()}
rng = random.Random(0)
POL = {"restart now": 0, "1 branch, then restart": 1, "2 branches, then restart": 2, "branches only": 99}
T = [16384, 32768, 65536, 131072]
CAP = 262144


def run(s, k):
    """tokens to the first pass (CAP+1 = none within CAP) under policy k for source rollout s."""
    spent, b = 0, br[s][:]
    rng.shuffle(b)
    for c, ok in b[:k]:
        if ok:
            return spent + c
        spent += c
    if k == 99:
        return CAP + 1
    pool = fresh[src[s]["pid"]]
    while spent <= CAP:
        c, ok = pool[rng.randrange(len(pool))]
        if ok:
            return spent + c
        spent += c
    return CAP + 1


D = 2000
res = {p: {s: [run(s, k) for _ in range(D)] for s in src} for p, k in POL.items()}
P = {p: {s: [sum(x <= t for x in v) / D for t in T] for s, v in r.items()} for p, r in res.items()}
E = {p: {s: sum(min(x, CAP) for x in v) / D for s, v in r.items()} for p, r in res.items()}
print(f"{len(src)} stuck states ({sum(v['good'] for v in src.values())} whose continuation solved), "
      f"branch samples/state {min(len(br[s]) for s in src)}-{max(len(br[s]) for s in src)} "
      f"({'stuck+peak' if pool_peak else 'stuck'}), {D} draws")


def boot(diff, n=2000):
    m = []
    for _ in range(n):
        xs = [diff[rng.randrange(len(diff))] for _ in diff]
        m.append(sum(xs) / len(xs))
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n)]


for group, keep in (("all", lambda v: True), ("continuation solved", lambda v: v["good"]),
                    ("continuation failed", lambda v: not v["good"])):
    ss = [s for s, v in src.items() if keep(v)]
    print(f"\n{group} ({len(ss)} states)   P(solved within T after the stuck point); E[tokens] capped at 256K")
    print("  policy                       " + "  ".join(f"P@{t // 1024:>3d}K" for t in T) + "   E[tok]")
    for p in POL:
        ps = [sum(P[p][s][i] for s in ss) / len(ss) for i in range(len(T))]
        print(f"  {p:28s} " + "  ".join(f"{x:6.3f}" for x in ps) + f"  {sum(E[p][s] for s in ss) / len(ss):8,.0f}")
    if group == "all":
        print("  difference to 'restart now' at P@32K / P@64K, 95% bootstrap over states:")
        for p in list(POL)[1:]:
            cells = []
            for i in (1, 2):
                d = [P[p][s][i] - P["restart now"][s][i] for s in ss]
                lo, hi = boot(d)
                cells.append(f"{sum(d) / len(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"    {p:26s} " + "   ".join(cells))

# does the first branch predict the second? (states with >= 2 branch samples)
pairs = [(a[1], b[1]) for s in src for i, a in enumerate(br[s]) for b in br[s][i + 1:]]
f1 = [b for a, b in pairs if not a] + [a for a, b in pairs if not b]
s1 = [b for a, b in pairs if a] + [a for a, b in pairs if b]
print(f"\nbranch pairs from one state: P(other solves | one failed) {sum(f1) / max(len(f1), 1):.2f} (n={len(f1)}), "
      f"P(other solves | one solved) {sum(s1) / max(len(s1), 1):.2f} (n={len(s1)}); "
      f"fresh rollout rate on these problems "
      f"{sum(ok for v in fresh.values() for _, ok in v) / sum(len(v) for v in fresh.values()):.2f}")
