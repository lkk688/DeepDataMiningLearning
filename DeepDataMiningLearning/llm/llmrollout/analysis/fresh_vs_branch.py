"""After a stuck rollout's own continuation failed: branch from the stuck state, or start a fresh rollout?
Same 17 problems, both at context 131072 + fit_context. Spent prefix tokens are sunk, so cost = new output tokens.
  python3 analysis/fresh_vs_branch.py <states.jsonl> <branch_methods.jsonl> <fresh agent dir> <old 65K agent dir>
"""
import glob, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

states = {json.loads(l)["state_id"]: json.loads(l) for l in open(sys.argv[1])}
fail = {s["instance"]["instance_id"] for s in states.values() if not s["src_resolved"]}
br = defaultdict(lambda: defaultdict(list))    # kind -> problem -> [(tokens, solved)]
for l in open(sys.argv[2]):
    r = json.loads(l)
    s = states.get(r.get("state_id"))
    if "error" in r or not s or s["src_resolved"]:
        continue
    br[s["kind"]][s["instance"]["instance_id"]].append((r.get("out_tokens") or 0, r.get("reward") == 1.0))


def agent_runs(d):
    out, exits = defaultdict(list), Counter()
    for f in glob.glob(str(Path(d) / "*/rollout_*/reward_extra_info.json")):
        pid = Path(f).parent.parent.name
        if pid not in fail:
            continue
        e = json.load(open(f))
        out[pid].append((e.get("agent_output_tokens") or 0, bool(e.get("resolved"))))
        tj = glob.glob(str(Path(f).parent / "*.traj.json"))
        if tj:
            exits[json.load(open(tj[0])).get("info", {}).get("exit_status", "?")] += 1
    return out, exits


fresh, fx = agent_runs(sys.argv[3])
old, ox = agent_runs(sys.argv[4])
rng = random.Random(0)


def p_solved(att, budget, draws=400):
    ps = []
    for pid in sorted(fail):
        a = att.get(pid)
        if not a:
            ps.append(0.0); continue
        hit = 0
        for _ in range(draws):
            spent = 0
            while True:
                c, s = a[rng.randrange(len(a))]
                spent += c
                if spent > budget:
                    break
                if s:
                    hit += 1; break
        ps.append(hit / draws)
    return sum(ps) / len(ps)


B = [16384, 32768, 65536, 131072]
print(f"{len(fail)} problems where the stuck rollout's own continuation failed")
print("  attempts                     n  solved  rate  tokens/att  solves/M  problems solved   " + "  ".join(f"P@{b // 1024}K" for b in B))
rows = [("fresh rollout 131K (new)", fresh), ("fresh rollout 65K (old B)", old)] + \
       [(f"branch from {k}", br[k]) for k in ("stuck", "peak", "fresh_file")]
for name, att in rows:
    a = [x for v in att.values() for x in v]
    if not a:
        print(f"  {name:26s}  (none)"); continue
    tk, ok = sum(c for c, _ in a), sum(s for _, s in a)
    nprob = sum(any(s for _, s in v) for v in att.values())
    print(f"  {name:26s} {len(a):3d}  {ok:5d}  {ok / len(a):.2f}  {tk / len(a):9,.0f}  {ok / tk * 1e6:7.1f}   {nprob:3d}/{len(fail)}   "
          + "  ".join(f"{p_solved(att, b):.3f}" for b in B))
print("\nper problem (fresh 131K solved/n | branch-from-stuck solved/n):")
for pid in sorted(fail):
    f, s = fresh.get(pid, []), br["stuck"].get(pid, [])
    print(f"  {pid[-12:]}  fresh {sum(x for _, x in f)}/{len(f)}   stuck-branch {sum(x for _, x in s)}/{len(s)}")
print("\nexits fresh 131K:", dict(fx), "\nexits old 65K:", dict(ox))
