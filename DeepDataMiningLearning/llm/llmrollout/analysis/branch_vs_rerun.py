#!/usr/bin/env python3
"""Branching vs independent re-runs at equal output tokens (configs/flashnext_branch_vs_rerun.yaml).

Attempts per problem, by strategy:
  A  independent rollouts (earlier runs on disk): one attempt per rollout, its output tokens and final reward
  B  online-graded rollouts (stop at the first full pass, keep the best version): one attempt per rollout
  C  B, but a rollout with a stuck state is cut there: its attempt is the prefix plus every branch from that state
     (tokens of all m branches counted, solved when any branch is); rollouts without a state count as in B
For a token budget T, a problem is solved when a solved attempt completes within T, the attempts taken in random
order (the mean over orders); attempts run out before T when a strategy has too few. Also: solves per million output
tokens, and for each stuck state the B rollout's own continuation vs its branches.

  python analysis/branch_vs_rerun.py --a <independent run dirs...> --b <out>/agent_<label> \
      --states <out>/states_<label>.jsonl --branches <out>/branch_<label>.jsonl [--problems ids.txt] [--json out.json]
  run dirs: harness outputs with K >= 2 (<dir>/<instance>/rollout_<k>/) or K = 1 (<dir>/<instance>/)
"""
import argparse, glob, json, random, statistics
from collections import defaultdict
from pathlib import Path


def rollouts(dirs, keep=None):
    """{instance: [(dir, reward_extra_info)]} of finished rollouts."""
    out = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*/rollout_*/reward_extra_info.json") or glob.glob(f"{d}/*/reward_extra_info.json")):
            rd = Path(f).parent
            pid = rd.parent.name if rd.name.startswith("rollout_") else rd.name
            if keep is None or pid in keep:
                out[pid].append((str(rd), json.load(open(f))))
    return out


def key(rollout_dir):
    """<instance>/rollout_<k>: matches a state's src to its rollout whatever path the run was read from."""
    return "/".join(Path(rollout_dir).parts[-2:])


def solve_prob(attempts, budget, rng, orders=400):
    """P(a solved attempt completes within `budget` tokens), attempts [(tokens, solved)] in random order."""
    if not attempts:
        return 0.0
    hit = 0
    for _ in range(orders):
        a, spent = attempts[:], 0
        rng.shuffle(a)
        for tok, ok in a:
            spent += tok
            if spent > budget:
                break
            if ok:
                hit += 1
                break
    return hit / orders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--states", required=True); ap.add_argument("--branches", required=True)
    ap.add_argument("--problems"); ap.add_argument("--json")
    ap.add_argument("--budgets", default="65536,131072,196608,262144")
    x = ap.parse_args()
    keep = set(open(x.problems).read().split()) if x.problems else None
    A, B = rollouts(x.a, keep), rollouts([x.b], keep)
    states = {key(json.loads(l)["src"]): json.loads(l) for l in open(x.states)}
    br = defaultdict(list)
    for l in open(x.branches):
        r = json.loads(l)
        if "error" not in r:
            br[r["state_id"]].append(r)
    problems = sorted(set(B) & set(A))

    att = {"A": defaultdict(list), "B": defaultdict(list), "C": defaultdict(list)}
    pairs = []   # per stuck state: the B continuation vs the branches
    for p in problems:
        for _, e in A[p]:
            att["A"][p].append((e.get("agent_output_tokens") or 0, bool(e.get("resolved"))))
        for d, e in B[p]:
            tok, ok = e.get("agent_output_tokens") or 0, bool(e.get("resolved"))
            att["B"][p].append((tok, ok))
            s = states.get(key(d))
            bs = br.get(s["state_id"], []) if s else []
            if not bs:   # no state, or its branches did not run: C runs this rollout as B does
                att["C"][p].append((tok, ok))
                continue
            pre = s["prefix_output_tokens"]
            b_tok, b_ok = sum(r.get("out_tokens") or 0 for r in bs), any(r.get("reward") == 1.0 for r in bs)
            att["C"][p].append((pre + b_tok, b_ok))
            pairs.append({"problem": p, "state": s["state_id"], "prefix": pre, "best_frac": (e.get("agent_stuck") or {}).get("best_frac"),
                          "continue_ok": ok, "continue_tokens": tok - pre, "branches": len(bs),
                          "branch_ok": sum(r.get("reward") == 1.0 for r in bs), "branch_tokens": b_tok})

    rng = random.Random(0)
    budgets = [int(b) for b in x.budgets.split(",")]
    report = {"problems": len(problems), "attempts": {}, "solve_prob": {}, "paired": {}, "states": pairs}
    print(f"{len(problems)} problems (in both A and B)")
    for k in "ABC":
        n = sum(len(v) for v in att[k].values())
        tok = sum(t for v in att[k].values() for t, _ in v)
        ok = sum(o for v in att[k].values() for _, o in v)
        report["attempts"][k] = {"n": n, "solved": ok, "tokens": tok, "solves_per_M": ok / tok * 1e6 if tok else None}
        print(f"  {k}: {n} attempts, {ok} solved, {tok / max(n, 1):,.0f} output tokens/attempt, "
              f"{ok / tok * 1e6 if tok else float('nan'):.2f} solves per M tokens")
    print("P(problem solved) at an equal output-token budget per problem (mean over problems):")
    per = {k: {T: [solve_prob(att[k][p], T, rng) for p in problems] for T in budgets} for k in "ABC"}
    for T in budgets:
        row = {k: statistics.mean(per[k][T]) for k in "ABC"}
        report["solve_prob"][T] = row
        # paired, per problem: C - A and C - B, with a bootstrap 95% interval over problems
        diffs = {}
        for base in "AB":
            d = [c - b for c, b in zip(per["C"][T], per[base][T])]
            boots = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(2000))
            diffs[f"C-{base}"] = (statistics.mean(d), boots[50], boots[1949])
        report["paired"][T] = diffs
        print(f"  T={T // 1024:4d}K  A {row['A']:.3f}  B {row['B']:.3f}  C {row['C']:.3f}   " + "  ".join(
            f"{k} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k, (m, lo, hi) in diffs.items()))
    if pairs:
        c_ok = sum(q["continue_ok"] for q in pairs)
        b_any = sum(q["branch_ok"] > 0 for q in pairs)
        print(f"stuck states {len(pairs)}: the rollout's own continuation solved {c_ok} "
              f"({statistics.mean(q['continue_tokens'] for q in pairs):,.0f} tokens each); "
              f"any of its branches solved {b_any} ({statistics.mean(q['branch_tokens'] for q in pairs):,.0f} tokens per state); "
              f"branch success per branch {sum(q['branch_ok'] for q in pairs) / sum(q['branches'] for q in pairs):.3f}")
    if x.json:
        json.dump(report, open(x.json, "w"), indent=1)


if __name__ == "__main__":
    main()
