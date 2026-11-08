"""Does a one-token self-assessment (harness/classify_states.py) tell where a branch pays off?

Ground truth per state comes from the branch-point value map (analysis/value_map.py): p = solve rate of its samples,
gain = p minus the fresh solve rate of the same problem, mixed = its samples disagree (some pass, some fail). Scores
are compared with baselines the harness also has (prefix tokens, turn) and with the online-grading oracle at the state
(best and current hidden-test fraction), which a deployed harness without hidden tests would not have.

  AUC         P(score of a positive state > score of a negative one); 0.5 = no signal. Positives: p >= 0.5 (solvable),
              gain > 0 (branching here beats a fresh start), mixed (a tree rollout's siblings get a nonzero advantage)
  within      the same AUC over pairs of states of the same problem only, so problem difficulty cannot carry it
  Spearman    rank correlation with p over all non-start states

    python analysis/classifier_eval.py states.jsonl branch_valuemap.jsonl classify.jsonl
"""
import argparse, json, statistics
from collections import defaultdict


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def within_auc(rows, score, label):
    """AUC over (positive, negative) pairs from the same problem."""
    by = defaultdict(list)
    for r in rows:
        by[r["problem"]].append(r)
    wins = n = 0
    for g in by.values():
        pos = [score(r) for r in g if label(r)]
        neg = [score(r) for r in g if not label(r)]
        for p in pos:
            for q in neg:
                wins += (p > q) + 0.5 * (p == q); n += 1
    return (wins / n if n else float("nan")), n


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("states"); ap.add_argument("results"); ap.add_argument("classify")
    a = ap.parse_args()
    states = {s["state_id"]: s for s in map(json.loads, open(a.states))}
    samples = {sid: [bool(s["orig_solved"])] for sid, s in states.items()}
    for r in map(json.loads, open(a.results)):
        s = states.get(r["state_id"])
        if s is None or "error" in r or r.get("infra"):
            continue
        samples[r["state_id"]].append(r.get("reward") == 1.0 and (r.get("out_tokens") or 0) <= s["budget_new"])
    fresh = defaultdict(list)
    for sid, s in states.items():
        if s["kinds"] == ["start"]:
            fresh[s["instance"]["instance_id"]] += samples[sid]
    p_fresh = {k: sum(v) / len(v) for k, v in fresh.items()}
    rows = []
    for c in map(json.loads, open(a.classify)):
        if "error" in c or c.get("chance") is None or c["state_id"] not in states:
            continue
        smp = samples[c["state_id"]]
        p = sum(smp) / len(smp)
        rows.append({**c, "p": p, "gain": p - p_fresh.get(c["problem"], p), "mixed": 0 < sum(smp) < len(smp),
                     "pC": c["state_probs"].get("C", 0.0), "pD": c["state_probs"].get("D", 0.0)})
    mid = [r for r in rows if r["kinds"] != ["start"]]
    start = [r for r in rows if r["kinds"] == ["start"]]
    print(f"{len(rows)} states classified ({len(mid)} mid-rollout, {len(start)} start); "
          f"mean digit mass {statistics.mean(r['chance_mass'] for r in rows):.2f}")
    us = [u for r in rows for u in r.get("usage") or [] if u.get("cached_tokens") is not None]
    if us:
        print(f"requests: {len(us)}, prompt {sum(u['prompt_tokens'] for u in us):,}, cached "
              f"{sum(u['cached_tokens'] for u in us) / max(1, sum(u['prompt_tokens'] for u in us)):.1%} (offline: cold cache)")
    scores = {"self chance": lambda r: r["chance"], "self not-stuck (1 - P(C))": lambda r: 1 - r["pC"],
              "oracle best frac": lambda r: r["oracle_best"] or 0.0, "oracle current frac": lambda r: r["oracle_cur"] or 0.0,
              "fewer prefix tokens": lambda r: -r["prefix_output_tokens"], "earlier turn": lambda r: -r["turn"]}
    targets = {"solvable (p>=0.5)": lambda r: r["p"] >= 0.5, "branch beats fresh (gain>0)": lambda r: r["gain"] > 0,
               "siblings disagree (mixed)": lambda r: r["mixed"]}
    print("\nmid-rollout states: AUC all pairs / within problem (pairs)")
    print("| score | " + " | ".join(targets) + " | Spearman with p |")
    print("|---|" + "---|" * (len(targets) + 1))
    for name, f in scores.items():
        cells = []
        for t in targets.values():
            al = auc([f(r) for r in mid if t(r)], [f(r) for r in mid if not t(r)])
            wi, n = within_auc(mid, f, t)
            cells.append(f"{al:.2f} / {wi:.2f} ({n})")
        print(f"| {name} | " + " | ".join(cells) + f" | {spearman([f(r) for r in mid], [r['p'] for r in mid]):+.2f} |")
    unc = lambda r: -abs(r["chance"] - 0.5)  # noqa: E731 - closest to even odds = most uncertain
    wi, n = within_auc(mid, unc, targets["siblings disagree (mixed)"])
    print(f"\nself uncertainty (chance near 0.5) for mixed: AUC {auc([unc(r) for r in mid if r['mixed']], [unc(r) for r in mid if not r['mixed']]):.2f}, within {wi:.2f} ({n})")
    if start:
        print(f"start states (problem difficulty): AUC chance for p>=0.5 {auc([r['chance'] for r in start if r['p'] >= 0.5], [r['chance'] for r in start if r['p'] < 0.5]):.2f}, "
              f"Spearman {spearman([r['chance'] for r in start], [r['p'] for r in start]):+.2f}")
    print("\nby event: states, mean p, mean self chance, label shares A/B/C/D")
    kinds = ["start", "t16k", "commit", "first_test", "first_error", "rewrite", "peak", "stuck"]
    for k in kinds:
        g = [r for r in rows if k in r["kinds"]]
        if not g:
            continue
        share = {lab: sum(r["state"] == lab for r in g) / len(g) for lab in "ABCD"}
        print(f"  {k:12s} {len(g):4d}  p {statistics.mean(r['p'] for r in g):.2f}  chance {statistics.mean(r['chance'] for r in g):.2f}  "
              + " ".join(f"{lab} {v:.2f}" for lab, v in share.items()))


if __name__ == "__main__":
    main()
