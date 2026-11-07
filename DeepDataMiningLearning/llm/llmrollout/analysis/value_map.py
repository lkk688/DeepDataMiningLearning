"""Branch-point value map (configs/flashnext_value_map.yaml): which events of a rollout are worth branching from?

Samples of a state: the source rollout's own continuation (orig_solved) and the new continuations of `branch.py run`;
a sample solves when it passes every hidden test within the state's budget_new new output tokens. Per event kind (a
state with several kinds counts for each):

  p          solve rate from the state, mean over states
  gain       p minus the solve rate of a fresh rollout of the same problem (all its start samples), within the same
             new tokens: what the shared prefix is worth; 95% bootstrap interval over problems
  disagree   chance that two continuations of the state differ (one passes, one fails), unbiased from its k samples:
             2 s (k - s) / (k (k - 1)); a tree rollout's siblings have a nonzero advantage only when they differ
  tok/solve  new output tokens of all samples per solve (failures count their tokens, up to budget_new)

    python analysis/value_map.py states.jsonl branch_valuemap.jsonl [--md value_map.md]
"""
import argparse, json, random, statistics
from collections import defaultdict

KINDS = ("start", "t16k", "commit", "first_test", "first_error", "rewrite", "peak", "stuck")


def boot(rows, stat, n=2000, seed=0):
    """95% interval of stat(rows) resampling problems (rows: {problem: [values]})."""
    rng, keys, m = random.Random(seed), list(rows), []
    for _ in range(n):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        m.append(stat([v for p in pick for v in rows[p]]))
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("states"); ap.add_argument("results"); ap.add_argument("--md")
    a = ap.parse_args()
    states = {s["state_id"]: s for s in map(json.loads, open(a.states))}
    samples = {sid: [(bool(s["orig_solved"]), s["orig_new_tokens"])] for sid, s in states.items()}
    errors = 0
    for r in map(json.loads, open(a.results)):
        s = states.get(r["state_id"])
        if s is None:
            continue
        if "error" in r or r.get("infra"):
            errors += 1
            continue
        tok = r.get("out_tokens") or 0
        solved = r.get("reward") == 1.0 and tok <= s["budget_new"]
        samples[r["state_id"]].append((solved, tok if solved else min(tok, s["budget_new"])))
    prob = lambda s: s["instance"]["instance_id"]  # noqa: E731
    fresh = defaultdict(list)                       # problem -> start samples
    for sid, s in states.items():
        if s["kinds"] == ["start"]:
            fresh[prob(s)] += [x for x, _ in samples[sid]]
    p_fresh = {p: sum(v) / len(v) for p, v in fresh.items()}
    tok_fresh = defaultdict(list)
    for sid, s in states.items():
        if s["kinds"] == ["start"]:
            tok_fresh[prob(s)] += [t for _, t in samples[sid]]
    head = ["kind", "states", "problems", "samples", "prefix tok (median)", "p", "gain vs fresh [95%]", "disagree",
            "tok/solve"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for kind in KINDS:
        sids = [sid for sid, s in states.items() if kind in s["kinds"]]
        if kind == "start":                         # one group per problem: all its fresh samples
            groups = {p: [(x, t) for x, t in zip(fresh[p], tok_fresh[p])] for p in fresh}
            per = {p: [g] for p, g in groups.items()}
            prefix = [0]
        else:
            per = defaultdict(list)
            for sid in sids:
                per[prob(states[sid])].append(samples[sid])
            prefix = [states[sid]["prefix_output_tokens"] for sid in sids]
        groups = [g for v in per.values() for g in v]
        if not groups:
            continue
        ps = [sum(x for x, _ in g) / len(g) for g in groups]
        dis = [2 * sum(x for x, _ in g) * (len(g) - sum(x for x, _ in g)) / (len(g) * (len(g) - 1))
               for g in groups if len(g) > 1]
        gains = {p: [sum(x for x, _ in g) / len(g) - p_fresh[p] for g in v] for p, v in per.items() if p in p_fresh}
        flat = [d for v in gains.values() for d in v] or [float("nan")]   # nan: no fresh samples of these problems
        lo, hi = boot(gains, statistics.mean) if kind != "start" and gains else (0.0, 0.0)
        solves = sum(x for g in groups for x, _ in g)
        toks = sum(t for g in groups for _, t in g)
        lines.append(f"| {kind} | {len(groups)} | {len(per)} | {sum(len(g) for g in groups)} | "
                     f"{statistics.median(prefix):,.0f} | {statistics.mean(ps):.3f} | "
                     f"{statistics.mean(flat):+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                     f"{statistics.mean(dis) if dis else float('nan'):.3f} | "
                     f"{toks / solves if solves else float('inf'):,.0f} |")
    budget = next(iter(states.values()))["budget_new"]
    text = (f"Branch-point value map: {len(states)} states, {sum(len(v) for v in samples.values())} samples "
            f"({errors} continuations left out on errors), {budget:,} new output tokens per sample.\n\n" + "\n".join(lines))
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
