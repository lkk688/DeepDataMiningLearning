"""Will continuing this trajectory still reach a full pass? Per-turn estimator + prune/restart policy simulation.

  python analysis/value_model.py turns.jsonl          (numpy, scikit-learn; turns.jsonl from turn_features.py)
Rows already at a full pass are dropped (nothing to decide). Leave-problem-out (GroupKFold by problem) out-of-fold
predictions; AUC overall and by output tokens so far; permutation importance. Then: on the online rollouts, prune a
rollout at the first turn whose predicted value is below a threshold and spend the tokens on fresh rollouts of the
same problem; P(problem solved) at an equal token budget, attempts drawn with replacement from the problem's pool.
"""
import json, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if not r["solved_now"]]
F = ["tok", "ctx", "frac", "best", "since_best", "versions", "has_file", "ex_frac", "ex_ran", "err3", "err", "trunc", "turn"]
for r in rows:
    r["ex_ran"] = int(r["ex_frac"] >= 0)
    r["has_file"] = int(r["has_file"])
X = np.array([[r[f] for f in F] for r in rows], float)
y = np.array([r["y"] for r in rows])
g = np.array([r["pid"] for r in rows])
kind = np.array([r["kind"] for r in rows])
tok = X[:, 0]
print(f"{len(rows)} decision rows ({(kind == 'online').sum()} online, {(kind == 'teacher').sum()} teacher), "
      f"{len(set(g))} problems, positive rate {y.mean():.3f}")

models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
          "gbdt": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                         min_samples_leaf=40, l2_regularization=1.0)}
oof = {k: np.zeros(len(y)) for k in models}
for tr, te in GroupKFold(n_splits=5).split(X, y, g):
    for k, mk in models.items():
        m = mk().fit(X[tr], y[tr])
        oof[k][te] = m.predict_proba(X[te])[:, 1]

bins = [(0, 16384), (16384, 32768), (32768, 49152), (49152, 1e9)]
print("\nAUC (out of fold, leave problems out)   all   " + "  ".join(f"{a // 1024:.0f}-{b // 1024:.0f}K" if b < 1e9 else f">{a // 1024:.0f}K" for a, b in bins))
base = {"frac now": X[:, F.index("frac")], "best frac": X[:, F.index("best")],
        "public examples": X[:, F.index("ex_frac")]}
for name, p in {**base, **oof}.items():
    cells = []
    for a, b in bins:
        m = (tok >= a) & (tok < b)
        cells.append(f"{roc_auc_score(y[m], p[m]):.3f}" if len(set(y[m])) == 2 else "  -  ")
    print(f"  {name:16s} {roc_auc_score(y, p):.3f}  " + "  ".join(f"{c:>7s}" for c in cells))

# calibration of the gbdt by predicted-value decile
p = oof["gbdt"]
print("\ncalibration (gbdt): predicted -> observed")
qs = np.quantile(p, np.linspace(0, 1, 6))
for a, b in zip(qs[:-1], qs[1:]):
    m = (p >= a) & (p <= b)
    print(f"  [{a:.2f}, {b:.2f}]  n={m.sum():5d}  observed {y[m].mean():.3f}")

full = models["gbdt"]().fit(X, y)
imp = permutation_importance(full, X, y, scoring="roc_auc", n_repeats=5, random_state=0)
print("\npermutation importance (AUC drop):", ", ".join(f"{F[i]} {imp.importances_mean[i]:.3f}"
                                                     for i in np.argsort(-imp.importances_mean)))

# ---- policy simulation on the online rollouts: prune below a threshold, restart with a fresh rollout ----
on = [i for i in range(len(rows)) if kind[i] == "online"]
by_roll = {}
for i in on:
    by_roll.setdefault(rows[i]["src"], []).append(i)
all_on = [json.loads(l) for l in open(sys.argv[1])]
final = {}
for r in all_on:
    if r["kind"] == "online":
        final[r["src"]] = (r["pid"], r["final"], max(final.get(r["src"], (0, 0, 0))[2], r["tok"]))
# total tokens of a rollout: its last row's tokens (solved rollouts stop at the pass)
rng = np.random.default_rng(0)


def attempts(th, min_tok=0):
    """per problem [(cost, solved)] under: prune at the first turn past min_tok with value < th."""
    out = {}
    for src, (pid, ok, tot) in final.items():
        cost, succ = tot, ok
        for i in sorted(by_roll.get(src, []), key=lambda i: rows[i]["turn"]):
            if rows[i]["tok"] >= min_tok and p[i] < th:
                cost, succ = rows[i]["tok"], 0
                break
        out.setdefault(pid, []).append((cost, succ))
    return out


def p_solved(att, budget, draws=300):
    res = []
    for pid, a in att.items():
        hit = 0
        for _ in range(draws):
            spent = 0
            while True:
                c, s = a[rng.integers(len(a))]
                spent += c
                if spent > budget:
                    break
                if s:
                    hit += 1
                    break
        res.append(hit / draws)
    return np.array(res)


print("\nprune-and-restart (online rollouts; value from the out-of-fold gbdt; attempts drawn with replacement)")
budgets = [65536, 131072, 196608]
ref = {B: p_solved(attempts(-1), B) for B in budgets}
print("  policy                     tokens/attempt  solves/M   " + "  ".join(f"P@{B // 1024}K" for B in budgets))
for th, mt in [(-1, 0), (0.05, 16384), (0.1, 16384), (0.15, 16384), (0.1, 24576), (0.2, 24576), (0.3, 24576)]:
    att = attempts(th, mt)
    a = [x for v in att.values() for x in v]
    tk, ok = sum(c for c, _ in a), sum(s for _, s in a)
    cells = []
    for B in budgets:
        ps = p_solved(att, B)
        cells.append(f"{ps.mean():.3f} ({ps.mean() - ref[B].mean():+.3f})")
    name = "no pruning" if th < 0 else f"value<{th:.2f} after {mt // 1024}K"
    print(f"  {name:26s} {tk / len(a):12,.0f}  {ok / tk * 1e6:8.2f}   " + "  ".join(cells))
