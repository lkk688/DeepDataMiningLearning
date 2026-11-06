"""Checkpoint evaluation: one row per rollout at each checkpoint T (its last state with tokens <= T, among rollouts
still running and unsolved at T); training weights each rollout equally. Leave-problem-out out-of-fold AUC per T.
  python analysis/value_ckpt.py turns.jsonl ckpt_oof.json          (numpy, scikit-learn)
"""
import json, sys, warnings
import numpy as np
from collections import defaultdict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[r["src"]].append(r)
F = ["tok", "ctx", "frac", "best", "since_best", "versions", "has_file", "err3", "err", "trunc", "turn"]
CK = [8192, 16384, 24576, 32768, 40960, 49152]
pts = []   # (checkpoint, row)
for src, rs in by.items():
    rs.sort(key=lambda r: r["turn"])
    total = rs[-1]["tok"]
    for T in CK:
        if total <= T:
            break
        prev = [r for r in rs if r["tok"] <= T]
        if not prev or prev[-1]["solved_now"]:
            continue
        pts.append((T, prev[-1]))
X = np.array([[float(r[f]) for f in F] for _, r in pts]); y = np.array([r["y"] for _, r in pts])
g = np.array([r["pid"] for _, r in pts]); T = np.array([t for t, _ in pts])
n_per = defaultdict(int)
for _, r in pts: n_per[r["src"]] += 1
w = np.array([1.0 / n_per[r["src"]] for _, r in pts])
print(f"{len(pts)} checkpoint rows from {len(n_per)} rollouts; positive {y.mean():.3f}")
mk = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
      "gbdt": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=30)}
oof = {k: np.zeros(len(y)) for k in mk}
for tr, te in GroupKFold(5).split(X, y, g):
    for k, f in mk.items():
        m = f()
        if k == "logreg":
            m.fit(X[tr], y[tr], logisticregression__sample_weight=w[tr])
        else:
            m.fit(X[tr], y[tr], sample_weight=w[tr])
        oof[k][te] = m.predict_proba(X[te])[:, 1]
print("checkpoint   n   pos    AUC: frac  best  tok   logreg  gbdt   | P(y) by best frac: 0 / (0,.5) / [.5,1)")
for t in CK:
    m = T == t
    if len(set(y[m])) < 2:
        continue
    a = lambda p: roc_auc_score(y[m], p[m])
    b = X[:, F.index("best")]
    grp = [(b[m] == 0), (b[m] > 0) & (b[m] < .5), (b[m] >= .5)]
    cells = " / ".join(f"{y[m][q].mean():.2f}({q.sum()})" if q.sum() else "-" for q in grp)
    print(f"  {t // 1024:3d}K  {m.sum():4d}  {y[m].mean():.2f}       {a(X[:, F.index('frac')]):.2f}  {a(b):.2f}  {a(-X[:, 0]):.2f}   {a(oof['logreg']):.2f}   {a(oof['gbdt']):.2f}   | {cells}")
lr = mk["logreg"]().fit(X, y, logisticregression__sample_weight=w)
coef = lr.named_steps["logisticregression"].coef_[0]
print("logreg standardized coefficients:", ", ".join(f"{F[i]} {coef[i]:+.2f}" for i in np.argsort(-np.abs(coef))))
# by source
for kd in ("online", "teacher"):
    m = np.array([r["kind"] == kd for _, r in pts])
    print(kd, "AUC logreg %.3f gbdt %.3f n=%d" % (roc_auc_score(y[m], oof["logreg"][m]), roc_auc_score(y[m], oof["gbdt"][m]), m.sum()))
json.dump([{**r, "T": int(t), "p_lr": float(oof["logreg"][i]), "p_gb": float(oof["gbdt"][i])} for i, (t, r) in enumerate(pts)],
          open(sys.argv[2], "w"))
