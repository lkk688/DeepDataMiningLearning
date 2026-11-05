"""Pick problems for an agent run from a harness dataset and an earlier run of it (results.jsonl: instance_id,
exit_status). Problems the earlier run passed in --first pass counts are taken first (file order), then those in
--then counts, up to N. The default (1-3 passes of 4, then 4 of 4) skips problems never passed, which keeps the
yield of passing trajectories useful for teacher data.

python pick_rows.py --rows dataset.jsonl --results earlier/results.jsonl --n 96 [--first 1 2 3] [--then 4] > rows.jsonl
"""
import argparse, json, sys
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True); ap.add_argument("--results", required=True); ap.add_argument("--n", type=int, required=True)
ap.add_argument("--first", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--then", type=int, nargs="*", default=[4])
a = ap.parse_args()

passes = Counter()
for line in open(a.results):
    r = json.loads(line)
    passes[r["instance_id"]] += r["exit_status"].endswith("Pass")
rows = [json.loads(line) for line in open(a.rows)]
pick = ([r for r in rows if passes[r["instance_id"]] in a.first] + [r for r in rows if passes[r["instance_id"]] in a.then])[:a.n]
for r in pick:
    print(json.dumps(r))
print(f"picked {len(pick)} of {len(rows)}; earlier passes of the picked: "
      f"{sorted(Counter(passes[r['instance_id']] for r in pick).items())}", file=sys.stderr)
