"""REPORT.md of an llmrollout output folder, written by the run itself (run.py, after every variant and at the end) or
by hand. Everything in it is read from the folder, so nothing is copied by hand:

  header      experiment, when the report was made, git commit, host and command of each variant (meta.<label>.json)
  variants    status, start, end, wall time, and the config keys in which the variants differ
  config      the settings every variant shares (model, server, patch, grader, policy, workloads), and where the
              resolved config of each variant is
  solve       per variant (problems_<label>.jsonl, attempts_<label>.jsonl): P(problem solved within T output tokens) for
              each T of solve.report_budgets, tokens spent, attempts, solves per million output tokens, how attempts
              ended; each variant minus the first, paired by problem, with a 95% bootstrap interval over problems
  other       summarize.py's table (server capacity, sweep, pass@k, agent and branch runs)

    python -m llmrollout.report <out_dir>          # writes <out_dir>/REPORT.md and prints its path
"""
from __future__ import annotations

import contextlib
import io
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from . import summarize

SHARED = ("name", "workloads", "model", "server", "patch", "grader", "policy", "solve", "agent", "branch", "gate")


def jsonl(path: Path) -> list:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def fmt_k(t: int) -> str:
    return f"{t // 1024}K" if t % 1024 == 0 else str(t)


def boot_ci(diffs: list, n=2000, seed=0):
    rng, m = random.Random(seed), []
    for _ in range(n):
        xs = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        m.append(sum(xs) / len(xs))
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n)]


def solve_section(out: Path, labels: list, cfgs: dict) -> list:
    probs = {l: {r["problem"]: r for r in jsonl(out / f"problems_{l}.jsonl")} for l in labels}
    labels = [l for l in labels if probs[l]]
    if not labels:
        return []
    budgets = (cfgs[labels[0]].get("solve") or {}).get("report_budgets") or [65536, 131072]
    walls = {r["label"]: r for r in jsonl(out / "solve.jsonl")}
    L = ["## Results: solve", "",
         "Each problem gets `policy.problem_budget` output tokens; its attempts run one after another until one passes "
         "every hidden test (online grading, stop on pass). P@T = share of problems solved within T output tokens "
         "(new tokens of all its attempts up to the passing version). Solves/M = solved problems per million output "
         "tokens spent.", ""]
    head = ["variant", "policy", "problems", "solved"] + [f"P@{fmt_k(t)}" for t in budgets] + \
           ["tokens/problem", "attempts/problem", "solves/M", "wall h"]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for l in labels:
        rows = list(probs[l].values())
        n, solved = len(rows), sum(r["solved"] for r in rows)
        spent = sum(r["spent"] for r in rows)
        pol = (cfgs[l].get("policy") or {})
        name = pol.get("name", "?") + (f" (branches {pol.get('branches')})" if pol.get("name") == "branch_at_stuck" else "")
        cells = [l, name, str(n), str(solved)]
        cells += [f"{sum(1 for r in rows if r['solved'] and r['tokens_to_solve'] <= t) / n:.3f}" for t in budgets]
        cells += [f"{spent / n:,.0f}", f"{sum(r['attempts'] for r in rows) / n:.2f}",
                  f"{solved / spent * 1e6:.1f}" if spent else "-",
                  f"{walls[l]['wall_s'] / 3600:.2f}" if l in walls else "-"]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    if len(labels) > 1:
        ref = labels[0]
        L += [f"Difference to `{ref}`, paired by problem (problems both variants finished), mean and 95% bootstrap "
              "interval over problems:", ""]
        head = ["variant", "problems"] + [f"ΔP@{fmt_k(t)}" for t in budgets]
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for l in labels[1:]:
            common = sorted(set(probs[l]) & set(probs[ref]))
            cells = [l, str(len(common))]
            for t in budgets:
                hit = lambda r: float(r["solved"] and r["tokens_to_solve"] <= t)  # noqa: E731
                d = [hit(probs[l][p]) - hit(probs[ref][p]) for p in common]
                if d:
                    lo, hi = boot_ci(d)
                    cells.append(f"{statistics.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
                else:
                    cells.append("-")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    L += ["Attempts by kind: how many, share that solved, mean new output tokens; how attempts ended (exit status).", ""]
    L += ["| variant | kind | attempts | solved | mean tokens | errors | exits |", "|---|---|---|---|---|---|---|"]
    for l in labels:
        by = defaultdict(list)
        for a in jsonl(out / f"attempts_{l}.jsonl"):
            by[a["kind"]].append(a)
        for kind, v in sorted(by.items()):
            ex = Counter(str(a.get("exit") or a.get("error", "error"))[:40] for a in v)
            L.append(f"| {l} | {kind} | {len(v)} | {sum(bool(a.get('solved')) for a in v) / len(v):.2f} | "
                     f"{statistics.mean(a.get('out_tokens') or 0 for a in v):,.0f} | {sum(bool(a.get('error')) for a in v)} | "
                     + ", ".join(f"{k} {c}" for k, c in ex.most_common()) + " |")
    L.append("")
    forks = {l: [a for a in jsonl(out / f"attempts_{l}.jsonl") if a.get("fork")] for l in labels}
    if any(forks.values()):
        L += ["Fork calls (policy fork): attempts in which the model forked, when (turn, output tokens), into how many "
              "branches, and how the branches did.", "",
              "| variant | forks / attempts | turn (median) | tokens at fork (median) | branches | branches solved | "
              "forks solved |", "|---|---|---|---|---|---|---|"]
        for l, fs in forks.items():
            if not fs:
                continue
            n_att = len(jsonl(out / f"attempts_{l}.jsonl"))
            br = [b for a in fs for b in a.get("branches") or []]
            L.append(f"| {l} | {len(fs)} / {n_att} | {statistics.median(a['fork']['turn'] for a in fs):.0f} | "
                     f"{statistics.median(a['fork']['tokens'] for a in fs):,.0f} | {len(br)} | "
                     f"{sum(bool(b.get('solved')) for b in br)} | {sum(bool(a.get('solved')) for a in fs)} |")
        L.append("")
    tr = [f"`{walls[l]['traj_dir']}`" for l in labels if l in walls]
    if tr:
        L += ["Trajectories (every attempt, every message): " + ", ".join(tr), ""]
    return L


def build(out: Path) -> str:
    labels = [p.name[: -len(".done")] for p in sorted(out.glob("*.done"), key=lambda p: p.stat().st_mtime)]
    running = sorted({p.name[len("config."):-len(".yaml")] for p in out.glob("config.*.yaml")} - set(labels))
    labels += running
    cfgs = {l: yaml.safe_load(open(out / f"config.{l}.yaml")) or {} for l in labels if (out / f"config.{l}.yaml").exists()}
    metas = {l: json.loads((out / f"meta.{l}.json").read_text()) for l in labels if (out / f"meta.{l}.json").exists()}
    name = next((c.get("name") for c in cfgs.values() if c.get("name")), out.name)
    L = [f"# {name}: experiment report", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M:%S} by `python -m llmrollout.report` from `{out}`. "
         f"Variants: {len(labels)} ({len(running)} not finished).", ""]
    gits = sorted({m.get("git") or "?" for m in metas.values()})
    hosts = sorted({m.get("host") or "?" for m in metas.values()})
    L += [f"- git commit: {', '.join(gits)}", f"- host: {', '.join(hosts)}"]
    if metas:
        L.append(f"- command: `{' '.join(next(iter(metas.values())).get('argv') or [])}`")
    L.append("")
    # variants and what differs between them
    flats = {l: flat({k: v for k, v in c.items() if k not in ("label", "variants")}) for l, c in cfgs.items()}
    keys = sorted({k for f in flats.values() for k in f})
    differ = [k for k in keys if len({json.dumps(f.get(k), sort_keys=True) for f in flats.values()}) > 1]
    L += ["## Variants", "", "| variant | status | started | finished | differs in |", "|---|---|---|---|---|"]
    for l in labels:
        done = out / f"{l}.done"
        status = done.read_text().strip() if done.exists() else "running"
        end = datetime.fromtimestamp(done.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if done.exists() else "-"
        start = (metas.get(l, {}).get("started") or "-").replace("T", " ")[:16]
        d = ", ".join(f"`{k}={json.dumps(flats.get(l, {}).get(k))}`" for k in differ) or "-"
        L.append(f"| {l} | {status} | {start} | {end} | {d} |")
    L.append("")
    # shared configuration
    if cfgs:
        first = cfgs[labels[0]] if labels[0] in cfgs else next(iter(cfgs.values()))
        shared = json.loads(json.dumps({k: first[k] for k in SHARED if k in first}))
        for k in differ:                       # drop the keys that differ (listed per variant above)
            *path, leaf = k.split(".")
            d = shared
            for part in path:
                d = d.get(part) if isinstance(d, dict) else None
            if isinstance(d, dict):
                d.pop(leaf, None)
        L += ["## Configuration", "",
              "Shared by every variant (the keys above differ). Resolved configs: "
              + ", ".join(f"`config.{l}.yaml`" for l in cfgs) + ".", "", "```yaml",
              yaml.safe_dump(shared, sort_keys=False, width=110).rstrip(), "```", ""]
    L += solve_section(out, labels, cfgs)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            summarize.main(out)
        except Exception as e:  # noqa: BLE001 - the report never fails the run
            print(f"(summarize failed: {e!r})")
    if buf.getvalue().strip():
        L += ["## Server and workloads (summarize.py)", "", "```", buf.getvalue().rstrip(), "```", ""]
    files = sorted(p.name + ("/" if p.is_dir() else "") for p in out.iterdir() if p.name != "REPORT.md")
    L += ["## Files", "", ", ".join(f"`{f}`" for f in files), ""]
    return "\n".join(L)


def write(out: Path) -> Path:
    path = Path(out) / "REPORT.md"
    path.write_text(build(Path(out)))
    return path


if __name__ == "__main__":
    print(write(Path(sys.argv[1] if len(sys.argv) > 1 else ".")))
