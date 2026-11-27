"""One metric for every two-agent condition: solved per GPU-hour (passes / wall hours, 8 tasks at a time on one H200),
pass rate pooled over the runs of a condition, paired differences per task with 95% intervals from a bootstrap over
capsules (questions of one capsule share data, so they are not independent)."""
import json, random, statistics as st, collections as C

R = "/data0/Developer/agentrl/runs/perf"
COND = {
    "BatchAgent": {
        "B0 original": ["flashnext_two_agents/batchagent"],
        "B1 + history fix": ["flashnext_two_agents_history/ba_history"],
        "B2 + memory (original harness)": ["flashnext_two_agents_memory_v2/batchagent_mem", "flashnext_two_agents_fast/batchagent_mem"],
        "B3 + history fix + memory": ["flashnext_two_agents_stack/ba_hist_mem", "flashnext_two_agents_stack_v2/ba_hist_mem"],
        "B3' leak-free only": ["flashnext_two_agents_stack_v2/ba_hist_mem"],
    },
    "mimoagent": {
        "M0 original": ["flashnext_two_agents/mimoagent"],
        "M1 + turn budget": ["flashnext_two_agents_turns/mimo_budget"],
        "M2 + memory (original harness)": ["flashnext_two_agents_memory_v2/mimoagent_mem"],
        "M3 + turn budget + memory": ["flashnext_two_agents_stack/mimo_budget_mem", "flashnext_two_agents_stack_v2/mimo_budget_mem"],
        "M3' leak-free only": ["flashnext_two_agents_stack_v2/mimo_budget_mem"],
    },
}


def load(run):
    exp, label = run.split("/")
    rows = [json.loads(l) for l in open(f"{R}/{exp}/tbagent.jsonl")]
    meta = next(r for r in rows if r["label"] == label)
    per = json.load(open(f"{R}/{exp}/tbagent_{label}/nonv50/merged.json"))["per_rollout"]
    return meta, per


def cond_data(runs):
    passes, secs, wall, n = C.defaultdict(list), C.defaultdict(list), 0.0, 0
    for run in runs:
        meta, per = load(run)
        wall += meta["wall_s"] / 3600
        for r in per:
            passes[r["task"]].append(1.0 if r.get("passed") else 0.0)
            secs[r["task"]].append(r.get("seconds") or 0.0)
            n += 1
    return dict(p={t: st.mean(v) for t, v in passes.items()}, s={t: st.mean(v) for t, v in secs.items()},
                solved=sum(sum(v) for v in passes.values()), n=n, wall=wall, runs=len(runs))


def capsule(task):
    return task.rsplit("-q", 1)[0]


def boot(diff_by_task, reps=4000, seed=0):
    caps = C.defaultdict(list)
    for t, d in diff_by_task.items():
        caps[capsule(t)].append(d)
    keys = sorted(caps)
    rnd = random.Random(seed)
    est = st.mean(diff_by_task.values())
    bs = []
    for _ in range(reps):
        pick = [rnd.choice(keys) for _ in keys]
        vals = [d for k in pick for d in caps[k]]
        bs.append(st.mean(vals))
    bs.sort()
    return est, bs[int(0.025 * reps)], bs[int(0.975 * reps)]


if __name__ == "__main__":
    for h, conds in COND.items():
        D = {k: cond_data(v) for k, v in conds.items()}
        tasks = sorted(set.intersection(*(set(d["p"]) for d in D.values())))
        print(f"== {h}: {len(tasks)} tasks in every condition, {len({capsule(t) for t in tasks})} capsules")
        for k, d in D.items():
            print(f"  {k:34s} runs {d['runs']} rollouts {d['n']:3d}  pass {d['solved']/d['n']:.1%}  wall {d['wall']:.2f} h  "
                  f"solved per GPU-hour {d['solved']/d['wall']:5.1f}  rollout seconds median {st.median(d['s'].values()):.0f}")
        base = list(D)[0]
        for k in list(D)[1:]:
            dp = {t: D[k]["p"][t] - D[base]["p"][t] for t in tasks}
            e, lo, hi = boot(dp)
            ds = {t: D[k]["s"][t] - D[base]["s"][t] for t in tasks}
            es, los, his = boot(ds)
            print(f"  {k:34s} vs {base}: pass {100*e:+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}]   "
                  f"rollout time {es:+.0f} s [{los:+.0f}, {his:+.0f}]")
