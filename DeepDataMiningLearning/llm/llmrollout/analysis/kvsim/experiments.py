"""Policy comparison on the calibrated simulator. Workload: the history-fix BatchAgent traces (nonv50, current harness),
repeated 3x so the tail of the run matters less; throughput is rollouts per hour on one server."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvsim import Params, simulate, load_groups

CAL = dict(prefill_rate=18000, client_overhead=0.8, q_prev=0.5, reserve=8192)
SERVERS = {
    "stock: LRU, FCFS": dict(policy="fcfs", ttl=0),
    "LRU, LPM": dict(policy="lpm", ttl=0),
    "ours: LPM + retention 30 s (gives way below 8 running)": dict(policy="lpm", ttl=30, ttl_min_running=8),
    "strict pinning 30 s (Continuum-like)": dict(policy="lpm", ttl=30, ttl_min_running=0, ttl_cap=1.0),
}
CAPS = (4, 6, 8, 10, 12, 16, 24)


def workload(trace, reps=3):
    g = load_groups(trace)
    out = []
    for r in range(reps):
        for task in g:
            out.append([dict(eid=f"{r}:{e['eid']}", turns=e["turns"]) for e in task])
    return out


def row(name, res):
    return (f"{name:58s} " + " ".join(f"{x['eps_h']:5.1f}" for x in res) + " | hit " + " ".join(f"{x['hit']:4.0%}" for x in res)
            + " | turn latency s " + " ".join(f"{x['lat_mean']:4.0f}" for x in res) + " | GPU busy " + " ".join(f"{x['busy']:4.0%}" for x in res))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    trace = "flashnext_two_agents_history_tbagent_ba_history.jsonl"
    W = workload(trace)
    print(f"workload: {sum(len(g) for g in W)} rollouts; columns: episodes per server {CAPS}; rollouts per hour, then hit rate")
    if which in ("all", "servers"):
        for name, kw in SERVERS.items():
            print(row(name, [simulate(W, Params(reuse="replay", **CAL, **kw), c) for c in CAPS]), flush=True)
    if which in ("all", "admit"):
        ours = SERVERS["ours: LPM + retention 30 s (gives way below 8 running)"]
        for a in (0.8, 1.0, 1.2, 1.5):
            for est in ("mean", "oracle"):
                r = simulate(W, Params(reuse="replay", **CAL, **ours), 64, admit="kv", alpha=a, est=est)
                print(f"KV-budget admission alpha {a} est {est:6s}: {r['eps_h']:5.1f} rollouts/h, hit {r['hit']:.0%}, "
                      f"running {r['running']:.2f}, queue {r['queue']:.2f}, turn latency {r['lat_mean']:.0f} s, GPU busy {r['busy']:.0%}", flush=True)
    if which in ("all", "hybrid"):
        ours = SERVERS["ours: LPM + retention 30 s (gives way below 8 running)"]
        for name, kw in (("checkpoint at the exact reuse point", dict(reuse="exact")),
                         ("history without replay (old BatchAgent prompt shape)", dict(reuse="noreplay")),
                         ("smaller state (SEED-like, peak 2x): +88K KV tokens", dict(reuse="replay", kv_pool=207_872 + 88_000)),
                         ("smaller state: 2x state slots, same KV", dict(reuse="replay", state_slots=80, max_running=40))):
            print(row(name, [simulate(W, Params(**{**CAL, **ours, **kw}), c) for c in CAPS]), flush=True)
