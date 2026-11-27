"""Replay the 4/8/12-episode sweep (eval1 then v50) and compare with the measured runs."""
import itertools, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kvsim import Params, simulate, load_groups

MEAS = {4: dict(wall=2.40, hit=0.845, queue=0.00, gen=0.87), 8: dict(wall=1.93, hit=0.744, queue=0.98, gen=1.11),
        12: dict(wall=1.72, hit=0.678, queue=2.50, gen=1.19)}

def run(p, np_):
    out = []
    for bench in ("eval1/", "v50/"):
        g = load_groups(f"np{np_}.jsonl", bench)
        out.append(simulate(g, p, np_))
    wall = sum(o["wall_h"] for o in out)
    w = [o["wall_h"] / wall for o in out]
    agg = lambda k: sum(o[k] * wi for o, wi in zip(out, w))
    return dict(wall=wall, hit=agg("hit"), queue=agg("queue"), running=agg("running"), gen=agg("gen_tok_h") / 1e6,
                prefill=sum(o["prefill_M"] for o in out), ev=sum(o["evictions"] for o in out))

def score(p):
    err = 0; rows = []
    for n, m in MEAS.items():
        r = run(p, n); rows.append((n, r))
        err += ((r["wall"] - m["wall"]) / m["wall"] / 0.03) ** 2 + ((r["hit"] - m["hit"]) / 0.02) ** 2 + ((r["queue"] - m["queue"]) / 0.5) ** 2
    return err, rows

if __name__ == "__main__":
    base = dict(ttl=30.0, ttl_min_running=8, reuse="noreplay")
    best = None
    for rate, oh, q, res in itertools.product((14000, 16000, 18000), (0.6, 0.8), (0.5, 0.55, 0.6), (6554, 8192, 9830, 11468)):
        p = Params(prefill_rate=rate, client_overhead=oh, q_prev=q, reserve=res, **base)
        e, rows = score(p)
        if best is None or e < best[0]:
            best = (e, p, rows)
    e, p, rows = best
    print(f"best: prefill_rate {p.prefill_rate:.0f} client_overhead {p.client_overhead} q_prev {p.q_prev} reserve {p.reserve}  err {e:.3f}")
    for n, r in rows:
        m = MEAS[n]
        print(f"  np{n}: wall {r['wall']:.2f} h (meas {m['wall']}), hit {r['hit']:.1%} (meas {m['hit']:.1%}), "
              f"queue {r['queue']:.2f} (meas {m['queue']}), running {r['running']:.2f}, gen {r['gen']:.2f}M/h (meas {m['gen']}), "
              f"uncached prefill {r['prefill']:.2f}M, evictions {r['ev']}")
