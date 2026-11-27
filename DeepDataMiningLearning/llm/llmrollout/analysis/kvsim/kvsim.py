"""Trace-driven simulator of agent rollouts on one SGLang server with a hybrid model (attention KV + recurrent state).

The workload replays recorded episodes: per turn the prompt length, the generated tokens and the tool time after it.
The server has a KV pool (tokens) and a state-slot pool; a running request holds 2 state slots, a cached episode prefix
holds its KV and 1 checkpoint slot. A turn reuses its episode's cached prefix only up to a state checkpoint
(`reuse` rule, measured from the logs); an evicted prefix falls back to the shared system prompt. Decode step time is a
lookup by batch size (CUDA-graph buckets, fitted on the logs); prefill is chunked at `prefill_rate` tokens/s.

Client policies (who may send): `cap` = episodes in flight per server (tasks run in parallel, a task's rollouts in
series). Server policies: LRU eviction, optional TTL retention of finished prefixes (`ttl`), admission in FCFS order.
"""
from __future__ import annotations

import heapq
import json
import math
import random
from dataclasses import dataclass, field

STEP_MS = [(1, 7.6), (2, 8.3), (4, 10.0), (8, 12.2), (16, 14.2), (24, 16.5), (32, 18.5), (64, 26.0)]


def step_ms(b):
    for cap, ms in STEP_MS:
        if b <= cap:
            return ms
    return STEP_MS[-1][1] * b / STEP_MS[-1][0]


@dataclass
class Params:
    kv_pool: int = 207_872          # max_total_num_tokens at mem_fraction 0.92
    state_slots: int = 40           # max_mamba_cache_size
    slots_per_req: int = 2
    max_running: int = 20
    sys_prefix: int = 1664          # system prompt + tools, shared by every episode
    prefill_rate: float = 15_000.0  # tokens/s
    prefill_chunk: int = 16_384
    prefill_overhead: float = 0.02  # s per prefill batch
    client_overhead: float = 0.5    # s per turn outside the server (HTTP, tokenization)
    reuse: str = "noreplay"         # noreplay | replay | exact
    q_prev: float = 0.5             # noreplay: chance the previous prompt's end checkpoint is usable
    ttl: float = 0.0                # s a finished prefix is protected from eviction (0 = plain LRU)
    ttl_cap: float = 0.5            # protected prefixes may hold at most this share of the KV pool
    ttl_min_running: int = 0        # retention gives way while fewer requests run (the sweep's server: 8)
    policy: str = "lpm"             # queue order: lpm | fcfs
    reserve: int = 2048             # decode tokens a running request keeps reserved (admission counts them)
    partial: bool = True            # evict prefix tails page by page (SGLang's LRU leaves) instead of whole prefixes
    seed: int = 0


@dataclass
class Episode:
    eid: str
    turns: list                     # dicts: prompt, gen, tool
    i: int = 0
    cached: int = 0                 # tokens of this episode's prefix in the pool (0 = none)
    anchor: int = 0                 # longest checkpointed prefix the next turn can reuse
    last_use: float = 0.0
    protected_until: float = 0.0
    running: bool = False
    cps: list = field(default_factory=list)   # positions of this episode's state checkpoints


@dataclass
class Req:
    ep: Episode
    arrive: float
    prompt: int
    gen: int
    reuse: int = 0
    to_prefill: int = 0
    done_gen: int = 0
    admitted: float = 0.0
    gen_reserve: int = 1 << 30


@dataclass
class Stats:
    prompt: int = 0
    cached: int = 0
    gen: int = 0
    prefill_tokens: int = 0
    busy_prefill: float = 0.0
    busy_decode: float = 0.0
    run_area: float = 0.0
    queue_area: float = 0.0
    evictions: int = 0
    tick_reusable: int = 0
    tick_lost: int = 0
    releases: int = 0
    evicted_tokens: int = 0
    turn_latency: list = field(default_factory=list)


class Server:
    def __init__(self, p: Params):
        self.p = p
        self.rng = random.Random(p.seed)
        self.t = 0.0
        self.queue: list[Req] = []
        self.running: list[Req] = []
        self.episodes: dict[str, Episode] = {}
        self.st = Stats()

    # memory accounting -------------------------------------------------------------------------------------------
    def kv_used(self, with_reserve=False):
        """System prompt once, every cached (idle) episode prefix, every running request's own tokens and, for
        admission, the decode tokens reserved for running requests."""
        sys_ = self.p.sys_prefix
        idle = sum(e.cached for e in self.episodes.values() if not e.running)
        used = sys_ + idle + sum(max(0, r.prompt - sys_) + r.done_gen for r in self.running)
        if with_reserve:
            used += sum(max(0, min(r.gen_reserve, self.p.reserve) - r.done_gen) for r in self.running)
        return used

    def slots_used(self):
        return self.p.slots_per_req * len(self.running) + sum(1 for e in self.episodes.values() if e.cached and not e.running)

    def locked(self, e):
        return e.protected_until > self.t

    def lru(self, keep):
        """The least recently used idle prefix that is not retained (SGLang evicts only unlocked nodes)."""
        cands = [e for e in self.episodes.values() if e.cached and not e.running and e is not keep and not self.locked(e)]
        return min(cands, key=lambda e: e.last_use) if cands else None

    def release_one(self):
        """Give back the oldest retained prefix (the patch: when nothing could be admitted and few requests run)."""
        held = [e for e in self.episodes.values() if e.cached and not e.running and self.locked(e)]
        if not held:
            return False
        min(held, key=lambda e: e.protected_until).protected_until = self.t
        self.st.releases += 1
        return True

    def trim(self, e, tokens):
        """Evict `tokens` from the tail of e's prefix (LRU leaves first); its reuse falls back to an earlier checkpoint."""
        x = min(tokens, e.cached)
        e.cached -= x
        end = self.p.sys_prefix + e.cached
        e.anchor = max([c for c in e.cps if c <= min(end, e.anchor)], default=0) if e.cached else 0
        if not e.cached:
            e.cps = []
        self.st.evicted_tokens += x
        self.st.evictions += 1
        return x

    def fits(self, kv_need, slots_need, keep):
        """Would the request fit after evicting every unlocked idle prefix? (SGLang's budget: free + evictable.)"""
        idle = sum(e.cached for e in self.episodes.values() if e.cached and not e.running and e is not keep and not self.locked(e))
        n_idle = sum(1 for e in self.episodes.values() if e.cached and not e.running and e is not keep and not self.locked(e))
        free_kv = self.p.kv_pool - self.kv_used(with_reserve=True) + idle
        free_slots = self.p.state_slots - self.slots_used() + n_idle
        return free_kv >= kv_need and free_slots >= slots_need

    def make_room(self, kv_need, slots_need, keep=None):
        while True:
            short = kv_need - (self.p.kv_pool - self.kv_used())   # allocation evicts only for real tokens
            if short > 0:
                e = self.lru(keep)
                if e is None:
                    return False
                self.trim(e, short if self.p.partial else e.cached)
                continue
            if self.p.state_slots - self.slots_used() < slots_need:
                e = self.lru(keep)
                if e is None:
                    return False
                self.trim(e, e.cached)
                continue
            return True

    # requests ----------------------------------------------------------------------------------------------------
    def submit(self, ep: Episode, t):
        turn = ep.turns[ep.i]
        self.queue.append(Req(ep, t, turn["prompt"], max(1, turn["gen"])))

    def match(self, r):
        sys_ = self.p.sys_prefix
        reuse = min(r.ep.anchor, r.prompt) if r.ep.cached else 0
        return max(reuse, sys_ if r.prompt >= sys_ else 0)

    def admit(self):
        """One scheduling round. Queue order: longest prefix match first (lpm) or arrival (fcfs). The round stops at the
        first request that does not fit; if none was admitted and few requests run, one retained prefix is released.
        Returns True when the round released a prefix (the caller retries after one step)."""
        sys_ = self.p.sys_prefix
        if self.p.policy == "lpm":
            self.queue.sort(key=lambda r: -self.match(r))
        admitted = 0
        while self.queue and len(self.running) < self.p.max_running:
            r = self.queue[0]
            ep = r.ep
            held = ep.cached                                  # this episode's idle prefix, reused in place
            reuse = self.match(r)
            kv_need = max(0, r.prompt - sys_) - held + self.p.reserve
            slots_need = self.p.slots_per_req - (1 if held else 0)
            if not self.fits(kv_need, slots_need, ep):
                break
            self.make_room(kv_need - self.p.reserve, slots_need, keep=ep)
            self.queue.pop(0)
            ep.cached = 0
            ep.protected_until = 0.0
            ep.running = True
            r.reuse, r.to_prefill, r.admitted = reuse, r.prompt - reuse, self.t
            if getattr(ep, "prev_full", 0):
                expected = min(r.prompt, ep.prev_full)
                self.st.tick_reusable += expected
                self.st.tick_lost += max(0, expected - reuse)
            self.running.append(r)
            self.st.prompt += r.prompt
            self.st.cached += reuse
            admitted += 1
        if self.queue and not admitted:
            if not self.running:                       # nothing can run: every retained prefix goes (no deadlock)
                if any(self.locked(e) for e in self.episodes.values() if e.cached and not e.running):
                    self.release_all()
                    return True
            elif len(self.running) < self.p.ttl_min_running:
                return self.release_one()
        return False

    def release_all(self):
        for e in self.episodes.values():
            e.protected_until = min(e.protected_until, self.t)

    def finish(self, r: Req):
        ep = r.ep
        self.running.remove(r)
        ep.running = False
        full = r.prompt + r.gen
        turn = ep.turns[ep.i]
        nxt = ep.turns[ep.i + 1] if ep.i + 1 < len(ep.turns) else None
        if self.p.reuse == "exact":
            anchor = full
        elif self.p.reuse == "replay":
            anchor = max(0, (full // 64) * 64 - 128)
        else:  # noreplay: the next prompt drops the generation prompt; the end-of-prompt checkpoint is usable or not
            anchor = (r.prompt // 64) * 64 - 64 if self.rng.random() < self.p.q_prev else r.reuse
        ep.cached, ep.anchor = full - self.p.sys_prefix, anchor
        ep.prev_full = full
        ep.cps = sorted(set(ep.cps + [anchor, r.reuse]))
        ep.last_use = self.t
        if self.p.ttl > 0:
            held = [e for e in self.episodes.values() if self.locked(e) and not e.running and e.cached]
            ep.protected_until = self.t + self.p.ttl
            held.append(ep)
            # caps: a share of the KV pool and half the state slots; the oldest retained prefixes go first
            while held and (sum(e.cached for e in held) > self.p.ttl_cap * self.p.kv_pool
                            or len(held) > self.p.state_slots // 2):
                old = min(held, key=lambda e: e.protected_until)
                old.protected_until = self.t
                held.remove(old)
        self.st.turn_latency.append(self.t - r.arrive)
        ep.i += 1
        return turn, nxt


def episode_ctx(e):
    return max(t["prompt"] + t["gen"] for t in e["turns"])


def simulate(groups, p: Params, cap: int, admit="cap", alpha=1.0, est="mean", gate=None):
    """groups: list of tasks, each a list of episodes (dict eid, turns) run in series. Returns a summary dict.
    admit="cap": at most `cap` tasks in flight. admit="kv": also start a task only while the expected contexts of the
    episodes in flight fit in alpha x the KV pool; est="mean" uses the workload's mean episode context (known from
    earlier runs), est="oracle" each episode's own final context. admit="aimd": llmrollout's gate (gate.py): the bound
    L starts at `cap`; every gate["tick"] s it halves when lost / reusable prefix tokens exceed gate["max_loss"], and
    grows by one while tasks wait."""
    g = {**dict(tick=10.0, max_loss=0.25, lo=4, hi=64), **(gate or {})}
    limit = [cap]
    trace_L = []
    srv = Server(p)
    events = []      # (time, seq, kind, payload)
    seq = 0

    def push(t, kind, payload):
        nonlocal seq
        heapq.heappush(events, (t, seq, kind, payload)); seq += 1

    pending = list(groups)
    active = 0
    mean_ctx = sum(episode_ctx(e) for g in groups for e in g) / max(1, sum(len(g) for g in groups))
    live = {}

    def est_of(e):
        return episode_ctx(e) if est == "oracle" else mean_ctx

    def can_start():
        if not pending or active >= limit[0]:
            return False
        if admit != "kv" or not live:
            return True
        return sum(live.values()) + est_of(pending[0][0]) <= alpha * p.kv_pool

    def start_task(t):
        nonlocal active
        if not can_start():
            return False
        g = pending.pop(0)
        eps = [Episode(e["eid"], e["turns"]) for e in g]
        for ep, e in zip(eps, g):
            ep.est = est_of(e)
        active += 1
        start_episode(eps, t)
        return True

    def start_episode(eps, t):
        ep = eps.pop(0)
        ep.rest = eps
        srv.episodes[ep.eid] = ep
        live[ep.eid] = ep.est
        push(t + p.client_overhead, "arrive", ep)

    done = 0
    while start_task(0.0):
        pass
    if admit == "aimd":
        push(g["tick"], "tick", None)
    while events or srv.queue or srv.running:
        # deliver arrivals that are due
        while events and events[0][0] <= srv.t + 1e-9:
            _, _, kind, ep = heapq.heappop(events)
            if kind == "arrive":
                srv.submit(ep, srv.t)
            elif kind == "tick":
                re_, lo_ = srv.st.tick_reusable, srv.st.tick_lost
                if re_ and lo_ / re_ > g["max_loss"]:
                    limit[0] = max(g["lo"], limit[0] // 2)
                elif pending and active >= limit[0]:
                    limit[0] = min(g["hi"], limit[0] + 1)
                srv.st.tick_reusable = srv.st.tick_lost = 0
                trace_L.append(limit[0])
                while start_task(srv.t):
                    pass
                if pending or active:
                    push(srv.t + g["tick"], "tick", None)
        released = srv.admit()
        if not srv.running:
            if released:
                continue
            if not events or (all(k == "tick" for _, _, k, _ in events) and not srv.queue and not active):
                break
            nt = events[0][0]
            srv.st.queue_area += len(srv.queue) * (nt - srv.t)
            srv.t = nt
            continue
        # one prefill chunk if any admitted request still needs prefill, else a block of decode steps
        pre = [r for r in srv.running if r.to_prefill > 0]
        if pre:
            budget, dt = p.prefill_chunk, p.prefill_overhead
            for r in pre:
                n = min(r.to_prefill, budget)
                r.to_prefill -= n; budget -= n; dt += n / p.prefill_rate
                srv.st.prefill_tokens += n
                if budget <= 0:
                    break
            srv.st.busy_prefill += dt
        else:
            dec = srv.running
            ms = step_ms(len(dec)) / 1e3
            k = min(r.gen - r.done_gen for r in dec)
            if events:
                k = max(1, min(k, math.ceil((events[0][0] - srv.t) / ms)))
            if released or srv.queue:
                k = min(k, 4)      # the scheduler retries admission every step while requests wait
            dt = k * ms
            for r in dec:
                r.done_gen += k
            srv.st.gen += k * len(dec)
            srv.st.busy_decode += dt
        srv.st.run_area += len(srv.running) * dt
        srv.st.queue_area += len(srv.queue) * dt
        srv.t += dt
        for r in [r for r in srv.running if r.to_prefill == 0 and r.done_gen >= r.gen]:
            turn, nxt = srv.finish(r)
            ep = r.ep
            if nxt is not None:
                push(srv.t + p.client_overhead + turn["tool"], "arrive", ep)
            else:
                ep.cached = ep.anchor = 0           # the episode is over; its prefix is free to evict
                srv.episodes.pop(ep.eid, None)
                live.pop(ep.eid, None)
                done += 1
                if ep.rest:
                    start_episode(ep.rest, srv.t)
                else:
                    active -= 1
                while start_task(srv.t):
                    pass
    st = srv.st
    wall = srv.t
    n_eps = sum(len(x) for x in groups)
    assert done == n_eps, f'{n_eps - done} episodes did not finish'
    return dict(cap=cap, wall_h=wall / 3600, eps_h=n_eps / (wall / 3600) if wall else 0, gen_tok_h=st.gen / (wall / 3600) if wall else 0,
                hit=st.cached / max(1, st.prompt), prefill_M=st.prefill_tokens / 1e6,
                running=st.run_area / wall if wall else 0, queue=st.queue_area / wall if wall else 0,
                evictions=st.evictions, L_mean=sum(trace_L) / len(trace_L) if trace_L else cap, busy=(st.busy_prefill + st.busy_decode) / wall if wall else 0, lat_mean=sum(st.turn_latency) / max(1, len(st.turn_latency)), lat_med=sorted(st.turn_latency)[len(st.turn_latency) // 2] if st.turn_latency else 0,
                busy_prefill=st.busy_prefill / wall if wall else 0, busy_decode=st.busy_decode / wall if wall else 0)


def load_groups(path, bench_filter=None):
    """Episodes from extract.py output, grouped by task in order of the recorded rollout index."""
    tasks = {}
    for line in open(path):
        d = json.loads(line)
        ep = d["ep"]
        parts = ep.split("/")
        task = "/".join(parts[:-2])
        if bench_filter and not ep.startswith(bench_filter):
            continue
        T = d["turns"]
        turns = []
        for j, t in enumerate(T):
            nxt0 = T[j + 1]["t0"] if j + 1 < len(T) else None
            tool = (nxt0 - t["t1"]) if nxt0 else 0.0
            turns.append(dict(prompt=t["prompt"], gen=t["gen"], tool=max(0.0, tool), cached_obs=t["cached"]))
        tasks.setdefault(task, []).append(dict(eid=ep, turns=turns))
    return [sorted(v, key=lambda e: e["eid"]) for _, v in sorted(tasks.items())]
