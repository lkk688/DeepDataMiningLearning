"""Episode admission gate: an HTTP proxy between an agent harness and an OpenAI-compatible server (SGLang).

The server sees requests, not episodes, so when too many agent episodes are live their cached contexts evict each
other and every turn re-prefills its whole context (rollout27, and Flash-Next on one H200: 10x more prefill than
generated tokens at 32 workers). The gate bounds the number of live episodes instead:

  - an episode is live while it has a request in flight or sent one in the last --live-s seconds (it is running a
    tool and will be back); its requests are forwarded at once, since its context is likely still cached;
  - a request that would make an episode live (its first turn, or a return after a long pause) waits until fewer
    than L episodes are live;
  - a request the upstream fails (connection error or 5xx) does not keep its episode live, so a dead server makes
    requests fail fast instead of queueing behind episodes that will never be cached;
  - L adapts by AIMD every --tick-s seconds on a thrash signal: halve it when the signal says episodes are evicting
    each other, add one when episodes are waiting and the signal is healthy.

Signals (--signal):
  reuse (default)  the share of reusable prefix that was not served from the cache. A request whose messages extend an
                   earlier request of the same episode could reuse that request's prompt + completion; the server
                   reports what it actually reused (usage.prompt_tokens_details.cached_tokens, which needs SGLang
                   --enable-cache-report or vLLM --enable-prompt-tokens-details). Lost / reusable above --max-loss
                   halves L. First turns and sibling branches reuse nothing they could have, so they do not count.
  hit              the server's overall prefix-cache hit rate (/metrics) below --min-hit halves L. Cold first turns
                   lower it too, so it over-throttles; kept for servers that cannot report per-request reuse.

Policies (--policy):
  kv (recommended)  a fixed bound L = alpha x KV pool / expected episode context, re-evaluated every tick. The pool is
                    --kv-pool or the server's max_total_num_tokens (/get_server_info); the context is --ctx or, once
                    --min-eps episodes have ended, the mean of their largest prompt + completion. In the trace-driven
                    simulator (analysis/kvsim, calibrated on Flash-Next / H200 logs) this cap with an LPM server matched
                    or beat AIMD in throughput at a third of the turn latency; AIMD oscillated on an FCFS server.
  aimd              the AIMD bound above, on --signal.

Episodes are keyed by a hash of their first two messages (system prompt and task), or an X-Episode-Id header. The
branches of one failure state share both messages, so they are one group: admitted together, and counted once.

python -m llmrollout.gate --upstream http://127.0.0.1:30078 --port 30079 --log gate.log
(or run gate.py directly; the agent workload starts it when gate.enabled is set)
"""
import argparse, asyncio, hashlib, json, time
from aiohttp import ClientSession, ClientTimeout, web


def digest(messages) -> str:
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def usage_of(body: bytes):
    """The usage block of a chat completion, streamed (last SSE event that has one) or not."""
    text = body.decode(errors="replace").strip()
    try:
        if not text.startswith("data:"):
            return json.loads(text).get("usage")
        for line in reversed(text.splitlines()):
            if line.startswith("data:") and '"usage"' in line and line[5:].strip() != "[DONE]":
                u = json.loads(line[5:]).get("usage")
                if u:
                    return u
    except ValueError:
        pass
    return None


class Gate:
    def __init__(self, a):
        self.a = a
        self.limit = a.start
        self.last_seen = {}          # episode -> time of its last request start or end
        self.in_flight = {}          # episode -> requests in flight
        self.waiting = 0
        self.cond = asyncio.Condition()
        self.prev = None             # hit signal: (prompt_tokens_total, cached_tokens_total) at the previous tick
        self.seen = {}               # reuse signal: episode -> {message-list length: {digest: prompt + completion tokens}}
        self.reusable = self.lost = 0   # reuse signal, this tick
        self.ctx = {}                # kv policy: episode -> largest prompt + completion seen
        self.pool = a.kv_pool or None

    def expected(self, ep, messages) -> int:
        """Tokens this request could have reused: the longest earlier request of the episode whose messages it extends."""
        best = 0
        for n, digests in self.seen.get(ep, {}).items():
            if n < len(messages):
                best = max(best, digests.get(digest(messages[:n]), 0))
        return best

    def observe(self, ep, messages, usage, expected) -> None:
        if not usage:
            return
        prompt, completion = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        self.ctx[ep] = max(self.ctx.get(ep, 0), prompt + completion)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if expected and cached is not None:
            expected = min(expected, prompt)
            self.reusable += expected
            self.lost += max(0, expected - cached)
        by_len = self.seen.setdefault(ep, {})
        by_len.setdefault(len(messages), {})[digest(messages)] = prompt + completion
        if sum(len(d) for d in by_len.values()) > 256:          # bound the memory per episode: keep the longest
            for n in sorted(by_len)[: len(by_len) // 2]:
                by_len.pop(n)

    def live(self, now):
        return {e for e, t in self.last_seen.items() if self.in_flight.get(e) or now - t < self.a.live_s}

    @staticmethod
    def key(body, headers):
        if "X-Episode-Id" in headers:
            return headers["X-Episode-Id"]
        head = json.dumps(body.get("messages", [])[:2], sort_keys=True)
        return hashlib.sha1(head.encode()).hexdigest()[:16]

    async def admit(self, ep):
        async with self.cond:
            now = time.monotonic()
            if ep not in self.live(now):
                self.waiting += 1
                await self.cond.wait_for(lambda: len(self.live(time.monotonic())) < self.limit)
                self.waiting -= 1
            self.in_flight[ep] = self.in_flight.get(ep, 0) + 1
            self.last_seen[ep] = time.monotonic()

    async def release(self, ep, ok=True):
        async with self.cond:
            self.in_flight[ep] -= 1
            if ok:
                self.last_seen[ep] = time.monotonic()
            elif not self.in_flight[ep]:
                # the upstream failed: do not hold a live slot for an episode whose context is not cached
                self.last_seen.pop(ep, None)
            self.cond.notify_all()

    async def counters(self, session):
        async with session.get(self.a.upstream + "/metrics") as r:
            text = await r.text()
        val = lambda name: sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(name + "{"))
        return val("sglang:prompt_tokens_total"), val("sglang:cached_tokens_total")

    async def kv_pool(self, session):
        """max_total_num_tokens from SGLang's /get_server_info (searched anywhere in the reply)."""
        def find(x):
            if isinstance(x, dict):
                if isinstance(x.get("max_total_num_tokens"), int):
                    return x["max_total_num_tokens"]
                x = list(x.values())
            if isinstance(x, list):
                for v in x:
                    n = find(v)
                    if n:
                        return n
            return None
        async with session.get(self.a.upstream + "/get_server_info") as r:
            return find(await r.json(content_type=None))

    def kv_limit(self):
        """alpha x pool / expected context, or None while the context is not known yet."""
        now = time.monotonic()
        ended = [c for e, c in self.ctx.items() if e not in self.live(now)]
        ctx = self.a.ctx or (sum(ended) / len(ended) if len(ended) >= self.a.min_eps else None)
        if not (ctx and self.pool):
            return None, ctx
        return max(self.a.lo, min(self.a.hi, int(self.a.alpha * self.pool / ctx))), ctx

    async def tick(self, session, log):
        while True:
            await asyncio.sleep(self.a.tick_s)
            if self.a.policy == "kv":
                if not self.pool:
                    try:
                        self.pool = await self.kv_pool(session)
                    except Exception as e:
                        print(json.dumps({"t": round(time.time()), "server_info_error": str(e)[:100]}), file=log, flush=True)
                async with self.cond:
                    old = self.limit
                    lim, ctx = self.kv_limit()
                    if lim:
                        self.limit = lim
                    self.cond.notify_all()
                    live = len(self.live(time.monotonic()))
                print(json.dumps({"t": round(time.time()), "limit": self.limit, "prev_limit": old, "live": live,
                                  "waiting": self.waiting, "pool": self.pool, "ctx": None if ctx is None else round(ctx)}),
                      file=log, flush=True)
                continue
            signal, bad = None, False
            if self.a.signal == "reuse":
                if self.reusable >= self.a.min_tokens:
                    signal = self.lost / self.reusable
                    bad = signal > self.a.max_loss
                self.reusable = self.lost = 0
            else:
                try:
                    cur = await self.counters(session)
                except Exception as e:
                    print(json.dumps({"t": round(time.time()), "metrics_error": str(e)[:100]}), file=log, flush=True)
                    continue
                if self.prev is not None:
                    prompt, cached = cur[0] - self.prev[0], cur[1] - self.prev[1]
                    if prompt >= self.a.min_tokens:
                        signal = cached / prompt
                        bad = signal < self.a.min_hit
                self.prev = cur
            async with self.cond:
                old = self.limit
                if bad:
                    self.limit = max(self.a.lo, self.limit // 2)
                elif self.waiting:
                    self.limit = min(self.a.hi, self.limit + 1)
                self.cond.notify_all()
                live = len(self.live(time.monotonic()))
            print(json.dumps({"t": round(time.time()), "limit": self.limit, "prev_limit": old, "live": live,
                              "waiting": self.waiting, self.a.signal: None if signal is None else round(signal, 3)}),
                  file=log, flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:30078"); ap.add_argument("--port", type=int, default=30079)
    ap.add_argument("--start", type=int, default=12); ap.add_argument("--lo", type=int, default=4)
    ap.add_argument("--hi", type=int, default=64); ap.add_argument("--live-s", type=float, default=60)
    ap.add_argument("--tick-s", type=float, default=10)
    ap.add_argument("--signal", choices=("reuse", "hit"), default="reuse")
    ap.add_argument("--max-loss", type=float, default=0.25, help="reuse: lost / reusable above this halves L")
    ap.add_argument("--min-hit", type=float, default=0.7, help="hit: a prefix-cache hit rate below this halves L")
    ap.add_argument("--min-tokens", type=int, default=20000, help="tokens a tick needs before its signal counts")
    ap.add_argument("--policy", choices=("kv", "aimd"), default="aimd")
    ap.add_argument("--alpha", type=float, default=1.0, help="kv: share of the KV pool the live episodes may expect")
    ap.add_argument("--ctx", type=float, default=0, help="kv: expected episode context in tokens (0 = learn it)")
    ap.add_argument("--kv-pool", type=int, default=0, help="kv: KV pool in tokens (0 = ask the server)")
    ap.add_argument("--min-eps", type=int, default=5, help="kv: ended episodes before the learned context is used")
    ap.add_argument("--log", default="gate.log")
    a = ap.parse_args()
    gate, log = Gate(a), open(a.log, "a")
    session = ClientSession(timeout=ClientTimeout(total=None))

    async def proxy(request):
        raw = await request.read()
        ep, messages, expected, body = None, [], 0, []
        if request.path.endswith("/chat/completions"):
            try:
                req = json.loads(raw)
                ep, messages = gate.key(req, request.headers), req.get("messages", [])
                if ((req.get("custom_params") or {}).get("llmrollout_hints") or {}).get("release"):
                    ep = None          # an episode's end (memory.KVHints.release), not an episode: never queued
            except (ValueError, AttributeError):
                ep = None
        if ep is not None:
            expected = gate.expected(ep, messages)
            await gate.admit(ep)
        ok = False
        try:
            headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
            async with session.request(request.method, a.upstream + request.path_qs, data=raw, headers=headers) as up:
                resp = web.StreamResponse(status=up.status, headers={k: v for k, v in up.headers.items()
                                                                     if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")})
                await resp.prepare(request)
                size = 0
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                    if ep is not None and size < 8 << 20:            # keep the reply to read its usage
                        body.append(chunk); size += len(chunk)
                await resp.write_eof()
                ok = up.status < 500
                if ok and ep is not None:
                    gate.observe(ep, messages, usage_of(b"".join(body)), expected)
                return resp
        finally:
            if ep is not None:
                await gate.release(ep, ok)

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", proxy)
    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", a.port).start()
    print(json.dumps({"t": round(time.time()), "started": vars(a)}), file=log, flush=True)
    await gate.tick(session, log)


if __name__ == "__main__":
    asyncio.run(main())
