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
  - L adapts by AIMD on the server's prefix-cache hit rate over the last --tick-s seconds: halve it when the hit
    rate falls below --min-hit (episodes are evicting each other), add one when episodes are waiting and the hit
    rate is healthy.

Episodes are keyed by a hash of their first two messages (system prompt and task), so it assumes one episode per
task; a harness running several rollouts of one task should send an X-Episode-Id header instead.

python -m llmrollout.gate --upstream http://127.0.0.1:30078 --port 30079 --log gate.log
(or run gate.py directly; the agent workload starts it when gate.enabled is set)
"""
import argparse, asyncio, hashlib, json, time
from aiohttp import ClientSession, ClientTimeout, web


class Gate:
    def __init__(self, a):
        self.a = a
        self.limit = a.start
        self.last_seen = {}          # episode -> time of its last request start or end
        self.in_flight = {}          # episode -> requests in flight
        self.waiting = 0
        self.cond = asyncio.Condition()
        self.prev = None             # (prompt_tokens_total, cached_tokens_total) at the previous tick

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

    async def tick(self, session, log):
        while True:
            await asyncio.sleep(self.a.tick_s)
            try:
                cur = await self.counters(session)
            except Exception as e:
                print(json.dumps({"t": round(time.time()), "metrics_error": str(e)[:100]}), file=log, flush=True)
                continue
            hit = None
            if self.prev is not None:
                prompt, cached = cur[0] - self.prev[0], cur[1] - self.prev[1]
                if prompt >= self.a.min_prompt:
                    hit = cached / prompt
            self.prev = cur
            async with self.cond:
                old = self.limit
                if hit is not None and hit < self.a.min_hit:
                    self.limit = max(self.a.lo, self.limit // 2)
                elif self.waiting and (hit is None or hit >= self.a.min_hit):
                    self.limit = min(self.a.hi, self.limit + 1)
                self.cond.notify_all()
                live = len(self.live(time.monotonic()))
            print(json.dumps({"t": round(time.time()), "limit": self.limit, "prev_limit": old, "live": live,
                              "waiting": self.waiting, "hit": None if hit is None else round(hit, 3)}), file=log, flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:30078"); ap.add_argument("--port", type=int, default=30079)
    ap.add_argument("--start", type=int, default=12); ap.add_argument("--lo", type=int, default=4)
    ap.add_argument("--hi", type=int, default=64); ap.add_argument("--live-s", type=float, default=60)
    ap.add_argument("--tick-s", type=float, default=10); ap.add_argument("--min-hit", type=float, default=0.7)
    ap.add_argument("--min-prompt", type=int, default=20000, help="prompt tokens a tick needs before its hit rate counts")
    ap.add_argument("--log", default="gate.log")
    a = ap.parse_args()
    gate, log = Gate(a), open(a.log, "a")
    session = ClientSession(timeout=ClientTimeout(total=None))

    async def proxy(request):
        raw = await request.read()
        ep = None
        if request.path.endswith("/chat/completions"):
            try:
                ep = gate.key(json.loads(raw), request.headers)
            except ValueError:
                ep = None
        if ep is not None:
            await gate.admit(ep)
        ok = False
        try:
            headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
            async with session.request(request.method, a.upstream + request.path_qs, data=raw, headers=headers) as up:
                resp = web.StreamResponse(status=up.status, headers={k: v for k, v in up.headers.items()
                                                                     if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")})
                await resp.prepare(request)
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                ok = up.status < 500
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
