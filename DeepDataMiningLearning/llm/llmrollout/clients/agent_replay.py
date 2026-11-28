"""Replay recorded agent episodes against any OpenAI-compatible server, without tools or sandboxes.

Each recorded turn becomes one chat request with the same shape as the original (analysis/kvsim/extract.py output):
the conversation grows by the turn's new prompt tokens (synthetic text standing in for the tool output), the request
asks for the turn's generated tokens (max_tokens, ignore_eos where the server honors it), the reply is appended to the
history (append-only, as a harness that replays its own turns), and the next turn waits the recorded tool time
(scaled by --tool-scale). `--episodes` run at a time, the rest wait. Every request's latency, TTFT and cached tokens
are written, so the same workload compares engines and platforms (H200, Jetson Thor, Apple Silicon).

python agent_replay.py --url http://127.0.0.1:8000/v1 --model M --trace trace.jsonl --episodes 4 --out replay.jsonl
"""
import argparse, asyncio, json, os, random, time

import aiohttp

WORDS = ("alpha beta gamma delta sample gene count matrix value table column row result error file path read write "
         "mean median test score model fit data frame index level group tissue control batch norm log fold change").split()


def filler(n_tokens, rng, per_word):
    """About n_tokens of text (per_word: tokens per filler word, measured on the server); the seed makes episodes distinct."""
    n = max(1, int(n_tokens / per_word))
    return " ".join(rng.choice(WORDS) + str(rng.randint(0, 99)) for _ in range(n))


def load(path, max_episodes, max_turns, len_scale, max_ctx):
    eps = []
    for line in open(path):
        d = json.loads(line)
        T, turns, prev_end = d["turns"], [], 0
        for j, t in enumerate(T[:max_turns] if max_turns else T):
            new = max(16, int((t["prompt"] - prev_end) * len_scale))
            gen = max(8, int(t["gen"] * len_scale))
            nxt = T[j + 1]["t0"] if j + 1 < len(T) else None
            tool = max(0.0, (nxt - t["t1"])) if nxt else 0.0
            if max_ctx and sum(x["new"] + x["gen"] for x in turns) + new + gen > max_ctx:
                break
            turns.append(dict(new=new, gen=gen, tool=tool))
            prev_end = t["prompt"] + t["gen"]
        if turns:
            eps.append(dict(id=d["ep"], turns=turns))
        if max_episodes and len(eps) >= max_episodes:
            break
    return eps


async def one_request(session, a, messages, max_tokens, tries=3):
    """One turn; a dropped connection is retried (recorded as `retries`), since shared servers and gateways drop some."""
    for k in range(tries):
        try:
            r = await _request(session, a, messages, max_tokens)
            r["retries"] = k
            return r
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if k == tries - 1:
                return dict(error=f"{type(e).__name__}: {e}"[:200], latency=0.0, retries=k)
            await asyncio.sleep(2 * (k + 1))


async def _request(session, a, messages, max_tokens):
    body = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": a.temperature,
            "stream": True, "stream_options": {"include_usage": True}}
    if a.ignore_eos:
        body["ignore_eos"] = True
    if a.no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t0, ttft, text, usage = time.time(), None, [], {}
    async with session.post(a.url.rstrip("/") + "/chat/completions", json=body) as r:
        if r.status >= 400:
            return dict(error=f"HTTP {r.status}: {(await r.text())[:200]}", latency=time.time() - t0)
        async for raw in r.content:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text.append(delta.get("content") or "")
    details = usage.get("prompt_tokens_details") or {}
    return dict(latency=time.time() - t0, ttft=ttft, text="".join(text), prompt=usage.get("prompt_tokens"),
                gen=usage.get("completion_tokens"), cached=details.get("cached_tokens", usage.get("cached_tokens")))


async def episode(ep, i, a, session, sem, out, t_start):
    rng = random.Random(f"{a.seed}:{i}")
    messages = [{"role": "system", "content": a.system}]
    per_word, last_prompt, last_gen = 2.9, None, 0
    async with sem:
        for k, t in enumerate(ep["turns"]):
            words = max(1, int(t["new"] / per_word))
            messages.append({"role": "user", "content": filler(t["new"], rng, per_word)})
            r = await one_request(session, a, messages, t["gen"])
            if r.get("prompt") and last_prompt is not None:
                # tokens the server counted for this turn's filler: the growth minus the previous reply
                added = r["prompt"] - last_prompt - last_gen
                if added > 0:
                    per_word = min(5.0, max(1.0, 0.5 * per_word + 0.5 * added / words))
            last_prompt, last_gen = r.get("prompt"), r.get("gen") or 0
            r.update(ep=ep["id"], turn=k, want_new=t["new"], want_gen=t["gen"], t=time.time() - t_start)
            out.write(json.dumps({k2: v for k2, v in r.items() if k2 != "text"}) + "\n"); out.flush()
            if "error" in r:
                return
            messages.append({"role": "assistant", "content": r["text"] or "ok"})
            if k + 1 < len(ep["turns"]):
                await asyncio.sleep(t["tool"] * a.tool_scale)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True); ap.add_argument("--out", default="replay.jsonl")
    ap.add_argument("--episodes", type=int, default=4, help="episodes in flight")
    ap.add_argument("--max-episodes", type=int, default=8); ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--len-scale", type=float, default=1.0, help="scale new prompt and generated tokens")
    ap.add_argument("--max-ctx", type=int, default=0, help="stop an episode before its context passes this")
    ap.add_argument("--tool-scale", type=float, default=1.0); ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--ignore-eos", action="store_true"); ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--api-key-env", default="", help="environment variable holding the API key (never on the command line)")
    ap.add_argument("--system", default="You are a data-analysis agent. Continue the analysis.")
    a = ap.parse_args()
    eps = load(a.trace, a.max_episodes, a.max_turns, a.len_scale, a.max_ctx)
    sem = asyncio.Semaphore(a.episodes)
    t0 = time.time()
    key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), headers=headers) as session:
        with open(a.out, "w") as out:
            await asyncio.gather(*(episode(e, i, a, session, sem, out, t0) for i, e in enumerate(eps)))
    rows = [json.loads(l) for l in open(a.out)]
    ok = [r for r in rows if "error" not in r]
    wall = time.time() - t0
    prompt = sum(r.get("prompt") or 0 for r in ok); cached = sum(r.get("cached") or 0 for r in ok)
    gen = sum(r.get("gen") or 0 for r in ok)
    summary = dict(episodes=len(eps), in_flight=a.episodes, turns=len(ok), errors=len(rows) - len(ok), wall_s=round(wall, 1),
                   episodes_per_h=round(len(eps) / wall * 3600, 2), gen_tok_s=round(gen / wall, 1),
                   cached_share=round(cached / prompt, 3) if prompt else None,
                   turn_latency_mean=round(sum(r["latency"] for r in ok) / max(1, len(ok)), 2),
                   ttft_mean=round(sum(r["ttft"] or 0 for r in ok) / max(1, len(ok)), 2))
    print(json.dumps(summary))


if __name__ == "__main__":
    asyncio.run(main())
