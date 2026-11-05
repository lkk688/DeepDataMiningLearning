"""Does sampling change time to first token on a cached context? Streams 64 tokens of one 8K rollout context under
greedy, T=0.7 without a seed, and T=0.7 with seeds; prints (TTFT, total) per setting. The first request warms the cache.

TOKENIZER_JSON=<model>/tokenizer.json python seed_probe.py [--url http://127.0.0.1:30078] [--model Qwen3.8-Flash-Next]
(run from clients/, or with clients/ on PYTHONPATH: it uses prefill_client.text_of)
"""
import argparse, json, random, time, urllib.request

from prefill_client import text_of


def run(url, model, ctx, extra):
    body = {"model": model, "max_tokens": 64, "stream": True, "chat_template_kwargs": {"enable_thinking": False},
            "messages": ctx, **extra}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter(); first = None
    for raw in urllib.request.urlopen(req, timeout=600):
        line = raw.decode().strip()
        if line.startswith("data:") and line != "data: [DONE]":
            for ch in json.loads(line[5:]).get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    first = first or time.perf_counter()
    return round((first or t) - t, 2), round(time.perf_counter() - t, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30078"); ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    a = ap.parse_args()
    system = f"Session {random.Random(1).randrange(10**12)}. You are a coding agent. Reference material:\n\n" + text_of(8192, 11)
    ctx = [{"role": "system", "content": system},
           {"role": "user", "content": "Using the reference material, propose one concrete improvement to the training recipe and justify it."}]
    for name, extra in [("greedy", {"temperature": 0}), ("greedy again", {"temperature": 0}),
                        ("T0.7 no seed", {"temperature": 0.7}), ("T0.7 seed 1000", {"temperature": 0.7, "seed": 1000}),
                        ("T0.7 seed 1001", {"temperature": 0.7, "seed": 1001}), ("T0.7 no seed", {"temperature": 0.7})]:
        print(json.dumps({"case": name, "ttft_s_total_s": run(a.url, a.model, ctx, extra)}), flush=True)


if __name__ == "__main__":
    main()
