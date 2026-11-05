"""Prefill speed and prefix-cache reuse: time to first token (max_tokens 1) of a fresh 8K prompt, the same prompt twice
more (cached), then a fresh 16K prompt and again. Prompts carry a timestamp so a rerun never hits an old cache.

TOKENIZER_JSON=<model>/tokenizer.json python prefill_probe.py [--url http://127.0.0.1:30078] [--model Qwen3.8-Flash-Next]
(run from clients/, or with clients/ on PYTHONPATH: it uses prefill_client.text_of)
"""
import argparse, json, time, urllib.request

from prefill_client import text_of


def ttft(url, model, content):
    body = {"model": model, "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter(); r = json.loads(urllib.request.urlopen(req, timeout=600).read()); dt = time.perf_counter() - t
    return round(dt, 2), r["usage"]["prompt_tokens"], (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30078"); ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    a = ap.parse_args()
    tag = str(time.time())
    p8, p16 = f"Probe {tag} A. " + text_of(8192, 50000), f"Probe {tag} B. " + text_of(16384, 90000)
    for name, content in [("8K fresh", p8), ("8K again", p8), ("8K again", p8), ("16K fresh", p16), ("16K again", p16)]:
        s, n, cached = ttft(a.url, a.model, content)
        print(json.dumps({"case": name, "ttft_s": s, "prompt_tokens": n, "cached": cached, "prefill_tok_s": round(n / s)}))


if __name__ == "__main__":
    main()
