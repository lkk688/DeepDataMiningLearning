"""Side calls: one extra model call on a live conversation plus a short request, with the conversation's own tools and
request settings, so the server answers it from the conversation's cached prefix and prefills only the request.

A side call does not think by default: the request ends with an assistant turn whose thinking block is already closed
and is sent with continue_final_message, so the model writes its answer at once. For Qwen3-style templates that text is
NO_THINK["qwen3"], what the template itself writes for enable_thinking=false; passing enable_thinking=false instead would
also drop the template's reasoning instructions from the system prompt, and the prompt would no longer match the
cached prefix. Measured on Flash-Next / SGLang: 87-99% of a side call's prompt served from cache, a few hundred tokens
decoded per note (README.md).

A harness plugs in with a query function: query(messages, **request_kwargs) -> (reply, usage), where reply has
content / reasoning_content and usage has prompt_tokens, cached_tokens, output_tokens. `openai_query` builds one for any
OpenAI-compatible endpoint; adapters/ build them for mimoagent and BatchAgent agents.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable

NO_THINK = {"qwen3": "\n</think>\n\n"}       # assistant prefix that closes the thinking block, per chat-template family

Query = Callable[..., "tuple[dict, dict]"]


@dataclass
class SideResult:
    text: str
    tag: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    error: str = ""
    probs: dict = field(default_factory=dict)   # classify(): label -> probability of the first token

    def record(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "text" and v not in ("", {}, None)}


class SideCaller:
    """Side calls on one conversation. `request_kwargs` are the conversation's own (tools, tool_choice, sampling): the
    prompt must render exactly like the conversation's next request for the cache to serve it."""

    def __init__(self, query: Query, request_kwargs: dict | None = None, template: str = "qwen3",
                 max_tokens: int = 4096, think: bool = False):
        self.query, self.kwargs = query, dict(request_kwargs or {})
        self.no_think, self.max_tokens, self.think = NO_THINK[template], max_tokens, think
        self.log: list[dict] = []                # SideResult.record() of every call

    def _request(self, messages, prompt, max_tokens, extra):
        msgs = list(messages) + [{"role": "user", "content": prompt}]
        kw = {**self.kwargs, "max_tokens": max_tokens, **(extra or {})}
        if not self.think:
            msgs.append({"role": "assistant", "content": self.no_think})
            kw["continue_final_message"] = True
        return msgs, kw

    def ask(self, messages: list, prompt: str, tag: str = "", max_tokens: int = 0) -> SideResult:
        """The reply to `prompt` asked at the end of `messages` ('' on failure; a side call never raises)."""
        msgs, kw = self._request(messages, prompt, max_tokens or self.max_tokens, None)
        try:
            reply, usage = self.query(msgs, **kw)
        except Exception as e:  # noqa: BLE001 - recorded; the caller goes on without the answer
            res = SideResult("", tag, error=f"{type(e).__name__}: {e}"[:200])
            self.log.append(res.record())
            return res
        text = (reply.get("content") or "").strip()
        if not text and not self.think:          # a reasoning parser may file the whole reply as reasoning
            text = (reply.get("reasoning_content") or "").replace("</think>", "").strip()
        elif not text:                           # cut off while thinking: the end of the reasoning is all there is
            text = (reply.get("reasoning_content") or "").strip()[-2000:]
        res = SideResult(text, tag, int(usage.get("prompt_tokens") or 0), int(usage.get("cached_tokens") or 0),
                         int(usage.get("output_tokens") or 0))
        self.log.append(res.record())
        return res

    def classify(self, messages: list, prompt: str, labels: list[str], tag: str = "") -> SideResult:
        """One decoded token; probs = each label's probability as the first token (needs a query function that returns
        usage["top_logprobs"]: [(token, logprob), ...], as openai_query does). text = the most likely label."""
        msgs, kw = self._request(messages, prompt, 1, {"logprobs": True, "top_logprobs": 20})
        try:
            _, usage = self.query(msgs, **kw)
        except Exception as e:  # noqa: BLE001
            res = SideResult("", tag, error=f"{type(e).__name__}: {e}"[:200])
            self.log.append(res.record())
            return res
        probs = {lab: 0.0 for lab in labels}
        for tok, lp in usage.get("top_logprobs") or []:
            if tok.strip() in probs:
                probs[tok.strip()] += math.exp(lp)
        best = max(probs, key=probs.get) if any(probs.values()) else ""
        res = SideResult(best, tag, int(usage.get("prompt_tokens") or 0), int(usage.get("cached_tokens") or 0),
                         int(usage.get("output_tokens") or 0), probs=probs)
        self.log.append(res.record())
        return res


def openai_query(client, model: str) -> Query:
    """A query function for an OpenAI-compatible endpoint (openai.OpenAI client): continue_final_message and other
    server-specific keys go through extra_body."""
    known = {"tools", "tool_choice", "max_tokens", "temperature", "top_p", "logprobs", "top_logprobs", "stop", "seed"}

    def query(messages, **kw):
        extra = {k: kw.pop(k) for k in list(kw) if k not in known}
        r = client.chat.completions.create(model=model, messages=messages, extra_body=extra or None, **kw)
        msg, u = r.choices[0].message, r.usage
        details = getattr(u, "prompt_tokens_details", None)
        usage = {"prompt_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens,
                 "cached_tokens": getattr(details, "cached_tokens", 0) or 0}
        lp = r.choices[0].logprobs
        if lp and lp.content:
            usage["top_logprobs"] = [(t.token, t.logprob) for t in lp.content[0].top_logprobs]
        reply = {"content": msg.content or "", "reasoning_content": getattr(msg, "reasoning_content", None) or ""}
        return reply, usage

    return query
