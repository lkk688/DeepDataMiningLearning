"""What a harness knows and the inference server does not: which requests belong to one episode, where an episode will
branch, when it will be back from a tool, which episodes share a memory prefix. Sent as one field outside the
messages (custom_params["llmrollout_hints"]: no model-input tokens, the prompt is unchanged), the server can pin,
checkpoint and release instead of guessing. sglang_patch (SGLANG_EPISODE_KV_HINTS) reads episode, tool_wait_s, final
and release; the branch and cluster fields are not read yet. Clients leave it out unless KVHints.send.

  episode        all requests of one episode
  parent, fork_at_tokens, n_branches
                 this episode branches from `parent` at that prefix length into n siblings: keep a Mamba checkpoint
                 exactly there and pin it until every sibling has been admitted
  tool_wait_s    the episode is expected back this many seconds after this request ends: retain its prefix that long
                 (instead of the fixed SGLANG_EPISODE_KV_TTL); 0 = unknown, the fixed TTL
  final          no request of this episode follows: do not retain
  release        give back this episode's retained prefix (an otherwise empty request at the episode's end)
  cluster        episodes that start from the same memory text (manager.MemoryManager): route them to the same server
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

FIELD = "llmrollout_hints"


@dataclass
class KVHints:
    episode: str = ""
    parent: str = ""
    fork_at_tokens: int = 0
    n_branches: int = 0
    tool_wait_s: float = 0.0
    final: bool = False
    release: bool = False
    cluster: str = ""
    send: bool = False

    def extra_body(self) -> dict:
        """{"custom_params": {FIELD: {...}}} for the request's extra_body, or {} while hints are not sent. SGLang
        passes custom_params through to the scheduler's request (sampling_params.custom_params)."""
        if not self.send:
            return {}
        return {"custom_params": {FIELD: {k: v for k, v in asdict(self).items()
                                          if k != "send" and v not in ("", 0, 0.0, False)}}}
