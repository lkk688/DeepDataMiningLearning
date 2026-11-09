"""What a harness knows and the inference server does not: which requests belong to one episode, where an episode will
branch, when it will be back from a tool, which episodes share a memory prefix. Sent as one field outside the
messages (no model-input tokens, the prompt is unchanged), the server can pin, checkpoint and release instead of
guessing; until the server reads it (sglang_patch), clients leave it out (KVHints.send = False).

  episode        all requests of one episode
  parent, fork_at_tokens, n_branches
                 this episode branches from `parent` at that prefix length into n siblings: keep a Mamba checkpoint
                 exactly there and pin it until every sibling has been admitted
  tool_wait_s    the turn ended in a tool call expected to take about this long: retain the prefix that long (today a
                 fixed SGLANG_EPISODE_KV_TTL), and release at once when `final`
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
    cluster: str = ""
    send: bool = False

    def extra_body(self) -> dict:
        """{FIELD: {...}} for the request's extra_body, or {} while hints are not sent."""
        if not self.send:
            return {}
        return {FIELD: {k: v for k, v in asdict(self).items() if k != "send" and v not in ("", 0, 0.0, False)}}
