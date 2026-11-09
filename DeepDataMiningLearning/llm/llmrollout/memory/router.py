"""Routing an instance to a memory cluster (Routed CL, Philip et al., arXiv 2610.38796): one call before the instance
reads the task, the memory systems' descriptions and the existing clusters' descriptions, and reuses a cluster or
creates one with a chosen system. Only descriptive judgments are asked of the model: what the task is and what could
transfer. It is never asked how well an attempt went (README.md: that self-assessment ran against the real outcome).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import prompts


@dataclass
class Decision:
    kind: str                 # existing | new
    cluster_id: str = ""
    system: str = ""
    description: str = ""
    raw: str = ""


def parse(text: str, cluster_ids: set, systems: set, default_system: str) -> Decision:
    """The router's JSON reply; anything unusable becomes a new cluster with the default system."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    if d.get("kind") == "existing" and d.get("cluster_id") in cluster_ids:
        return Decision("existing", cluster_id=d["cluster_id"], raw=text)
    system = d.get("system") if d.get("system") in systems else default_system
    return Decision("new", system=system, description=str(d.get("description") or "")[:300], raw=text)


class Router:
    """route(task, clusters) with an OpenAI-style query function (sidecall.openai_query); no tools, small prompt."""

    def __init__(self, query, systems: dict, default_system: str = "facts", max_tokens: int = 2048):
        self.query, self.systems, self.default, self.max_tokens = query, systems, default_system, max_tokens

    def route(self, task: str, clusters: list) -> Decision:
        user = json.dumps({
            "systems": [{"name": n, "description": c.description} for n, c in self.systems.items()],
            "clusters": [{"id": c.id, "system": c.system.name, "description": c.description, "episodes": c.count}
                         for c in clusters],
            "task": task[:6000]}, ensure_ascii=False)
        try:
            reply, _ = self.query([{"role": "system", "content": prompts.ROUTER_SYSTEM},
                                   {"role": "user", "content": user}], max_tokens=self.max_tokens)
            text = reply.get("content") or ""
        except Exception as e:  # noqa: BLE001 - an unreachable router falls back to a new default cluster
            text = f"router error: {e}"
        return parse(text, {c.id for c in clusters}, set(self.systems), self.default)
