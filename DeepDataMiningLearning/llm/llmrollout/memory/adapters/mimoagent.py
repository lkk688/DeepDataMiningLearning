"""mimoagent: side calls through the agent's own model client and request settings (the same rendering as its next
turn, so the cached prefix serves the prompt), with token counts from the client's token_stats. The side call's tokens
land in the agent's counters, so they count against its output budget like any turn."""
from __future__ import annotations

from ..sidecall import SideCaller


def side_caller(agent, max_tokens: int = 4096, think: bool = False) -> SideCaller:
    def query(messages, **kw):
        st = getattr(agent.model, "token_stats", None)
        snap = (lambda: (st.input_tokens, st.output_tokens, st.cache_read_tokens)) if st else (lambda: (0, 0, 0))
        b = snap()
        reply = agent.model.query(messages, **kw)
        a = snap()
        return reply, {"prompt_tokens": a[0] - b[0], "output_tokens": a[1] - b[1], "cached_tokens": a[2] - b[2]}

    return SideCaller(query, agent.get_model_query_kwargs(), max_tokens=max_tokens, think=think)
