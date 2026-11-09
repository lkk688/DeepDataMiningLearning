"""Offline checks of the memory module with a fake model (no server):  python -m llmrollout.memory.selftest"""
from __future__ import annotations

import json

from . import EpisodeRecord, KVHints, MemoryManager, Router, SideCaller
from .router import parse
from .systems import SYSTEMS


def fake_query(replies):
    """A query function that returns the next reply text and records each request."""
    calls = []

    def query(messages, **kw):
        calls.append((messages, kw))
        text = replies.pop(0) if replies else ""
        usage = {"prompt_tokens": 100, "cached_tokens": 96, "output_tokens": len(text.split()),
                 "top_logprobs": [("B", -0.1), ("A", -2.5), (" C", -4.0)]}
        return {"content": text, "reasoning_content": ""}, usage

    query.calls = calls
    return query


def main():
    # side call: no-think prefix with continue_final_message, the conversation's own kwargs, usage recorded
    q = fake_query(["note one"])
    side = SideCaller(q, {"tools": ["t"], "temperature": 1.0})
    res = side.ask([{"role": "user", "content": "task"}], "write a note", tag="notes")
    msgs, kw = q.calls[0]
    assert res.text == "note one" and res.cached_tokens == 96 and side.log[0]["tag"] == "notes"
    assert msgs[-1] == {"role": "assistant", "content": "\n</think>\n\n"} and kw["continue_final_message"] is True
    assert kw["tools"] == ["t"] and kw["max_tokens"] == 4096
    c = side.classify([], "phase?", ["A", "B", "C", "D"])
    assert c.text == "B" and abs(sum(c.probs.values()) - 1.0) < 0.2
    # a failing query never raises
    bad = SideCaller(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    assert bad.ask([], "x").error.startswith("RuntimeError")

    # facts: side-written, duplicates dropped; an instance never sees its own earlier entries
    m = MemoryManager(default_system="facts")
    m.end(EpisodeRecord("p1", "task 1", side=SideCaller(fake_query(["- input has T test cases\n- output one line"]))))
    m.end(EpisodeRecord("p2", "task 2", side=SideCaller(fake_query(["- input has T test cases\n- n <= 1e5"]))))
    assert len(m.clusters) == 1 and [e.text for e in m.clusters[0].system.entries] == [
        "input has T test cases", "output one line", "n <= 1e5"]
    assert "output one line" not in m.begin("p1", "task 1") and "output one line" in m.begin("p3", "task 3")

    # icl: newest episodes within the budget
    m2 = MemoryManager(default_system="icl", system_kwargs={"icl": {"max_tokens": 30}})
    for i in range(5):
        m2.end(EpisodeRecord(f"q{i}", f"task {i}", final=f"answer {i}", feedback="ok"))
    text = m2.begin("q9", "task 9")
    assert "answer 4" in text and "answer 0" not in text
    # icl keeps the whole visible episode and shows a shared brief once
    m4 = MemoryManager(default_system="icl")
    brief = "=== Brief ===\n" + "rules of the game\n" * 20
    for i in range(3):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": f"{brief}hand {i}: flop"},
                {"role": "assistant", "content": "raise"}, {"role": "user", "content": f"FEEDBACK: won {i}"}]
        m4.end(EpisodeRecord(f"h{i}", "t", messages=msgs))
    t4 = m4.begin("h9", "t")
    assert t4.count("rules of the game") == 20 and "hand 2: flop" in t4 and "FEEDBACK: won 1" in t4

    # router: reuse, create, and fall back on garbage
    ids, systems = {"cluster-0001"}, set(SYSTEMS)
    assert parse('{"kind": "existing", "cluster_id": "cluster-0001"}', ids, systems, "facts").kind == "existing"
    d = parse('ok {"kind": "new", "system": "icl", "description": "poker vs Tom"}', ids, systems, "facts")
    assert (d.kind, d.system, d.description) == ("new", "icl", "poker vs Tom")
    assert parse("no json", ids, systems, "facts").system == "facts"
    rq = fake_query([json.dumps({"kind": "new", "system": "icl", "description": "db tasks"}),
                     json.dumps({"kind": "existing", "cluster_id": "cluster-0001"})])
    m3 = MemoryManager(router=Router(rq, SYSTEMS))
    m3.begin("a", "query the sales db")
    m3.begin("b", "another sales db question")
    m3.begin("a", "query the sales db")            # same instance: no second routing call
    assert len(m3.clusters) == 1 and m3.assignment == {"a": "cluster-0001", "b": "cluster-0001"} and len(rq.calls) == 2

    # hints stay out of requests until the server reads them
    assert KVHints(episode="e1").extra_body() == {}
    assert KVHints(episode="e1", n_branches=3, send=True).extra_body() == {"llmrollout_hints": {"episode": "e1", "n_branches": 3}}
    print("memory: ok")


if __name__ == "__main__":
    main()
