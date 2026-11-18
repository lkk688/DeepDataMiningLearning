"""Offline checks of the memory module with a fake model (no server):  python -m llmrollout.memory.selftest"""
from __future__ import annotations

import json

from . import EpisodeRecord, KVHints, MemoryManager, Router, SideCaller, prompts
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
    # icl as turns: the brief once in the text and cut from the queries; the next context extends the last one
    c3 = m4.begin_context("h9", "t")
    assert c3.strip == brief and c3.text.count("rules of the game") == 20 and c3.turns[0]["content"] == "hand 0: flop"
    live = [{"role": "system", "content": c3.text}] + c3.turns + [{"role": "user", "content": "hand 3: flop"},
                                                                    {"role": "assistant", "content": "fold"}]
    m4.end(EpisodeRecord("h3", "t", messages=live, start=1 + len(c3.turns)))
    c4 = m4.begin_context("h10", "t")
    assert c4.text == c3.text and c4.turns[:len(c3.turns)] == c3.turns and c4.turns[-2]["content"] == "hand 3: flop"
    # past the budget the oldest episodes go in one chunk, then the prefix holds again
    m6 = MemoryManager(default_system="icl", system_kwargs={"icl": {"max_tokens": 100}})
    firsts = []
    for i in range(12):
        m6.end(EpisodeRecord(f"e{i}", "t", messages=[{"role": "user", "content": f"query {i} " + "x" * 80},
                                                     {"role": "assistant", "content": f"answer {i}"}]))
        m6.begin_context(f"n{i}", "t")
        firsts.append(m6.clusters[0].system.first)
    assert firsts == sorted(firsts) and len(set(firsts)) < len(firsts) // 2 and max(firsts) > 0
    # icl without answers: each episode's final answer is replaced by a note, its observations kept
    m9 = MemoryManager(default_system="icl", system_kwargs={"icl": {"answers": False}})
    m9.end(EpisodeRecord("c1", "t", messages=[{"role": "user", "content": "study 1"}, {"role": "assistant", "content": "query db"},
                                              {"role": "user", "content": "rows: 12"}, {"role": "assistant", "content": "S12=0.91"},
                                              {"role": "user", "content": "FEEDBACK: submitted"}]))
    c9 = m9.begin_context("c2", "t")
    assert [t["content"] for t in c9.turns][:3] == ["study 1", "query db", "rows: 12"]
    assert "S12=0.91" not in str(c9.turns) and c9.turns[3]["content"] == prompts.ANSWER_OMITTED

    # state: rewritten after every episode, the newest shown, never an instance's own; a failed write keeps the last
    m7 = MemoryManager(default_system="state")
    m7.end(EpisodeRecord("s1", "scan 1", side=SideCaller(fake_query(["tx 30.5 MHz seen 1x"]))))
    m7.end(EpisodeRecord("s2", "scan 2", side=SideCaller(fake_query(["tx 30.5 MHz seen 2x; tx 80 MHz seen 1x"]))))
    m7.end(EpisodeRecord("s3", "scan 3", side=SideCaller(fake_query([""]))))
    assert "seen 2x" in m7.begin("s4", "scan 4") and "seen 1x" in m7.begin("s2", "scan 2")
    # state, answers=False: a line stating an answer is dropped, the answer format a task asks for is kept
    m7b = MemoryManager(default_system="state", system_kwargs={"state": {"answers": False}})
    m7b.end(EpisodeRecord("s1", "q1", final="DE genes counted.\n\nANSWER: Dentate_gyrus", side=SideCaller(fake_query([
        "- counts: 5828 genes\n- ANSWER: 49.7\n"
        "TASK: q1 - how many? ANSWER: 268\n- final answer: 0.0002\n- ends with `ANSWER: <value>`; that `ANSWER:` line\n"
        "- the literal ANSWER: line is required; call it with `ANSWER: ...`\n"
        "- " + "x" * 300 + ". DESeq2 found 4328 at padj<0.05. Submitted ANSWER: 247; the fit took 40 s.\n"
        "- tissue with most DE genes -> dentate gyrus, delivered via finish_task\n- dentate gyrus has 18 samples\n"
        "- Answer delivered: 0.043\n**Answer computed: 3268**\n- ANSWERED: p = 0.274\n- padj 0.0014 -> ANSWER 0.0015\n"
        "- Answer to bix-42-q2 question: right-skewed\n- Answer format: one line; ANSWER LINE REQUIRED"]))))
    s = m7b.begin("s2", "q2")
    assert "5828 genes" in s and "<value>" in s and "`ANSWER:` line" in s and "literal ANSWER: line" in s
    assert "4328" in s and "40 s" in s and "has 18 samples" in s and "Answer format" in s
    assert not any(x in s for x in ("49.7", "268", "0.0002", "247", "most DE genes", "0.043", "0.274", "0.0015", "skewed"))
    # facts: near-duplicates (same words, a different source note) are dropped too
    m8 = MemoryManager(default_system="facts")
    m8.end(EpisodeRecord("f1", "t", side=SideCaller(fake_query(["- The band spans 0.0 to 168.0 MHz. (Observed in scan 1)"]))))
    m8.end(EpisodeRecord("f2", "t", side=SideCaller(fake_query(["- The band spans 0.0 to 168.0 MHz (scan metadata)"]))))
    assert len(m8.clusters[0].system.entries) == 1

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
    assert KVHints(episode="e1", n_branches=3, send=True).extra_body() == {
        "custom_params": {"llmrollout_hints": {"episode": "e1", "n_branches": 3}}}
    print("memory: ok")


if __name__ == "__main__":
    main()
