"""tallybench's agentic benchmarks (workload tbagent): the memory module for either harness that agentic_eval runs,
batchagent or mimoagent, without changing either. Memory text enters as the task's goal prefix (agentic_eval
--goal-prefix-map, which both harnesses read from the same task, and which run_meta records with its sha256), so it is
the first thing after the harness's system prompt and the episode stays append-only. Episodes of one cluster begin with
the same system prompt and memory text, which the server's prefix cache shares.

    mem = TBMemory(url, model, router=True, group=r"-q\\d+$")  # group: task id minus this pattern = one dataset
    prefix = mem.prefix(task_id, goal)                     # '' until a cluster has entries
    ... agentic_eval --only task_id -k K --goal-prefix-map {task_id: prefix} ...
    mem.finish(task_id, goal, prefix, session_dirs)        # one EpisodeRecord per rollout

A rollout is read back from its session's rl_trajectory.jsonl (both harnesses write BatchAgent's trajectory.v2 names).
The messages are flattened to plain chat for side calls (BatchAgent returns tool output as user messages and keeps tool
calls in its own string form). For icl the memory prefix is cut from the goal so earlier episodes never nest; the other
systems see it, since state is rewritten from the state the episode began with. No feedback reaches the memory: the
judge's verdict is hidden from the agent, so memory holds only what the agent saw, and with answers=False neither icl nor
state keeps the answer an earlier task gave.

`group` (a regex) makes tasks whose ids differ only in the matched suffix (BixBench's questions on one capsule, bix-10-q3
and bix-10-q7) share one cluster, instead of the router joining tasks by their question text: routed that way on nonv50
(2026-11-15), 6 of 22 clusters mixed datasets, and a task could start from another dataset's numbers.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from ..manager import MemoryManager
from ..router import Router
from ..sidecall import SideCaller, openai_query
from ..systems import SYSTEMS, EpisodeRecord

HEADER = "## Notes from earlier tasks\n(Written from earlier, different tasks. Use what applies; verify before relying on it.)\n\n"


def _text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def flatten(messages: list) -> list:
    """Plain chat (system / user / assistant text) from a trajectory's messages: tool calls become text lines, other
    keys are dropped, consecutive same-role messages are joined."""
    out = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        text = _text(m.get("content") or "")
        calls = m.get("tool_calls")
        if isinstance(calls, str):
            try:
                calls = json.loads(calls)
            except json.JSONDecodeError:
                calls = []
        for c in calls or []:
            f = c.get("function", c)
            text += f"\n[tool call] {f.get('name', '?')}({_text(f.get('arguments', ''))[:2000]})"
        role = "user" if role == "tool" else role
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + text
        else:
            out.append({"role": role, "content": text})
    return out


def read_rollout(session_dir: Path) -> tuple[list, str]:
    """(messages, final answer) of one rollout session; ([], '') when it left no trajectory."""
    f = Path(session_dir) / "rl_trajectory.jsonl"
    if not f.exists():
        return [], ""
    d = json.loads(f.read_text().splitlines()[0])
    fin = Path(session_dir) / "final.txt"
    return d.get("messages") or [], fin.read_text() if fin.exists() else ""


class TBMemory:
    def __init__(self, base_url: str, model: str, router: bool = True, default_system: str = "facts",
                 same_instance: str = "exclude", icl_max_tokens: int = 24000, icl_answers: bool = False,
                 side_max_tokens: int = 2048, group: str = ""):
        import openai
        self.query = openai_query(openai.OpenAI(base_url=base_url, api_key="none"), model)
        self.mem = MemoryManager(router=Router(self.query, SYSTEMS, default_system) if router else None,
                                 default_system=default_system, same_instance=same_instance,
                                 system_kwargs={"icl": {"max_tokens": icl_max_tokens, "answers": icl_answers},
                                                "state": {"answers": icl_answers}})
        self.side_max_tokens, self.side_calls, self.group = side_max_tokens, [], group
        self.lock = threading.Lock()              # tasks run in parallel; the memory is updated one at a time

    def group_of(self, task_id: str) -> str | None:
        return re.sub(self.group, "", task_id) if self.group else None

    def prefix(self, task_id: str, goal: str) -> str:
        with self.lock:
            text = self.mem.begin(task_id, goal, self.group_of(task_id))
        return HEADER + text.strip() + "\n\n---\n\n" if text.strip() else ""

    def finish(self, task_id: str, goal: str, prefix: str, session_dirs: list) -> int:
        """Update the task's cluster with each rollout that left a trajectory; returns how many did."""
        done = 0
        with self.lock:
            icl = self.mem.cluster_of(task_id, goal).system.name == "icl"
        for sess in session_dirs:
            messages, final = read_rollout(sess)
            if not messages:
                continue
            chat = flatten(messages)
            if prefix and icl:
                for m in chat:
                    if m["role"] == "user" and prefix in m["content"]:
                        m["content"] = m["content"].replace(prefix, "", 1)
                        break
            with self.lock:
                side = SideCaller(self.query, {}, max_tokens=self.side_max_tokens)
                self.mem.end(EpisodeRecord(task_id, goal, chat, final, "", side))
                self.side_calls += side.log
            done += 1
        return done

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"clusters": self.mem.snapshot(), "log": self.mem.log,
                                          "side_calls": self.side_calls}, ensure_ascii=False, indent=1))
