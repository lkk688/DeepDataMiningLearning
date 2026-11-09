"""Memory systems: what a cluster keeps from finished episodes and what it shows the next one.

Each system has read(task, exclude) -> text for the start of an episode and update(record) after one. Entries remember
the instance they came from, so a retry of the same instance can be shown nothing from its own earlier attempts
(MemoryManager same_instance="exclude"; README.md has the measurement behind that default).

  icl       ICLHistory: the visible episodes themselves (task, final answer, feedback), newest kept within a token budget.
            Routed CL's strongest single system on related streams; it carries solutions, so transfers_solutions=True.
  facts     FactMemory: environment facts written by a side call on the finished episode (prompts.FACTS_PROMPT), no
            approaches or verdicts; append-only, duplicates dropped.
  progress  ProgressLog: progress of one long task (prompts.PROGRESS_PROMPT), for resuming it after compaction or
            interruption; append-only.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from . import prompts
from .sidecall import SideCaller


def est_tokens(text: str) -> int:
    return len(text) // 4 + 1


@dataclass
class EpisodeRecord:
    """A finished (or paused) episode as the memory sees it: only what the agent saw, never hidden rewards."""
    instance_id: str
    task: str
    messages: list = field(default_factory=list)
    final: str = ""                      # the episode's answer or last action, as visible text
    feedback: str = ""                   # visible feedback the environment gave, if any
    side: SideCaller | None = None       # side calls on the episode's own conversation (cached prefix)


@dataclass
class Entry:
    instance_id: str
    text: str


class MemorySystem(ABC):
    name = ""
    description = ""                     # what the router reads to choose a system
    transfers_solutions = False          # entries may hold answers or approaches

    def __init__(self):
        self.entries: list[Entry] = []

    @abstractmethod
    def update(self, record: EpisodeRecord) -> None: ...

    @abstractmethod
    def render(self, entries: list[Entry]) -> str: ...

    def read(self, task: str, exclude: str | None = None) -> str:
        shown = [e for e in self.entries if exclude is None or e.instance_id != exclude]
        return self.render(shown) if shown else ""


class ICLHistory(MemorySystem):
    name = "icl"
    description = ("Verbatim earlier episodes in order (task, final answer, feedback), newest kept within a token budget. "
                   "Choose when related tasks continue the same environment and exact earlier facts or outcomes help.")
    transfers_solutions = True

    def __init__(self, max_tokens: int = 24000):
        super().__init__()
        self.max_tokens = max_tokens

    def update(self, record):
        parts = [f"Task: {record.task}", f"Answer: {record.final}"] + ([f"Feedback: {record.feedback}"] if record.feedback else [])
        self.entries.append(Entry(record.instance_id, "\n".join(parts)))

    def render(self, entries):
        kept, used = [], 0
        for e in reversed(entries):                  # newest first, until the budget is spent
            if used + est_tokens(e.text) > self.max_tokens:
                break
            kept.append(e); used += est_tokens(e.text)
        body = "\n\n".join(f"Episode {i + 1}:\n{e.text}" for i, e in enumerate(reversed(kept)))
        return f"Earlier episodes on related tasks, oldest first:\n\n{body}"


class _SideWritten(MemorySystem):
    """A system whose entries a side call writes on the finished episode's own conversation."""
    prompt, tag, max_lines = "", "", 12

    def update(self, record):
        if record.side is None:
            return
        res = record.side.ask(record.messages, self.prompt, tag=self.tag, max_tokens=1024)
        seen = {e.text for e in self.entries}
        for line in res.text.splitlines():
            line = line.strip().lstrip("-*0123456789. ").strip()
            if line and line not in seen:
                self.entries.append(Entry(record.instance_id, line)); seen.add(line)


class FactMemory(_SideWritten):
    name = "facts"
    description = ("Facts about the environment established in earlier episodes (interfaces, formats, schemas, "
                   "conventions), no approaches or verdicts. Choose when related tasks share an environment whose facts "
                   "take effort to rediscover.")
    prompt, tag = prompts.FACTS_PROMPT, "facts"

    def render(self, entries):
        return ("Facts about this environment established in earlier episodes (re-check before relying on them):\n"
                + "\n".join(f"- {e.text}" for e in entries[-60:]))


class ProgressLog(_SideWritten):
    name = "progress"
    description = "Progress of one long task: steps completed and checked, files written. Choose to resume a task."
    prompt, tag = prompts.PROGRESS_PROMPT, "progress"

    def render(self, entries):
        return "Progress recorded so far (completed and checked):\n" + "\n".join(f"- {e.text}" for e in entries)


SYSTEMS = {cls.name: cls for cls in (ICLHistory, FactMemory, ProgressLog)}
