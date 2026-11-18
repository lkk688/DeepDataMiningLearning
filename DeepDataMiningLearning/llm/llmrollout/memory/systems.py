"""Memory systems: what a cluster keeps from finished episodes and what it shows the next one.

Each system has read(task, exclude) -> text for the start of an episode, context(task, exclude) -> Context (text for the
system message plus earlier turns to put before the episode's own), and update(record) after one. Entries remember the
instance they came from, so a retry of the same instance can be shown nothing from its own earlier attempts
(MemoryManager same_instance="exclude"; README.md has the measurement behind that default).

  icl       ICLHistory: the visible episodes themselves (every query, answer and feedback). context() gives them as
            conversation turns before the episode's own, append-only: the next request extends the last one, so a
            hybrid model's prefix cache (Mamba state kept only at the end of a prefill) serves it. Over the token budget
            it evicts the oldest episodes in one chunk, down to evict_to of the budget, so the prefix changes rarely.
            A beginning every episode's first query shares (a task brief) is shown once, in the system message.
            Routed CL's strongest single system on related streams; it carries solutions, so transfers_solutions=True.
            answers=False leaves each episode's final answer out (a note in its place), for environments that never
            say whether an answer was right: an earlier wrong answer, shown verbatim, is copied as if confirmed.
  state     StateMemory: the current state of one environment that later tasks keep observing (inventories,
            measurements, estimates with their evidence), rewritten by a side call after every episode
            (prompts.STATE_PROMPT); the newest version is shown. answers=False asks it to leave the episode's final
            answer out (prompts.STATE_NO_ANSWERS), as icl's answers=False does, and drops the lines that state an
            answer anyway (drop_answer_lines).
  facts     FactMemory: environment facts written by a side call on the finished episode (prompts.FACTS_PROMPT), no
            observations, approaches or verdicts; append-only, near-duplicates dropped.
  progress  ProgressLog: progress of one long task (prompts.PROGRESS_PROMPT), for resuming it after compaction or
            interruption; append-only.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from . import prompts
from .sidecall import SideCaller


def est_tokens(text: str) -> int:
    return len(text) // 4 + 1


# "ANSWER: 268", "- ANSWER: 49.7", "ANSWER GIVEN: 4", "**Answer computed: 268**", "ANSWERED: p = 0.274", "Answer to
# bix-42-q2 question: ...", "-> ANSWER 0.0014": a value right after the colon (or the arrow). The answer format a task
# asks for ("ends with `ANSWER: <value>`", "the literal ANSWER: line", "`ANSWER: ...`") has a placeholder, a quote,
# "line" or "..." there.
ANSWER_LINE = re.compile(
    r"(?i)(?:\b(?:final\s+)?answer(?:ed)?(?:\s+(?:given|submitted|reported|delivered|computed|established|found|used))?"
    r"(?:\s+to\s+[\w-]+(?:\s+question)?)?\s*(?:\([^)]{0,40}\))?\**\s*[:=]|(?:->|→)\s*answer\w*)\s*\**\s*"
    r"(?=[^\s<`'\"])(?!lines?\b|\.\.\.|…)")
# Other wordings ("answered **8.10e-194**", "[chosen answer, p≈0.387]") are caught by the episode's own answer appearing
# beside one of these words.
ANSWER_WORD = re.compile(r"(?i)\b(?:answer\w*|submit\w*|deliver\w*|report\w*|chosen|finish_task)\b")


def answer_of(final: str) -> str:
    """The value of the last "ANSWER: <value>" line of an episode's final text ('' when there is none)."""
    vals = re.findall(r"(?im)^\W*ANSWER\W*:\s*(.+?)[\s*`'\"]*$", final or "")
    return vals[-1] if vals else ""


def drop_answer_lines(text: str, answer: str = "", long: int = 300) -> str:
    """text without what states an answer: the line, or in a line over `long` chars only the sentence. A statement is
    ANSWER_LINE, or `answer` (the episode's own, answer_of) beside ANSWER_WORD. With STATE_NO_ANSWERS in the prompt, the
    states of tallybench nonv50's memory runs (2026-11-15..17) still held 209 ANSWER_LINE lines in 16K ("ANSWER GIVEN:
    2097", "Task finished via finish_task; final answer line was ...") and 77 in other wordings."""
    norm = lambda s: s.casefold().replace("_", " ")
    value = re.compile(r"(?<![\w.])" + re.escape(norm(answer)) + r"(?!\w)") if answer.strip() else None

    def states(s):
        return ANSWER_LINE.search(s) or (value and value.search(norm(s)) and ANSWER_WORD.search(s))
    out = []
    for line in text.splitlines():
        if not states(line):
            out.append(line)
        elif len(line) > long:
            out.append(" ".join(s for s in re.split(r"(?<=[.;])\s+", line) if not states(s)))
    return "\n".join(out)


def shared_prefix(texts: list, min_chars: int = 200) -> str:
    """The beginning all texts share, cut back to a line end; '' when shorter than min_chars."""
    if not texts:
        return ""
    p = texts[0]
    for t in texts[1:]:
        n = 0
        while n < min(len(p), len(t)) and p[n] == t[n]:
            n += 1
        p = p[:n]
    p = p[:p.rfind("\n") + 1] if "\n" in p else ""
    return p if len(p) >= min_chars else ""


@dataclass
class EpisodeRecord:
    """A finished (or paused) episode as the memory sees it: only what the agent saw, never hidden rewards."""
    instance_id: str
    task: str
    messages: list = field(default_factory=list)
    final: str = ""                      # the episode's answer or last action, as visible text
    feedback: str = ""                   # visible feedback the environment gave, if any
    side: SideCaller | None = None       # side calls on the episode's own conversation (cached prefix)
    start: int = 0                       # messages before this index came from memory (Context), not the episode


@dataclass
class Context:
    """What an episode starts with: text for its system message, earlier turns to put before its own, and a beginning
    to cut from its own user messages (shown once, in text)."""
    text: str = ""
    turns: list = field(default_factory=list)
    strip: str = ""


@dataclass
class Entry:
    instance_id: str
    text: str
    turns: list = field(default_factory=list)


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

    def context(self, task: str, exclude: str | None = None) -> Context:
        return Context(self.read(task, exclude))


class ICLHistory(MemorySystem):
    name = "icl"
    description = ("Verbatim earlier episodes in order (queries, answers, feedback), newest kept within a token budget. "
                   "Choose when related tasks continue the same environment and exact earlier inputs, answers or "
                   "outcomes help.")
    transfers_solutions = True

    def __init__(self, max_tokens: int = 24000, evict_to: float = 0.5, answers: bool = True):
        super().__init__()
        self.max_tokens, self.evict_to, self.answers = max_tokens, evict_to, answers
        self.first = 0                   # episodes before this one were evicted; it only moves forward
        self.brief = None                # what every first query begins with, fixed once two episodes exist

    def update(self, record):
        turns = [{"role": m["role"], "content": m.get("content") or ""}
                 for m in record.messages[record.start:] if m.get("role") in ("user", "assistant")]
        if not turns:                                # the whole visible episode, or its task, answer and feedback
            turns = [{"role": "user", "content": record.task}, {"role": "assistant", "content": record.final}] + (
                [{"role": "user", "content": f"FEEDBACK: {record.feedback}"}] if record.feedback else [])
        last = max((i for i, t in enumerate(turns) if t["role"] == "assistant"), default=None)
        if not self.answers and last is not None:
            turns[last] = {"role": "assistant", "content": prompts.ANSWER_OMITTED}
        self.entries.append(Entry(record.instance_id, self._as_text(turns), turns))
        if self.brief is None and len(self.entries) == 2:
            self.brief = shared_prefix([e.turns[0]["content"] for e in self.entries])

    def _strip(self, text: str) -> str:
        return text[len(self.brief):] if self.brief and text.startswith(self.brief) else text

    @staticmethod
    def _as_text(turns) -> str:
        return "\n".join(f"{'Answer' if t['role'] == 'assistant' else 'Query'}: {t['content']}" for t in turns)

    def _kept(self, exclude):
        """Episodes from self.first on. Past the budget the oldest go in one chunk, down to evict_to of it."""
        size = lambda e: sum(est_tokens(self._strip(t["content"])) for t in e.turns)
        total = est_tokens(self.brief or "") + sum(size(e) for e in self.entries[self.first:])
        if total > self.max_tokens:
            while self.first < len(self.entries) and total > self.evict_to * self.max_tokens:
                total -= size(self.entries[self.first])
                self.first += 1
        return [e for e in self.entries[self.first:] if exclude is None or e.instance_id != exclude]

    def _head(self, intro):
        return intro + (f"\nEvery episode's first query began with the text below, left out of the episodes:\n"
                        f"{self.brief}" if self.brief else "")

    def read(self, task, exclude=None):
        kept = self._kept(exclude)
        return self.render(kept) if kept else ""

    def render(self, entries):
        body = "\n\n".join(f"Episode {i + 1}:\n{self._as_text([dict(t, content=self._strip(t['content'])) for t in e.turns])}"
                           for i, e in enumerate(entries))
        return f"{self._head('Earlier episodes on related tasks, oldest first.')}\n\n{body}"

    def context(self, task, exclude=None):
        kept = self._kept(exclude)
        if not kept:
            return Context()
        turns = [{"role": t["role"], "content": self._strip(t["content"])} for e in kept for t in e.turns]
        return Context(self._head("Earlier episodes on related tasks come first as conversation turns, oldest first, "
                                  "then this episode."), turns, self.brief or "")


class StateMemory(MemorySystem):
    name = "state"
    description = ("The current state of one environment that later tasks keep observing: what has been observed so far "
                   "(inventories, measurements, estimates, each with its evidence), rewritten after every episode to "
                   "fold in that episode's observations and feedback. Choose when a sequence of tasks observes the same "
                   "environment and what was observed in one task must be carried forward to the next.")

    def __init__(self, answers: bool = True):
        super().__init__()
        self.answers = answers

    def update(self, record):
        if record.side is None:
            return
        prompt = prompts.STATE_PROMPT + ("" if self.answers else prompts.STATE_NO_ANSWERS)
        res = record.side.ask(record.messages, prompt, tag="state", max_tokens=3072)
        text = res.text if self.answers else drop_answer_lines(res.text, answer_of(record.final))
        if text.strip():                             # a failed write keeps the previous state
            self.entries.append(Entry(record.instance_id, text.strip()))

    def read(self, task, exclude=None):
        e = next((e for e in reversed(self.entries) if exclude is None or e.instance_id != exclude), None)
        return self.render([e]) if e else ""

    def render(self, entries):
        return ("State of this environment as observed in earlier episodes (each entry with its evidence; update it "
                "with what you observe now):\n" + entries[-1].text)


def _words(line: str) -> set:
    return set(re.findall(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*", re.sub(r"\([^)]*\)\s*$", "", line.lower())))   # drop "(observed in ...)"


class _SideWritten(MemorySystem):
    """A system whose entries a side call writes on the finished episode's own conversation."""
    prompt, tag, max_lines, near = "", "", 12, 0.7

    def update(self, record):
        if record.side is None:
            return
        res = record.side.ask(record.messages, self.prompt, tag=self.tag, max_tokens=1024)
        seen = [_words(e.text) for e in self.entries]
        for line in res.text.splitlines():
            line = line.strip().lstrip("-*0123456789. ").strip()
            w = _words(line)
            if line and w and not any(len(w & s) / len(w | s) >= self.near for s in seen):   # near-duplicates too
                self.entries.append(Entry(record.instance_id, line)); seen.append(w)


class FactMemory(_SideWritten):
    name = "facts"
    description = ("Static facts about the environment's interfaces, formats, schemas, tools and conventions, never "
                   "observations, measurements or estimates. Choose when related tasks share tools or data formats whose "
                   "details take effort to rediscover, and nothing observed in one task is needed by the next.")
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


SYSTEMS = {cls.name: cls for cls in (ICLHistory, StateMemory, FactMemory, ProgressLog)}
