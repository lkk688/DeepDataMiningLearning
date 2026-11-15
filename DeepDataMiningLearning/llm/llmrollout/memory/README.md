# memory: long-horizon memory, designed with the inference server

A memory layer that does not depend on the harness: mimoagent uses it (`adapters/mimoagent.py`), and so do CL-Bench
(`adapters/clbench.py`) and both harnesses on tallybench's benchmarks (`adapters/tallybench.py`). It follows two sets
of measurements on Flash-Next / SGLang (2026-11-08, `llmrollout` experiments `flashnext_policy`,
`flashnext_notes_obj_smoke`, value map) and the routing idea of [Routed Continual Learning](https://arxiv.org/abs/2610.38796).

## What the measurements say

| Finding | Number | Design consequence |
|---|---|---|
| Writing memory from the live conversation is almost free | side calls on the cached prefix: 87-99% of the prompt from cache, ~370 tokens decoded per note, 0.6% of all tokens | memory is written by side calls (`sidecall.py`), never by re-reading a trajectory cold |
| Solution memory anchors retries | 78 problems: later attempts with notes 12% solved, without 41%; objective notes (tried + checked facts) still 12% | no prompt writes approaches or verdicts (`prompts.py`); an instance never sees its own earlier attempts (`manager.py`, `same_instance="exclude"`) |
| Self-assessment runs against the outcome | AUC 0.35 within problem for "chance of solving from here"; stuck states rated highest (0.64) and solve least (0.27) | the model is asked descriptive questions only (phase, what could transfer), never how well it is going |
| Phases are recognized | start 100% "exploring", after the first test 93% "implementing" | phase classification (`prompts.PHASE_PROMPT`) can trigger memory writes |
| Compacting too early hurts | summaries from 14K context: 2/8 solved; from 48K: 5/8 | compaction waits for a long context |
| Facts alone carry no observations | CL-Bench blind_spectrum_monitoring (2026-11-10, 3 runs): routed to `facts`, run reward 19.8 = the stateless baseline (75 of 90 scans scored identically); CL-Bench's ICL 51.1. cohort_studies: 1.96 below ICL | a `state` system keeps the environment's observations, rewritten each episode; the router is told that tasks which carry knowledge forward need observations |
| Re-rendered ICL misses the prefix cache | CL-Bench ICL on spectrum: 2.38M input tokens per run, 4% from cache; the server keeps a Mamba state only at the end of a prefill, and a memory blob that grows inside the system message branches every request mid-prefix | icl comes as conversation turns before the episode, append-only, evicted in chunks (`ICLHistory.context`) |

## Pieces

| File | What it holds |
|---|---|
| `sidecall.py` | `SideCaller`: `ask` (a short answer) and `classify` (one token, label probabilities) on a live conversation, no thinking, never raising; `openai_query` for any OpenAI-compatible endpoint |
| `prompts.py` | facts, state, progress, truncation summary, phase, router prompts |
| `systems.py` | `MemorySystem` with `read` / `context` / `update`; `icl` (verbatim episodes, as append-only turns), `state` (the environment's current observed state, rewritten by side call), `facts` (static environment facts by side call), `progress` (one long task's checked progress) |
| `router.py` | `Router`: one call per instance picks a cluster or creates one with a system (Routed CL) |
| `manager.py` | `MemoryManager`: clusters, routing, the same-instance rule, memory once at episode start (`begin` text, `begin_context` text + turns) |
| `hints.py` | `KVHints`: episode, branch point, tool wait, end of episode, shared memory cluster, sent in `custom_params`; `sglang_patch` (`SGLANG_EPISODE_KV_HINTS`) reads episode, tool wait, final and release, the harness sends them with `patch.episode_hints` |
| `adapters/` | `mimoagent.py`: side calls through a mimoagent agent's own client; `clbench.py`: the memory module as a Continual Learning Bench system (`tools/clbench_install.sh` installs its shim); `tallybench.py`: memory for tallybench's benchmarks under batchagent or mimoagent (workload `tbagent`), as the task's goal prefix, written back from each rollout's trajectory |

## Use

```python
from llmrollout.memory import MemoryManager, Router, SYSTEMS, EpisodeRecord, SideCaller, openai_query
query = openai_query(openai.OpenAI(base_url=URL, api_key="none"), MODEL)
mem = MemoryManager(router=Router(query, SYSTEMS))                # router=None: one cluster of `default_system`
context = mem.begin(instance_id, task)                            # put in the episode's first message ('' = none)
...                                                               # the episode runs; side = SideCaller(query, its kwargs)
mem.end(EpisodeRecord(instance_id, task, messages, final, feedback, side))
```

Offline check: `python -m llmrollout.memory.selftest`.

## With the inference server

- Memory text enters once, at the start of an episode, and the episode stays append-only: its prefix stays cacheable.
- On a hybrid model the cache serves a request only up to a point where a Mamba state was kept: the end of an earlier
  prefill (or a branch point seen before). So `icl` puts earlier episodes before the episode as turns and only appends:
  each request extends the previous one. Past its budget it drops the oldest episodes in one chunk (down to
  `evict_to`, half the budget), so the prefix changes once per chunk, not once per episode.
- Episodes routed to one cluster start from the same memory text; sent to the same server (`KVHints.cluster`) they share
  its prefill, and a Mamba checkpoint at the end of that text serves every one of them.
- Writes are side calls at the end of an episode or at a phase boundary: the prefix is still cached, only the request is
  prefilled.
