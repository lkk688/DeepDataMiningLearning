"""The memory module's fixed prompts. Task-specific wording (an answer file, a grader) belongs to the harness adapter.

Two kinds of memory, and the rule between them (README.md):
  progress memory  what was done and checked: steps finished, files written, facts about the environment established by
                   running something. It keeps a long task from redoing work after compaction, and lets later
                   instances of a related task skip rediscovery.
  solution memory  approaches tried and why they failed, verdicts. Handed to a retry of the same problem it anchors the
                   retry on the failed approach (78 competitive-programming problems: 12% of later attempts solved with
                   notes, 41% without), so it is never written by these prompts.
"""

# After an episode: environment facts that transfer to related episodes (FactMemory)
FACTS_PROMPT = ("This episode is over. Later episodes on related tasks will see only the facts you write now. List facts "
                "about the environment that you established by running something or that the task states explicitly: "
                "interfaces, formats, schemas, conventions, tools and how they behave. One fact per line, each with how "
                "you know it, at most 12 lines. Do not describe your approach, your answer, whether it worked, or advice.")

# After an episode on an environment that later episodes keep observing: its current state (StateMemory). Observations
# and estimates of the environment, not approaches or verdicts, so it is progress memory in the sense above.
STATE_PROMPT = ("This episode is over. The next episode on this environment will see only the state you write now, in "
                "place of the state shown at the start of this one. Write the current state of the environment: "
                "everything established so far, from that earlier state and from this episode's inputs, observations "
                "and feedback, merged into one record. Keep observations and estimates with their evidence (values, how "
                "many times seen, when last seen), and keep entries not observed this time unless the evidence says they "
                "are gone. Group related entries, at most 60 lines. Do not describe your approach or give advice.")

# Added to STATE_PROMPT when the environment never scores answers (StateMemory answers=False). Measured (tallybench
# nonv50, 2026-11-15): the state written after a task kept "ANSWER GIVEN: 4" and "Task verdict: answered - ANSWER: 32.6",
# and the next task on related data was shown them as established results.
STATE_NO_ANSWERS = (" Leave out the final answer this episode gave and any verdict on it: nobody has checked it, and later "
                    "episodes ask different questions.")

# In place of an earlier episode's final answer when the environment never scores answers (ICLHistory answers=False).
# Measured (CL-Bench cohort_studies, 2026-11-11): one run's first estimates were far off, and each later study, seeing
# them verbatim, reused them as "well-calibrated"; that run lost 4.5 bits against about 0 for the others.
ANSWER_OMITTED = ("(The final answer of this episode is not shown. The environment did not say whether it was right, so "
                  "rely on the observations above, not on earlier answers.)")

# During a long task, at a phase boundary or before compaction: progress so far (ProgressLog)
PROGRESS_PROMPT = ("Pause and record progress, without continuing the task. List what has been completed and checked so "
                   "far: steps done, files written and what they hold, checks that passed and how they were run. One item "
                   "per line, at most 10 lines. Mark an item done only if a check confirmed it; leave out plans, guesses "
                   "and judgments of the approach.")

# A turn cut off at the length limit, once the context is long (harness trunc_summary)
TRUNC_SUMMARY_PROMPT = ("Your previous response was cut off at the length limit. Summarize the reasoning of that response "
                        "for yourself, at most 300 words: the key observations and facts you established, the approach "
                        "you are converging on, and what remains to check or decide. It will replace that response in "
                        "the conversation. Write the summary as your reply.")

# Descriptive phase classification (one token). Measured: phases are recognized reliably (start 100% A, after the first
# test 93% B); asking how well the attempt is going is not (anti-correlated with the real outcome), so no such prompt here.
PHASE_PROMPT = ("Pause and assess, without continuing the task: which best describes where you are now? Answer with a "
                "single letter and nothing else.\n"
                "A: still understanding the problem or exploring ideas\n"
                "B: implementing or testing an approach\n"
                "C: a part of the task is complete and checked, and more remains\n"
                "D: the whole task is complete and checked")
PHASE_LABELS = ["A", "B", "C", "D"]

# Routed continual learning (Philip et al., arXiv 2610.38796): one call before an instance picks a memory system and a
# cluster from the task text, the systems' descriptions and the clusters' descriptions only.
ROUTER_SYSTEM = ("You route tasks among memory systems. Each existing cluster owns one memory system and the state it "
                 "accumulated from earlier tasks. Use only the task, the cluster descriptions and the system "
                 "descriptions. Reuse a cluster only when its description says its state applies to the same scope "
                 "(same environment, codebase, database, opponent or domain) and is likely to help without conflict; "
                 "otherwise create a new cluster, choosing the system whose description best matches what could transfer, "
                 "and describe the scope of future tasks it should serve. Decide what the next tasks need from earlier "
                 "ones: when the task says to carry or transfer knowledge across tasks, or later tasks observe the same "
                 "environment, they need its observations, and a system that keeps only facts about interfaces and "
                 "formats cannot carry them.\n"
                 "Reply with one JSON object and nothing else, either\n"
                 '{"kind": "existing", "cluster_id": "<id>"}\n'
                 'or {"kind": "new", "system": "<system name>", "description": "<scope of future tasks>"}')
