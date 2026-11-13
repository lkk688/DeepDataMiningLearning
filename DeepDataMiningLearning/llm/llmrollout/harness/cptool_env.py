"""Tool-enabled competitive-programming environment for mimoagent (`dataset_type: cptool`), plus a budget agent.

The agent works in a persistent sandbox (agentrl/py-judge:0: python 3.12, g++; --network none) with the harness's
tools (bash, read, write, edit, grep, glob). It sees /work/problem.md and, where the problem set has public tests
(LiveCodeBench), /work/examples/ with a runner /work/run_examples.py. It must leave its answer in /work/solution.py.
Hidden tests never enter the sandbox: after the agent stops, the file is copied out and graded on the host by the
run's grader (../graders: cp_stdio by default, LCB testing_util in per-test mode, the validated grader) against every
test of the problem. The grader is configuration ($LLMROLLOUT_GRADER, or the row's `grader` field).

Scoring contract (unit-tested by lib/cp/cptool_check.py before any measurement):
  reward = 1 iff /work/solution.py exists, is non-empty and passes every hidden test, else 0
  extra: frac (tests passed), no_file, size, solution_sha1, last_message_has_code (diagnosis only)
  the answer is only the file: code in the final message is not graded (recorded as last_message_has_code)
NeMo statements carry examples as free text (only 36 of 100 first examples match the first test exactly), so NeMo
problems get no example files; the agent writes its own checks.

Budget agent (`agent.type: budget-mimocode`): mimocode-agent that stops (LimitsExceeded) once the run's cumulative
output tokens reach `output_token_budget` (default 98,304 = P1's 3 rounds x 32,768), so tools-on and tools-off
runs can be compared at the same generation budget. A turn cut off at max_tokens (no tool call) does not end the run
as it would in the base loop: the agent is told it was cut off and continues while budget remains (smoke test
2026-10-08: 2 of 5 rollouts had ended after one 32k turn without ever writing the file).
"""
import hashlib
import importlib.util
import json
import os
import re
import shlex
import sys
import tempfile
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load_graders():
    """../graders as the package `graders`, without putting the whole llmrollout folder on sys.path."""
    if "graders" not in sys.modules:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graders")
        spec = importlib.util.spec_from_file_location("graders", os.path.join(d, "__init__.py"),
                                                      submodule_search_locations=[d])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["graders"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["graders"]


graders = _load_graders()
import cp_stdio  # noqa: E402  (graders/ is on sys.path now: problem data and extract_code)


def _load_memory():
    """../memory (the harness-independent memory module) as the package `llmrollout_memory`."""
    if "llmrollout_memory" not in sys.modules:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "memory")
        spec = importlib.util.spec_from_file_location("llmrollout_memory", os.path.join(d, "__init__.py"),
                                                      submodule_search_locations=[d])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["llmrollout_memory"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["llmrollout_memory"]


memory = _load_memory()
from llmrollout_memory.adapters import mimoagent as memory_mimoagent  # noqa: E402

from mimoagent import Environment  # noqa: E402
from mimoagent.environments.datasets.base import REWARD_TESTBED_CORRUPTED, DatasetEnvironment  # noqa: E402

DATASET_TYPE = "cptool"
WORK = "/work"

RUN_EXAMPLES = r'''#!/usr/bin/env python3
"""Run /work/solution.py on the public examples in /work/examples (stdin problems) or call the method named in
/work/examples/func_name (call-based problems: one JSON value per input line). Prints PASS/FAIL per example."""
import json, os, subprocess, sys
ex = "/work/examples"
fn = open(os.path.join(ex, "func_name")).read().strip() if os.path.exists(os.path.join(ex, "func_name")) else None
cases = sorted(f[:-3] for f in os.listdir(ex) if f.endswith(".in"))
ok = 0
for c in cases:
    inp, want = open(f"{ex}/{c}.in").read(), open(f"{ex}/{c}.out").read()
    if fn:
        code = ("import json,sys\nsys.setrecursionlimit(10**6)\nexec(open('/work/solution.py').read())\n"
                f"args=[json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]\n"
                f"print(json.dumps(Solution().{fn}(*args)))\n")
        p = subprocess.run([sys.executable, "-c", code], input=inp, capture_output=True, text=True, timeout=20)
        good = p.returncode == 0 and json.loads(p.stdout.strip() or "null") == json.loads(want)
    else:
        p = subprocess.run([sys.executable, "/work/solution.py"], input=inp, capture_output=True, text=True, timeout=20)
        good = p.returncode == 0 and p.stdout.split() == want.split()
    ok += good
    print(f"{c}: {'PASS' if good else 'FAIL'}")
    if not good:
        print("  expected:", want[:300].strip()); print("  got:", (p.stdout or "")[:300].strip())
        if p.stderr: print("  stderr:", p.stderr[-500:].strip())
print(f"{ok}/{len(cases)} examples passed")
'''

TASK_TEMPLATE = """Solve the following competitive programming problem in Python 3.

The problem statement is in /work/problem.md. {examples}Write your final, complete solution to /work/solution.py: \
{io}. It will be graded on hidden tests after you finish; only /work/solution.py is graded. You can run Python in \
the sandbox to test your code; there is no internet access. Stop when you are confident in /work/solution.py.

{statement}"""


TRUNCATED_MSG = ("Your previous response was cut off at the length limit before you used a tool or finished. Think "
                 "more concisely: write /work/solution.py now, test it, and refine it if needed.")


# fork tool (harness/policies.py `fork`): the model splits its attempt into branches, one per approach it names. The
# agent ends at the call (exit ForkRequested, agent_fork in the reward extras) and harness/solve.py continues the
# conversation once per approach, each branch in its own sandbox with FORK_BRANCH_MSG as the tool's result.
FORK_TOOL_TEXT = """Split this attempt into branches that each pursue a different approach.

Use fork when you have identified 2 or 3 genuinely different approaches to the problem (different algorithms or key \
ideas, not variations of one) and you are not sure which is right: typically once you understand the problem and \
before you commit to one, or after your approach failed and you see several distinct ways forward. Do not fork to read \
files or explore, and do not fork for small fixes.

Each branch continues from this exact point, with this whole conversation and its own copy of /work, and is told to \
pursue one of the approaches you list; it cannot see the other branches. The task is solved if any branch solves it. \
Your remaining output budget is split evenly among the branches, so each has less room than you have now. You can \
fork once, and branches cannot fork.

Describe each approach so that a branch can follow it on its own: the key idea, the algorithm and its complexity, and \
how to implement and test it."""
# fork_hint (policies.py): appended to the task, since without it Flash-Next weighs its options inside its reasoning
# and never called fork (smoke test 2026-11-07: 0 calls in 9 attempts)
FORK_HINT = ("You also have a fork tool. When you see two or three genuinely different approaches and cannot tell which "
             "one is right, call fork with them instead of picking one: each approach gets its own branch, and the task "
             "is solved if any branch solves it.")
FORK_BRANCH_MSG = ("Forked into {k} branches. You are branch {i} of {k}. Pursue this approach:\n{approach}\n\n"
                   "The other branches pursue:\n{others}\n\nStay with your approach: implement it in /work/solution.py "
                   "and test it. You have about {budget:,} output tokens.")


def make_fork_tool_class():
    from dataclasses import dataclass as _dc
    from mimoagent.tools.base import BaseTool, ToolConfig, ToolOutput

    @_dc
    class ForkConfig(ToolConfig):
        max_branches: int = 3

    class ForkTool(BaseTool):
        """The fork tool's name, description and schema; the budget agent intercepts the call (it never runs here)."""

        def _create_config(self, config_dict):
            return ForkConfig(**config_dict)

        @property
        def name(self) -> str:
            return "fork"

        @property
        def description(self) -> str:
            return FORK_TOOL_TEXT

        def get_function_parameters(self) -> dict:
            return {"type": "object", "properties": {"approaches": {
                "type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": self.config.max_branches,
                "description": "One self-contained description per branch of the approach it pursues"}},
                "required": ["approaches"]}

        def execute(self, params, context=None):
            return ToolOutput(output="Error: fork is not available in this rollout.", success=False)

    return ForkTool


def _kill_on_timeout_class():
    from mimoagent.environments.docker import DockerEnvironment

    class KillOnTimeoutDockerEnvironment(DockerEnvironment):
        """DockerEnvironment whose command timeout also kills what the command started in the container.

        The released execute() times out the host-side `docker exec` client only: the processes in the container keep
        running (P4b smoke 2026-10-17: model test scripts still running 7-15 min after their 60-120 s timeout, holding
        the sandbox's 2 CPUs), and the bash tool turns the TimeoutExpired into "Failed to execute command: ...". Here
        the command runs under coreutils `timeout --kill-after=5` (it signals the whole process group, so children of
        `bash -c` die too) and a timeout is reported as reason client_timeout, which the bash tool renders as
        "Error: Command timed out after Ns. Partial output below." P4 harness only (configs/harness/cptool-docker-p4.yaml).
        """

        def execute(self, command, cwd="", timeout=None):
            t = int(timeout or self.config.timeout)
            r = super().execute(f"timeout --kill-after=5 {t} bash -c {shlex.quote(command)}", cwd=cwd, timeout=t + 30)
            if r.get("returncode") in (124, 137):
                r["reason"] = "client_timeout"
            return r

    return KillOnTimeoutDockerEnvironment


def __getattr__(name):  # environment_class: cptool_env.KillOnTimeoutDockerEnvironment (built lazily: needs mimoagent)
    if name == "KillOnTimeoutDockerEnvironment":
        cls = _kill_on_timeout_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)


class CPToolEnvironment(DatasetEnvironment):
    REPO_PATH = WORK
    HAS_VERIFIER = True
    _GIT_LEAK_PREVENTION_DEFAULT = "none"

    def __init__(self, base_env: Environment, instance: dict):
        super().__init__(base_env, instance)
        self.set, self.pid = instance["cp_set"], instance["cp_id"]
        self.func_name = instance.get("func_name")
        self.answer_file = answer_file(instance)
        self._solution: bytes | None = None

    @classmethod
    def default_docker_image(cls, instance):
        return "agentrl/py-judge:0"

    def _setup_dataset_specific(self) -> None:
        # the agent gets the base environment only; online grading (BudgetConfig.online_grade) reads the problem here
        self.env.cptool_instance = self.instance
        self.execute(f"mkdir -p {WORK}/examples")
        self.copy_text_to(self.instance["statement"], f"{WORK}/problem.md")
        pub = self.instance.get("public_tests") or []
        for k, t in enumerate(pub):
            self.copy_text_to(t["input"], f"{WORK}/examples/{k:02d}.in")
            self.copy_text_to(t["output"], f"{WORK}/examples/{k:02d}.out")
        if pub:
            if self.func_name:
                self.copy_text_to(self.func_name + "\n", f"{WORK}/examples/func_name")
            self.copy_text_to(RUN_EXAMPLES, f"{WORK}/run_examples.py", executable=True)
        else:
            self.execute(f"rmdir {WORK}/examples")

    # the answer is the file, not a diff
    def _capture_model_diff(self) -> tuple[str, str]:
        self._solution = None
        try:
            res = self.execute(f"test -f {self.answer_file} && base64 {self.answer_file} || echo __NOFILE__", timeout=120)
            out = str(res.get("output", ""))
            if "__NOFILE__" in out:
                self._solution = b""
            else:
                import base64
                self._solution = base64.b64decode("".join(out.split()))
            return self._solution.decode("utf-8", "replace"), ""
        except Exception as e:  # noqa: BLE001 - infra fault, graded as such
            return "", repr(e)

    def _do_calculate_reward(self, timeout=None, model_patch: str = "") -> tuple[float, str, dict]:
        if self._solution is None:
            return 0.0, "solution capture failed", {"error_category": REWARD_TESTBED_CORRUPTED, "resolved": False}
        rw, out, extra = grade_answer(self.instance, self._solution)
        # diagnosis only (never graded): did the final message hold code although the file was missing or wrong?
        extra["last_message_has_code"] = bool(cp_stdio.extract_code(self._doer_result or ""))
        extra.update(agent_stats(getattr(self, "_doer_agent", None)))
        return rw, out, extra


def agent_stats(agent) -> dict:
    """What the rollout's agent did, recorded with its reward (analysis reads these instead of parsing logs):
    assistant turns, turns cut off at max_tokens, output tokens (incl. a replayed prefix), harness-plus events."""
    if agent is None:
        return {}
    try:
        out = out_tokens(agent.model) + int(getattr(agent.config, "prefix_output_tokens", 0) or 0)
    except Exception:  # noqa: BLE001 - stats are diagnostic only
        out = None
    stats = {"agent_turns": sum(m.get("role") == "assistant" for m in getattr(agent, "messages", [])),
             "agent_truncated_turns": int(getattr(agent, "n_truncated_turns", 0)),
             "agent_output_tokens": out,
             "agent_harness_events": list(getattr(agent, "harness_events", []) or [])}
    if getattr(agent, "_online", False):  # online grading: the curve, the stuck point, whether the best was put back
        stats.update(agent_curve=agent.curve, agent_stuck=agent.stuck, agent_restored_best=agent.restored_best)
    if getattr(agent, "fork_request", None):  # the fork tool's branch point (harness/solve.py runs the branches)
        stats["agent_fork"] = agent.fork_request
    for key in ("side_calls", "notes", "compressed"):  # write_notes / trunc_summary
        if getattr(agent, key, None):
            stats[f"agent_{key}"] = getattr(agent, key)
    return stats


def answer_file(instance) -> str:
    """The file in the sandbox that is the answer: the grader's (cp_stdio: /work/solution.py)."""
    return graders.for_instance(instance).answer_file


def grade_answer(instance, solution: bytes):
    """The scoring contract, shared with the unit check, online grading and the analysis: (reward, detail, extra).
    reward = 1 iff the answer file exists, is non-empty and the grader resolves it; a judge fault is not a grade
    (extra.error_category, the result is masked)."""
    code = solution.decode("utf-8", "replace")
    extra = {"no_file": not code.strip(), "size": len(solution),
             "solution_sha1": hashlib.sha1(solution).hexdigest(), "resolved": False}
    if not code.strip():
        return 0.0, f"no {answer_file(instance)}", {**extra, "frac": 0.0}
    g = graders.for_instance(instance).grade(instance, solution)
    extra["grader"] = g["grader"]
    if g["infra"]:
        return 0.0, g["detail"], {**extra, "frac": 0.0, "error_category": REWARD_TESTBED_CORRUPTED}
    extra.update(frac=g["frac"], passed=g["passed"], total=g["total"], resolved=g["resolved"])
    return float(g["resolved"]), g["detail"], extra


TRUNCATED_MSG_FOCUSED = ("Your previous response was cut off at the length limit before you used a tool or finished. "
                         "Continue with a smaller response: make one focused tool call now (write or edit "
                         "/work/solution.py with at most about 50 lines, or run a test), and grow the solution across "
                         "separate responses instead of reasoning through everything at once.")

# Harness options adopted from DeepSeek Harness and StepFun Step-Code (PROGRESS_2026-10-09.md section 13.4). All are
# off by default: the default agent is the P3 harness (probe, branching and the P3 arms run on it, unchanged).
TRUNCATED_CALL_ERROR = ("This tool call was not executed: the response hit the output token limit, so its arguments "
                        "may be truncated. Re-issue the tool call with complete arguments.")  # Step-Code agent-loop.ts
REPEAT_GENTLE = ("You are repeating the exact same tool call with identical arguments. Carefully analyze the previous "
                 "result before calling again: if the task is not complete, try a different approach or different "
                 "arguments instead of repeating the call.")  # DeepSeek Harness guard/repeat-tool-reminder
REPEAT_DETAILED = ("Repeated tool call detected:\n- tool: {tool}\n- consecutive_calls: {n}\n- arguments: {args}\nThe "
                   "repeated calls are not making progress. Do not call this tool with these exact arguments again. "
                   "Inspect the latest result and choose a different action, different arguments, or finish the task "
                   "if enough evidence has been gathered.")
REVIEW_MSG = ("Before you finish, review your work against the original task. {file_note}Check the input format, "
              "boundary cases (smallest and largest inputs, empty or equal values) and the time limit. If you changed "
              "/work/solution.py after your last test, run it again. If something is wrong, fix it; if everything is "
              "verified, reply with a short final message and no tool call.")  # Step-Code completion review
# Side calls (write_notes, trunc_summary): one extra model call on the conversation so far plus a short request, with
# the rollout's own tools and settings, so its prompt is the rollout's cached prefix and only the request is prefilled.
# Its reply never enters the conversation as a turn; its tokens count as the rollout's. It does not think: the request
# ends with an assistant turn whose thinking is already closed (SIDE_NO_THINK, sent with continue_final_message), the
# same text the chat template writes for enable_thinking=false. enable_thinking=false itself would also drop the
# reasoning instructions from the system prompt, and the prompt would no longer match the cached prefix.
SIDE_NO_THINK = memory.NO_THINK["qwen3"]
NOTES_PROMPT = ("This attempt is over: /work/solution.py did not pass every hidden test. A new attempt will start from "
                "scratch and will see only the notes you write now, not this conversation. Write notes for it, at most "
                "200 words: the approach you used, why it failed or what you could not resolve (wrong answers, "
                "counterexamples, time limits), and what the next attempt should do differently. Write the notes as "
                "your reply.")
NOTES_HEAD = "Notes from your earlier attempts at this problem (each of them failed):"
# notes_style objective: a record, not advice. Free notes carried the failed attempt's beliefs ("the model is verified,
# the judge must differ") and later attempts kept the same approach: 6/52 later attempts solved against 21/51 without
# notes (78 problems, 2026-11-08). The record lists what was tried and what was checked by running code, and the next
# attempt is asked for a different approach (as Anthropic's long-running harness marks a feature done only after it
# passed a test, never on the agent's say-so).
NOTES_OBJ_PROMPT = ("This attempt is over: /work/solution.py did not pass every hidden test. A new attempt will start "
                    "from scratch and will see only the record you write now. Write an objective record, not advice, "
                    "in exactly two sections, at most 150 words in total:\n"
                    "TRIED: one line per approach you implemented: its key idea and what you observed (for example "
                    "\"greedy by deadline: passes the samples, fails hidden tests\"). Never call an approach correct "
                    "or verified.\n"
                    "FACTS: facts you established by running code or that the statement says explicitly, each with how "
                    "you know it. Leave out beliefs, guesses and explanations of why the attempt failed.")
NOTES_OBJ_HEAD = ("Record of your earlier attempts at this problem. Every one of them failed the hidden tests, so each "
                  "approach under TRIED is wrong or incomplete, however well it was checked; do not reuse it. Choose a "
                  "different approach, and re-check anything you take from these records.")
TRUNC_SUMMARY_PROMPT = ("Your previous response was cut off at the length limit. Summarize the reasoning of that response "
                        "for yourself, at most 300 words: the key observations and facts you established, the approach "
                        "you are converging on, and what remains to check or decide. It will replace that response in "
                        "the conversation. Write the summary as your reply.")
TRUNC_SUMMARY_HEAD = "[Summary of my reasoning in this turn, written after it was cut off at the length limit]"
TRUNC_CONTINUE_MSG = ("Your previous response was cut off at the length limit; its reasoning is summarized above. Think "
                      "more concisely: write /work/solution.py now, test it, and refine it if needed.")

# budget_pivot (policies.py budget variants): BATS's PIVOT rule, appended to every readout
BUDGET_PIVOT = (" If your current approach is not converging (the same tests keep failing, or the idea is too slow for "
                "the limits), switch to a different approach while you still have budget, rather than patching this one.")
# budget_hint: the attempt's budget, said in the task (the model never saw it before)
BUDGET_HINT = ("Budget: you have {budget:,} output tokens for this attempt, thinking included. When they are used up the "
               "attempt ends and /work/solution.py is graded as it stands.{readout}")
BUDGET_MSG = ("[Budget] {used:,} of {budget:,} output tokens used; {left:,} remain. Keep /work/solution.py up to date "
              "with your best working version.")  # Step-Code goal-mode token readout


def out_tokens(model) -> int:
    """Output tokens the model has generated so far: mimoagent's HTTP models keep token_stats; verl's rollout model
    (recipes/general _VerlRolloutModel, P4 training) keeps n_generated_tokens instead."""
    st = getattr(model, "token_stats", None)
    if st is not None:
        return int(getattr(st, "output_tokens", 0) or 0)
    return int(getattr(model, "n_generated_tokens", 0) or 0)


def per_call_cap(model) -> int:
    """max_tokens of one call: model_kwargs for the HTTP models, per_turn_max_tokens for verl's rollout model."""
    kw = getattr(getattr(model, "config", None), "model_kwargs", None) or {}
    return int(kw.get("max_tokens", 0) or getattr(model, "_per_turn_max_tokens", 0) or 0)


def make_budget_agent_class():
    import json as _json
    from dataclasses import field as _field
    from mimoagent.agents.base import FormatError, LimitsExceeded, ModelQueryError, TerminatingException, _model_io_tokens
    from mimoagent.agents.default import _collect_tool_calls
    from mimoagent.agents.mimocode import MimocodeAgent
    from mimoagent.agents.mimocode.mimocode_agent import MimocodeAgentConfig, _extract_stray_tool_call

    @dataclass
    class BudgetConfig(MimocodeAgentConfig):
        output_token_budget: int = 98304
        # output tokens already spent by a replayed prefix (lib/cp/cptool_branch.py continues a rollout from one of
        # its states; prefix + continuation stay within the same budget as a rollout from scratch)
        prefix_output_tokens: int = 0
        # >0: seconds of wall clock after which the next model call ends the run like the token budget (LimitsExceeded:
        # graded as usual, trajectory kept). P4b v2: the outer trajectory_timeout discards the trajectory and scores the
        # infra sentinel, which masked the slowest rollouts from training instead of scoring them.
        wall_clock_limit: int = 0
        # --- harness-plus options (all off = the P3 harness) ---
        truncated_msg_style: str = "default"          # "focused": Step-Code's smaller-response recovery wording
        fail_truncated_tool_calls: bool = False       # Step-Code: never execute calls from a length-cut reply
        resample_leaked_tool_markup: int = 0          # Step-Code: resample up to N times when <tool_call> leaks
        repeat_reminder_thresholds: list = _field(default_factory=list)  # DeepSeek: e.g. [3, 5, 8]
        completion_review: int = 0                    # Step-Code: review prompts before an Idle stop
        budget_readout: list = _field(default_factory=list)  # Step-Code goal mode: e.g. [0.5, 0.75, 0.9]
        budget_pivot: bool = False                    # BATS: each readout also says when to switch approach
        # --- context options (P4 harness screen; off = the full history, as the model was trained) ---
        history_window: int = 0          # >0: the model sees system + task + a state message + the last N turns
        keep_reasoning_last: int = -1    # >=0: reasoning_content only in the last K assistant turns of the view
        # --- online grading (equal-budget experiment). The harness grades /work/solution.py on the hidden tests after
        # every step in which it changed: the reward oracle of RL data generation, never shown to the model. Any of
        # the options below turns grading on; the curve [turn, output tokens, frac, sha1] goes to agent_curve.
        online_grade: bool = False
        stop_on_pass: bool = False       # end the rollout (exit SolvedEarly) at the first version that passes every test
        keep_best: bool = False          # at the end, put back the best-graded version if the final file is worse
        # >0: record the first point (agent_stuck: prefix length, tokens, best frac) past this many output tokens where
        # the best fraction is in [stuck_lo, 1) and has not improved for stuck_turns turns: a branch point
        # (branch.py states --kinds stuck). The rollout itself goes on.
        stuck_after_tokens: int = 0
        stuck_lo: float = 0.5
        stuck_turns: int = 3
        # true: the rollout ends at its stuck point (exit Stuck; restart_at_stuck in harness/policies.py)
        stop_on_stuck: bool = False
        # true: a call rejected because input + max_tokens exceeds the server's context is sent again with the
        # max_tokens that fits (from the server's error message); with less than fit_context_min left, the rollout
        # ends like the token budget (LimitsExceeded: graded as usual) instead of a ModelQueryError
        fit_context: bool = False
        fit_context_min: int = 1024
        # fork tool (in `tools`): refused when the budget left would give a branch fewer output tokens than this
        fork_min_branch: int = 4096
        # true: a rollout that ends without passing writes notes for the next attempt (agent_notes; NOTES_PROMPT)
        write_notes: bool = False
        notes_style: str = "free"                     # free (NOTES_PROMPT) | objective (NOTES_OBJ_PROMPT)
        # true: a turn cut off at max_tokens is replaced by a summary of its reasoning and the agent continues from it
        # (TRUNC_SUMMARY_PROMPT), instead of keeping the whole cut-off turn in the context
        trunc_summary: bool = False
        side_max_tokens: int = 4096                   # output tokens of one side call (notes, summary)
        side_think: bool = False                      # true: side calls may think first (smoke test: up to 4,096 tokens)
        # trunc_summary only once the context is this long (prompt + output of the cut-off call); below it the cut-off
        # turn stays whole (smoke test 2026-11-08: summarizing from 14K on cost 16% of the tokens and lost detail)
        trunc_summary_min_context: int = 49152

    class SolvedEarly(TerminatingException):
        """The answer file passes every hidden test (stop_on_pass)."""

    class Stuck(TerminatingException):
        """The rollout reached its stuck point (stop_on_stuck)."""

    class ForkRequested(TerminatingException):
        """The model called fork: the rollout ends here and harness/solve.py runs one branch per approach."""

    class BudgetMimocodeAgent(MimocodeAgent):
        """mimocode-agent with a cumulative output-token budget per rollout (+ optional harness-plus options)."""

        def __init__(self, model, env, *, config_class=BudgetConfig, **kwargs):
            super().__init__(model, env, config_class=config_class, **kwargs)
            c = self.config
            self._plus = bool(c.truncated_msg_style != "default" or c.fail_truncated_tool_calls
                              or c.resample_leaked_tool_markup or c.repeat_reminder_thresholds or c.completion_review
                              or c.budget_readout)
            self._repeat_key, self._repeat_n, self._reviews, self._readouts_done = None, 0, 0, set()
            self.harness_events: list = []
            self._t0 = time.monotonic()
            self._online = bool(c.online_grade or c.stop_on_pass or c.keep_best or c.stuck_after_tokens)
            self._answer = None          # the answer file (the grader's), read when the instance is known
            self._grades: dict = {}      # sha1 -> {"frac", "resolved", "code"}; a version is graded once
            self._cur_sha, self._best_sha, self._best_turn, self._solved = None, None, 0, False
            self.curve: list = []
            self.stuck: dict | None = None
            self.restored_best = False
            self.fork_request: dict | None = None
            self.side_calls: list = []    # {tag, turn, prompt_tokens, cached_tokens, output_tokens} per side call
            self.notes: str = ""
            self.compressed: list = []    # truncated turns replaced by their summary: {turn, raw_reasoning, summary}
            # KV hints (memory.KVHints, read by sglang_patch with SGLANG_EPISODE_KV_HINTS): every turn names its episode
            # and when the episode will be back, from the gaps between a reply and the next request seen so far (tools,
            # grading); at the end the episode's retained prefix is given back.
            self.kv_hints = os.environ.get("LLMROLLOUT_KV_HINTS") == "1"
            self._episode = f"{os.getpid()}-{id(self):x}-{time.time_ns() % 10**9}"
            self._waits: list = []
            self._t_reply = None
            self._main_query = False
            if "fork" in self.tool_registry.list_tools():
                self.add_action_interceptor(self._fork)

        def _fork(self, action):
            """The fork tool: check the call, record the branch point and end the rollout (ForkRequested)."""
            if action.get("tool") != "fork":
                return None
            ap = (action.get("params") or {}).get("approaches")
            k_max = int(getattr(self.tool_registry.get("fork").config, "max_branches", 3))
            if self.fork_request is not None:
                return {"output": "Error: you can fork only once.", "success": False}
            if not (isinstance(ap, list) and 2 <= len(ap) <= k_max and all(isinstance(x, str) and x.strip() for x in ap)):
                return {"output": f"Error: approaches must be a list of 2 to {k_max} non-empty strings.", "success": False}
            if self.budget_left() // len(ap) < self.config.fork_min_branch:
                return {"output": f"Error: {self.budget_left():,} output tokens are left, too few for {len(ap)} "
                                  "branches; continue on your own.", "success": False}
            self.fork_request = {"approaches": [x.strip() for x in ap], "turn": self._turns(), "tokens": self._used(),
                                 "prefix_len": len(self.messages)}
            self.mark(f"fork {len(ap)}")
            raise ForkRequested(f"Forked into {len(ap)} branches; each continues from here.")

        def _used(self):
            return out_tokens(self.model) + self.config.prefix_output_tokens

        # --- the interface P6 harness candidates build on (lib/hpo/API.md) ---
        def sandbox_exec(self, command: str, timeout: int = 30) -> dict:
            """Run a shell command in this rollout's sandbox (cwd /work) without showing it to the model:
            {"output": str, "returncode": int}. Works in evaluation (local DockerEnvironment) and in verl training (the
            remote env actor)."""
            actor = getattr(self, "_env_actor", None)
            try:
                if actor is not None:
                    import ray
                    r = ray.get(actor.execute_tool.remote("bash", {"command": command, "description": "harness check",
                                                                   "timeout": int(timeout) * 1000}))
                    res = (r or {}).get("result") or {}
                    out = res.get("output", (r or {}).get("message", ""))
                    rc = ((res.get("metadata") or {}).get("returncode")
                          if (res.get("metadata") or {}).get("returncode") is not None
                          else (0 if res.get("success", (r or {}).get("kind") == "ok") else 1))
                    return {"output": str(out), "returncode": int(rc)}
                r = self.env.execute(command, timeout=int(timeout))
                return {"output": str(r.get("output", "")), "returncode": int(r.get("returncode", 0) or 0)}
            except Exception as e:  # noqa: BLE001 - a harness check must never end the rollout
                return {"output": f"[sandbox_exec failed: {e}]", "returncode": -1}

        def budget_used(self) -> int:
            return self._used()

        def budget_left(self) -> int:
            return max(0, self.config.output_token_budget - self._used())

        def elapsed_s(self) -> float:
            return time.monotonic() - self._t0

        def mark(self, event: str) -> None:
            """Record a harness event (shows up in reward_extra_info.json agent_harness_events)."""
            self.harness_events.append(str(event)[:80])

        # --- online grading ---
        def _turns(self) -> int:
            return sum(m.get("role") == "assistant" for m in self.messages)

        def _answer_file(self, inst) -> str:
            if self._answer is None:
                self._answer = answer_file(inst)
            return self._answer

        def _read_answer(self) -> bytes:
            import base64
            f = self._answer or f"{WORK}/solution.py"
            out = self.sandbox_exec(f"test -f {f} && base64 {f} || echo __NOFILE__", timeout=120)["output"]
            return b"" if "__NOFILE__" in out else base64.b64decode("".join(out.split()))

        def online_check(self) -> None:
            """Grade the answer file if it changed since the last check (one sha1sum per step), extend the curve, and
            update the best version, the stuck point and the stop flag. The instance comes from CPToolEnvironment,
            which attaches it to the sandbox; without it (verl's remote env) this is a no-op."""
            inst = getattr(self.env, "cptool_instance", None)
            if not self._online or inst is None:
                return
            out = self.sandbox_exec(f"sha1sum {self._answer_file(inst)} 2>/dev/null || echo __NOFILE__", timeout=60)["output"]
            sha = "" if "__NOFILE__" in out or not out.strip() else out.split()[0]
            c, turn = self.config, self._turns()
            if sha != self._cur_sha:
                if sha not in self._grades:
                    code = self._read_answer() if sha else b""
                    rw, _, extra = grade_answer(inst, code)
                    if extra.get("error_category"):  # judge fault: not a grade, try again after the next step
                        self.mark("online_grade_infra")
                        return
                    self._grades[sha] = {"frac": float(extra.get("frac") or 0.0), "resolved": rw == 1.0, "code": code}
                self._cur_sha = sha
                g = self._grades[sha]
                self.curve.append([turn, self._used(), round(g["frac"], 4), sha[:12]])
                if self._best_sha is None or g["frac"] > self._grades[self._best_sha]["frac"]:
                    self._best_sha, self._best_turn = sha, turn
                if g["resolved"] and c.stop_on_pass and not self._solved:
                    self._solved = True
                    self.mark("solved_early")
            best = self._grades[self._best_sha]["frac"] if self._best_sha is not None else 0.0
            if (c.stuck_after_tokens and self.stuck is None and self._used() >= c.stuck_after_tokens
                    and c.stuck_lo <= best < 1.0 and turn - self._best_turn >= c.stuck_turns):
                self.stuck = {"prefix_len": len(self.messages), "turn": turn, "tokens": self._used(),
                              "best_frac": best, "frac": self._grades[self._cur_sha]["frac"]}
                self.mark("stuck")
                if c.stop_on_stuck and not self._solved:
                    self._stop_stuck = True

        def restore_best(self) -> None:
            """keep_best: write the best-graded version back when the final file grades lower (never raises)."""
            try:
                if not (self.config.keep_best and self._online and self._best_sha is not None):
                    return
                self.online_check()  # the final file may not have been graded yet
                cur = self._grades.get(self._cur_sha, {}).get("frac", 0.0)
                best = self._grades[self._best_sha]
                if best["frac"] > cur:
                    import base64
                    b64 = base64.b64encode(best["code"]).decode()
                    self.sandbox_exec(f"printf %s '{b64}' | base64 -d > {self._answer or WORK + '/solution.py'}", timeout=120)
                    self._cur_sha, self.restored_best = self._best_sha, True
                    self.mark(f"restored_best {cur:.2f}->{best['frac']:.2f}")
            except Exception as e:  # noqa: BLE001 - the rollout is graded as it stands
                self.mark(f"restore_best failed: {e}")

        def after_step(self) -> None:
            super().after_step()
            self.online_check()

        def run(self, task, **kwargs):
            try:
                return super().run(task, **kwargs)
            finally:
                if self.config.write_notes and self._online and not self._solved:
                    prompt = NOTES_OBJ_PROMPT if self.config.notes_style == "objective" else NOTES_PROMPT
                    self.notes = self._side_query(prompt, "notes")
                self.restore_best()
                if self.kv_hints:
                    self._release_kv()

        def _kv_hints(self, **kw) -> dict:
            return memory.KVHints(episode=self._episode, send=True, **kw).extra_body()["custom_params"]

        def _release_kv(self) -> None:
            """A one-token request that gives this episode's retained prefix back to the server."""
            try:
                self.model.query([{"role": "user", "content": "."}], max_tokens=1,
                                 extra_body={"custom_params": self._kv_hints(release=True)})
            except Exception as e:  # noqa: BLE001 - the hold expires on its own
                self.mark(f"kv release failed: {e}")

        def _side_query(self, prompt: str, tag: str) -> str:
            """A side call on the conversation so far plus `prompt` (see NOTES_PROMPT): same tools and settings, so the
            server serves the prompt from the rollout's cached prefix. Not added to the conversation; its tokens count
            as the rollout's. Returns the reply ('' on failure) and records its token counts in side_calls."""
            side = memory_mimoagent.side_caller(self, self.config.side_max_tokens, self.config.side_think)
            res = side.ask(self.messages, prompt, tag=tag)   # never raises: a side call never ends the rollout
            if res.error:
                self.mark(f"{tag} failed: {res.error.split(':')[0]}")
                return ""
            self.side_calls.append({"tag": tag, "turn": self._turns(), "prompt_tokens": res.prompt_tokens,
                                    "cached_tokens": res.cached_tokens, "output_tokens": res.output_tokens})
            return res.text

        def _compress_truncated_turn(self) -> bool:
            """trunc_summary: replace the cut-off turn's reasoning with its summary and ask to continue, once the
            context has reached trunc_summary_min_context."""
            if getattr(self, "_last_context", 0) < self.config.trunc_summary_min_context:
                return False
            summary = self._side_query(TRUNC_SUMMARY_PROMPT, "trunc_summary")
            if not summary:
                return False
            last = self.messages[-1]
            self.compressed.append({"turn": self._turns(), "raw_reasoning": last.get("reasoning_content") or "",
                                    "raw_content": last.get("content") or "", "summary": summary})
            self.messages[-1] = {**last, "reasoning_content": f"{TRUNC_SUMMARY_HEAD}\n{summary}", "content": ""}
            self.add_message("user", TRUNC_CONTINUE_MSG)
            return True

        def query(self) -> dict:
            if self._solved:  # raised here, inside the step, so run() ends normally with this status
                raise SolvedEarly("/work/solution.py passes every hidden test; the rollout ends here.")
            if getattr(self, "_stop_stuck", False):
                raise Stuck("The rollout is stuck (no progress on the hidden tests); it ends here.")
            budget = self.config.output_token_budget
            before = out_tokens(self.model)
            st = getattr(self.model, "token_stats", None)
            in_before = st.input_tokens if st is not None else 0
            if before + self.config.prefix_output_tokens >= budget:
                raise LimitsExceeded(f"output token budget {budget} reached")
            c = self.config
            if c.wall_clock_limit and time.monotonic() - self._t0 >= c.wall_clock_limit:
                self.harness_events.append("wall_clock_limit")
                raise LimitsExceeded(f"wall clock limit {c.wall_clock_limit}s reached")
            if self._t_reply is not None:
                self._waits.append(time.monotonic() - self._t_reply)
            self._main_query = True
            if c.history_window > 0 or c.keep_reasoning_last >= 0:
                # the model sees a reduced view; the full conversation (saved trajectory) gets only the new reply
                full = self.messages
                self.messages = self._view(full)
                n_view = len(self.messages)
                try:
                    out = self._query_fit()
                finally:
                    new = self.messages[n_view:]
                    self.messages = full + new
                    self._main_query, self._t_reply = False, time.monotonic()
            else:
                try:
                    out = self._query_fit()
                finally:
                    self._main_query, self._t_reply = False, time.monotonic()
            self._last_out = out_tokens(self.model) - before
            # this call's prompt + output: the context the next call starts from (trunc_summary's threshold)
            self._last_context = ((st.input_tokens if st is not None else 0) - in_before) + self._last_out
            return out

        def get_model_query_kwargs(self) -> dict:
            kw = super().get_model_query_kwargs()
            if getattr(self, "_fit_max_tokens", 0):
                kw = {**kw, "max_tokens": self._fit_max_tokens}
            if getattr(self, "kv_hints", False) and self._main_query:   # the rollout's own turns, not side calls
                w = self._waits[-3:]
                hints = self._kv_hints(tool_wait_s=round(1.5 * max(w) + 2, 1) if w else 0)
                body = dict(kw.get("extra_body") or {})
                body["custom_params"] = {**(body.get("custom_params") or {}), **hints}
                kw = {**kw, "extra_body": body}
            return kw

        def _query_fit(self):
            """fit_context: on a context-length rejection, retry once with the max_tokens that fits."""
            c = self.config
            self._fit_max_tokens = 0
            try:
                return super().query()
            except ModelQueryError as e:
                if not c.fit_context:
                    raise
                msg = str(e)
                ctx = re.search(r"maximum context length (?:of |is )?(\d+)", msg)
                inp = re.search(r"(\d+) tokens from the input", msg) or re.search(r"(\d+) (?:input|prompt) tokens", msg)
                if not (ctx and inp):
                    raise
                room = int(ctx.group(1)) - int(inp.group(1)) - 32
                if room < c.fit_context_min:
                    self.mark("context_full")
                    raise LimitsExceeded(f"context full: {inp.group(1)} input tokens of {ctx.group(1)}") from e
                self.mark(f"fit_context {room}")
                self._fit_max_tokens = room
                return super().query()

        def _view(self, msgs):
            """system + task, a state message when turns were dropped, then the last `history_window` turns (a turn
            starts at an assistant message, so tool results stay with their calls); reasoning kept only in the last
            `keep_reasoning_last` assistant messages."""
            c = self.config
            head, rest = msgs[:2], list(msgs[2:])
            dropped = False
            if c.history_window > 0:
                starts = [i for i, m in enumerate(rest) if m.get("role") == "assistant"]
                if len(starts) > c.history_window:
                    rest = rest[starts[-c.history_window]:]
                    dropped = True
            if c.keep_reasoning_last >= 0:
                a_idx = [i for i, m in enumerate(rest) if m.get("role") == "assistant"]
                keep = set(a_idx[len(a_idx) - c.keep_reasoning_last:]) if c.keep_reasoning_last else set()
                rest = [({**m, "reasoning_content": ""} if (m.get("role") == "assistant" and i not in keep) else m)
                        for i, m in enumerate(rest)]
            state = [{"role": "user", "content": self._state_message()}] if dropped else []
            return head + state + rest

        def _state_message(self):
            try:
                out = str(self.env.execute(f"test -f {WORK}/solution.py && head -c 12000 {WORK}/solution.py || echo __NOFILE__")
                          .get("output", ""))
            except Exception:  # noqa: BLE001 - the state message is best effort
                out = "__NOFILE__"
            if "__NOFILE__" in out:
                body = "/work/solution.py does not exist yet."
            else:
                body = f"Current /work/solution.py:\n```python\n{out.rstrip()}\n```"
            return (f"[Context] Earlier turns were removed to keep the context short; the files in /work are unchanged. "
                    f"{body}\nThe most recent turns follow.")

        def _cut(self):
            cap = getattr(self, "_fit_max_tokens", 0) or per_call_cap(self.model)
            return bool(cap) and getattr(self, "_last_out", 0) >= cap - 64

        def _truncated_msg(self):
            return TRUNCATED_MSG_FOCUSED if self.config.truncated_msg_style == "focused" else TRUNCATED_MSG

        def step(self):
            if not self._plus:
                # the P3 harness. A turn cut off at max_tokens has no tool call, which the base loop reads as "done"
                # (Idle). Here it is a truncation: tell the model and continue while budget remains (P1's analogue:
                # a truncated round got its own feedback and the next round).
                res = super().step()
                if res is None and self._cut():
                    self.n_truncated_turns = getattr(self, "n_truncated_turns", 0) + 1
                    if not (self.config.trunc_summary and self._compress_truncated_turn()):
                        self.add_message("user", TRUNCATED_MSG)
                    return {"truncated_turn": True}
                return res
            return self._step_plus()

        def _step_plus(self):
            c = self.config
            response = self.query()
            calls = _collect_tool_calls(response)
            tries = 0
            while (not calls and tries < c.resample_leaked_tool_markup and not self._cut()
                   and any(t in (response.get("content") or "") for t in ("<tool_call>", "<function="))):
                # a serving-side parser failure leaked the call into text: drop that reply, sample again
                self.messages.pop(); tries += 1
                self.harness_events.append("resample_leaked_markup")
                response = self.query()
                calls = _collect_tool_calls(response)
            if not calls:
                stray = _extract_stray_tool_call(response.get("content") or "")
                if stray is not None:
                    self.tool_call_errors.append(True)
                    raise FormatError(f"Unknown tool '{stray}'. Available tools: {self.tool_registry.list_tools()}")
                self.tool_call_errors.append(False)
                if self._cut():
                    self.n_truncated_turns = getattr(self, "n_truncated_turns", 0) + 1
                    note = self._budget_note()        # long thinking turns get the readout too
                    if c.trunc_summary and self._compress_truncated_turn():
                        if note:
                            self.add_message("user", note)
                    else:
                        self.add_message("user", self._truncated_msg() + (f"\n\n{note}" if note else ""))
                    return {"truncated_turn": True}
                if self._reviews < c.completion_review:
                    self._reviews += 1
                    self.harness_events.append("completion_review")
                    out = str(self.env.execute(f"test -s {WORK}/solution.py && echo HAS || echo NONE").get("output", ""))
                    note = "" if "HAS" in out else "/work/solution.py does not exist or is empty: write it first. "
                    self.add_message("user", REVIEW_MSG.format(file_note=note))
                    return {"completion_review": True}
                return None
            if c.fail_truncated_tool_calls and self._cut():
                self.harness_events.append("failed_truncated_calls")
                self.tool_call_errors.append(False)
                for call in calls:
                    self._emit_outcome(call, TRUNCATED_CALL_ERROR)
                return {"truncated_calls": len(calls)}
            outcomes = self._run_tool_calls(calls)
            self.tool_call_errors.append(any(isinstance(o, FormatError) for o in outcomes))
            terminating = None
            for call, outcome in zip(calls, outcomes):
                self._emit_outcome(call, outcome)
                if isinstance(outcome, TerminatingException) and terminating is None:
                    terminating = outcome
            if terminating is not None:
                raise terminating
            self._after_calls(calls)
            return {"outcomes": outcomes}

        def _budget_note(self) -> str:
            """budget_readout: the readout due now (each threshold once, the highest passed), else ""."""
            c = self.config
            used, budget = self._used(), c.output_token_budget
            due = [f for f in sorted(c.budget_readout) if used >= f * budget and f not in self._readouts_done]
            if not due:
                return ""
            self._readouts_done.update(due)
            self.harness_events.append(f"budget_{due[-1]}")
            return BUDGET_MSG.format(used=used, budget=budget, left=max(0, budget - used)) + (
                BUDGET_PIVOT if c.budget_pivot else "")

        def _after_calls(self, calls):
            c = self.config
            notes = []
            if c.repeat_reminder_thresholds:
                th = sorted(c.repeat_reminder_thresholds)
                for call in calls:
                    fn = call.get("function") or {}
                    args = fn.get("arguments")
                    try:
                        args = _json.dumps(_json.loads(args) if isinstance(args, str) else args, sort_keys=True)
                    except Exception:
                        args = str(args)
                    key = (fn.get("name"), args)
                    self._repeat_n = self._repeat_n + 1 if key == self._repeat_key else 1
                    self._repeat_key = key
                    if self._repeat_n in th:
                        self.harness_events.append(f"repeat_{self._repeat_n}")
                        notes.append(REPEAT_GENTLE if self._repeat_n == th[0] else REPEAT_DETAILED.format(
                            tool=key[0], n=self._repeat_n, args=args[:500] + ("..." if len(args) > 500 else "")))
            note = self._budget_note()
            if note:
                notes.append(note)
            if notes:
                self.add_message("user", "\n\n".join(notes))

    return BudgetMimocodeAgent


def make_hpo_agent_class():
    """P6 harness candidate (P6_PLAN.md 2.3): the file in HPO_AGENT_FILE defines `class AgentHarness(BaseAgent)` on top
    of budget-mimocode. It is statically checked (lib/hpo/candidate_check.py) before it is executed; an empty
    HPO_AGENT_FILE gives the unchanged budget agent (the seed harness)."""
    base = make_budget_agent_class()
    path = os.environ.get("HPO_AGENT_FILE", "")
    if not path:
        return base
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hpo"))
    import candidate_check
    src = open(path).read()
    problems = candidate_check.check(src)
    if problems:
        raise ValueError(f"harness candidate {path} rejected: {problems}")
    ns = {"BaseAgent": base, "__name__": f"hpo_candidate_{hashlib.sha1(src.encode()).hexdigest()[:8]}"}
    exec(compile(src, path, "exec"), ns)  # noqa: S102 - statically checked candidate
    return ns["AgentHarness"]


def _patch_openai_reasoning_field() -> None:
    """vLLM >= 0.10 returns the parsed reasoning as `reasoning`; mimoagent's OpenAI chat client reads only
    `reasoning_content`. Without this, a call cut at max_tokens while thinking looks empty and ends the rollout
    ("Empty assistant response"), and earlier reasoning is dropped from the history (teacher probe, Qwen3.8-27B, 10-25)."""
    try:
        from mimoagent.models import openai_chat as oc
    except Exception:  # noqa: BLE001
        return
    if getattr(oc, "_agentrl_reasoning_patch", False):
        return
    orig = oc._build_assistant_payload

    def build(message):
        payload = orig(message)
        if not payload.get("reasoning_content"):
            r = getattr(message, "reasoning", None)
            if r:
                payload["reasoning_content"] = r
        return payload

    oc._build_assistant_payload = build
    oc._agentrl_reasoning_patch = True


def register() -> None:
    _patch_openai_reasoning_field()
    from mimoagent.agents import factory
    from mimoagent.environments.datasets import DATASET_REGISTRY
    from mimoagent.tools.mimocode import MIMOCODE_TOOL_CLASSES
    MIMOCODE_TOOL_CLASSES.setdefault("fork", make_fork_tool_class())
    DATASET_REGISTRY.setdefault(DATASET_TYPE, CPToolEnvironment)
    factory._AGENT_LOADERS.setdefault("budget-mimocode", make_budget_agent_class)
    factory._AGENT_LOADERS.setdefault("hpo-mimocode", make_hpo_agent_class)


_NEMO_PREAMBLE = re.compile(r"\A.*?You must use ```python for just the final solution code block with the following "
                           r"format:\s*```python\s*# Your code here\s*```\s*", re.S)


def task_text(row):
    if row["testtype"] == "functional":
        io = (f"define the class Solution with the method {row['func_name']} as in the starter code below; it is "
              "called directly, so do not read input or print")
        stmt = row["statement"] + (f"\n\nStarter code:\n```python\n{row['starter_code']}\n```" if row.get("starter_code") else "")
    else:
        io = "read the input from stdin and write the answer to stdout"
        # NeMo prompts open with "...use ```python for just the final solution code block...", which contradicts
        # "the answer is /work/solution.py"; only the problem itself is kept
        stmt = _NEMO_PREAMBLE.sub("", row["statement"])
    ex = ("Public examples are in /work/examples; `python3 /work/run_examples.py` checks /work/solution.py on them. "
          if row.get("public_tests") else "")
    return TASK_TEMPLATE.format(examples=ex, io=io, statement=stmt), stmt


def prep(set_, ids, out):
    """problems.jsonl rows of a stdio set -> mimoagent rows (dataset_type cptool)."""
    want = set(ids)
    rows = [json.loads(l) for l in open(cp_stdio.STDIO / set_ / "problems.jsonl")]
    rows = [r for r in rows if r["id"] in want]
    with open(out, "w") as f:
        for r in sorted(rows, key=lambda r: ids.index(r["id"])):
            pub = []
            if r.get("n_public"):
                t = cp_stdio.load_tests(set_, r["id"])
                pub = [{"input": i, "output": o} for i, o in list(zip(t["inputs"], t["outputs"]))[: r["n_public"]]]
            r["public_tests"] = pub
            task, stmt = task_text(r)
            f.write(json.dumps({"instance_id": f"{set_}__{r['id']}", "dataset_type": DATASET_TYPE,
                                "docker_image": "agentrl/py-judge:0", "cwd": WORK, "cp_set": set_, "cp_id": r["id"],
                                "func_name": r.get("func_name"), "statement": stmt, "public_tests": pub,
                                "problem_statement": task}) + "\n")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    # python cptool_env.py prep <set> <ids file (comma separated)> <out.jsonl> [limit]
    if len(sys.argv) >= 5 and sys.argv[1] == "prep":
        ids = open(sys.argv[3]).read().strip().split(",")
        if len(sys.argv) > 5:
            ids = ids[: int(sys.argv[5])]
        prep(sys.argv[2], ids, sys.argv[4])
    else:
        sys.exit(__doc__)
