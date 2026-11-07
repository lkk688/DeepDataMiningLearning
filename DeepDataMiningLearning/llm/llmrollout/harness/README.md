# harness: the multi-turn rollout harness

`harness/` is the agent side of a rollout. Serving (`../servers`, `../gate.py`) answers model calls. The harness turns a
task into an episode: it gives the model tools, runs them in a sandbox, keeps the conversation, decides when the
episode ends, and grades the result. Together they form the full rollout path of agentic RL:

```
rows.jsonl ─► mimoagent batch runner ─► one episode per row, WORKERS at a time
                 │
                 ├─ agent loop (budget-mimocode)  ◄──── OpenAI-compatible chat API ──── SGLang / vLLM (+ episode gate)
                 │     call model → tool calls → observations → call model …
                 │
                 ├─ sandbox: one Docker container per episode (no network, 2 CPUs, 4 GB)
                 │     /work/problem.md, /work/examples/, the agent writes /work/solution.py
                 │
                 └─ grading, outside the sandbox: judge containers run the hidden tests
                       → reward 0/1, fraction passed, trajectory saved (OUT/<instance>/<instance>.traj.json)
```

The task shipped here is **cptool**: competitive programming with tools. The same structure fits any task whose
answer can be checked by a program (see [Adding a task](#adding-a-task)).

## Components

| piece | file | role |
|---|---|---|
| mimoagent | external, `install_harness.sh` | Xiaomi's agent framework (MIT; derived from mini-swe-agent). Supplies the batch runner, the agent loop, the tools, OpenAI-compatible model clients and a Docker environment. Pinned to commit `467f0a19`. |
| entry point | `harness/cli.py` | mimoagent's CLI with the cptool task and the budget agent registered. |
| task | `harness/cptool_env.py` | `CPToolEnvironment` (sets up the sandbox, collects the answer, grades it); `budget-mimocode` agent; `KillOnTimeoutDockerEnvironment`; `prep` to turn problems into dataset rows. |
| graders | `../graders/`: `cp_stdio.py`, `lcb_runner.py`, `lcb_testing_util.py` | Hidden-test grading in judge containers with LiveCodeBench's `testing_util` (vendored unchanged from NeMo Gym), per-test verdicts, a time budget per submission. The grader is configuration (`grader:` in the experiment, `$LLMROLLOUT_GRADER` here, or a row's `grader`). |
| container pool | `../graders/judge_pool.py` | Long-lived judge containers (`Pool`, `dexec`), labelled per run. `cp_ioi.py` is the IOI grader. |
| judge service | `../graders/judge_server.py` | The graders behind HTTP `/grade`, for RL training where each rollout runs in its own process (grader `cp_remote`). |
| reward for verl | `../graders/cp_reward.py` | verl `compute_score` that calls the judge service (single-turn RL; binary or partial credit). |
| rollout policies | `harness/policies.py`, `harness/solve.py` | How a problem's token budget is spent across attempts (fresh rollouts, branches from a stuck state, or branches where the model calls the `fork` tool); `solve.py` runs a dataset under one policy and saves every attempt's trajectory. |
| branches | `harness/branch.py` | Continuations from saved states of earlier rollouts (failure states, stuck points), replayed in a fresh sandbox. |
| value map states | `harness/value_states.py` | Cuts finished rollouts at events a runtime policy can see (commit, first test, first error, rewrite, peak, stuck; t16k as the control) for `branch.py run`; `analysis/value_map.py` reads the result. |
| harness configs | `harness/configs/cptool-api.yaml`, `cptool-verl.yaml` | Agent limits, tools, sandbox limits, model endpoint: for an API server and for verl training. |
| images | `harness/docker/Dockerfile.py-judge`, `Dockerfile.cpp-judge` | `agentrl/py-judge:0`: Python 3.12 + g++ + numpy, the sandbox and the Python judge. `agentrl/cpp-judge:0`: g++ 11 for C++ (IOI) grading. |
| data prep | `harness/prep_stdio.py` | Downloads and normalizes problem sets (NeMo competitive coding, LiveCodeBench, LCB-Pro) into one layout. |
| unit check | `harness/cptool_check.py` | Verifies the scoring contract against known answers before any measurement. |
| runner | `../workloads/agent.py` | Runs the harness on a dataset against a server (as the `agent` workload of an experiment, or standalone); removes this run's judge containers at exit. |
| problem selection | `../tools/pick_rows.py` | Picks problems for a run from an earlier run's pass counts. |

## One episode, step by step

1. **Row.** One line of `rows.jsonl`: `instance_id`, `dataset_type: "cptool"`, `docker_image`, `cp_set`, `cp_id`,
   `func_name` (call-based problems), `statement`, `public_tests` and `problem_statement` (the task text shown to the
   model). `cptool_env.py prep <set> <ids file> <out.jsonl>`, run in mimoagent's environment, writes these from the
   prepared data.
2. **Sandbox.** mimoagent starts a container from `docker_image` with `run_args`: `--network=none --cpus=2 --memory=4g
   --pids-limit=512 --label=agentrl.sandbox=…`. `CPToolEnvironment._setup_dataset_specific` writes
   `/work/problem.md`. Where the set has public tests (LiveCodeBench), it also writes `/work/examples/NN.in|.out`
   and `/work/run_examples.py`, which runs the solution on them. Hidden tests never enter the sandbox.
3. **Agent loop.** `budget-mimocode` (mimoagent's `MimocodeAgent` plus a budget) sends the conversation to the model
   with the tool schemas. Tool calls in the reply are executed in the sandbox and their output is appended:
   - `bash` runs under `timeout --kill-after=5`, so a runaway test is killed with its children;
   - `read`, `write`, `edit`, `grep` and `glob` work on files.

   Each call may produce at most `max_tokens` (8,192). A reply cut off there does not end the episode: the agent is
   told it was cut off and continues.
4. **End of the episode.** It ends at the first of:
   - **Idle:** the model replies without a tool call, its normal "I'm done";
   - **the output-token budget** (65,536 per episode);
   - **the step limit** (60);
   - **the wall clock** (3 h);
   - **a model error** (`ModelQueryError`), typically the context reaching the server's limit. The last solution is
     still graded.
5. **Grading.** `_capture_model_diff` copies `/work/solution.py` out (base64 through `docker exec`).
   `grade_answer` then has the run's grader score it on every hidden test in a judge container: `cp_stdio.grade` → `lcb_runner.py` →
   LiveCodeBench `run_test`, one forked child per test, 10 s per test, 90 s per submission. Reward is 1 only if
   the file exists and passes every test. `frac`, `passed` and `total` are recorded as partial-credit diagnostics.
   With grader `cp_remote` (or `CPTOOL_JUDGE_URL` set), grading goes to `judge_server.py` instead of a local pool.
6. **Output.** `OUT/<instance>/` holds:
   - `<instance>.traj.json`: messages with reasoning, tool calls and outputs, plus `info.reward`, `info.test_output`,
     model stats and tool-call counts;
   - `instance.log`;
   - `reward_extra_info.json`.

   `OUT/results.jsonl` has one `{"instance_id", "exit_status"}` per episode. The exit status is `<how it ended> -
   Pass|Fail`, e.g. `Idle - Pass` or `ModelQueryError - Fail`.

The answer is the file, never the final message: a solution printed in the chat but not written is graded 0. That
choice makes the reward independent of how the model formats its last turn.

## Running it

```bash
# once, on the GPU machine (after tools/install_sglang.sh): mimoagent at the pinned commit, the two images
llmrollout/harness/install_harness.sh           # MIMOAGENT_SRC=<checkout> to copy instead of cloning
# problem data: $AGENTRL_ROOT/data/cp/stdio/<set>/{problems.jsonl,tests/<id>.json.gz}
H=$PWD/llmrollout/harness
(cd $MIMOAGENT && uv run --no-sync python $H/prep_stdio.py --sets nemo_train,lcb --root $AGENTRL_ROOT/data/cp)
(cd $MIMOAGENT && uv run --no-sync python $H/cptool_env.py prep nemo_train $PWD/ids.txt $PWD/rows.jsonl)

# one harness run against a server that is already up
python -m llmrollout.workloads.agent --url http://127.0.0.1:30078 --model Qwen3.8-Flash-Next \
    --rows rows.jsonl --out runs/agent_try1 --workers 16

# or an experiment: each variant starts its server, runs the harness, records tokens/hour and cache hits
python -m llmrollout -c llmrollout/configs/flashnext_agent.yaml server.gpu=6 agent.rows=$PWD/rows.jsonl
python -m llmrollout.summarize /data0/Developer/agentrl/runs/perf/flashnext_agent
```

Operational notes:

- **Let runs finish.** mimoagent removes each sandbox when its episode ends, and the agent workload removes this run's
  judge containers by label at exit. Sandboxes share their label across runs, so killing a run can leave
  containers that are unsafe to remove by label.
- **Size `WORKERS` to the server, not to the CPUs.** On one H200 serving Flash-Next, 32 workers fill the KV pool and
  episodes start evicting each other's contexts. Then every turn re-prefills its whole history (more than 10× the
  generated tokens). 16 workers with a larger KV pool ran 1.6× faster. The episode gate (`../gate.py`) bounds live
  episodes automatically.
- **Per-run CPU and memory.** Each sandbox gets 2 CPUs and 4 GB. Judge containers default to 8 per run
  (`CPTOOL_JUDGES`), 1 CPU and 6 GB each.
- **Thinking.** The harness keeps the model's reasoning in the history (`reasoning_content`).
  `cptool_env.register()` also maps vLLM's `reasoning` field onto it, so a reply cut off while thinking is not seen
  as empty.
- **Chat template.** A chat template that drops earlier turns' reasoning changes the prompt prefix every turn, which
  defeats prefix caching. Check the cache hit rate (`python -m llmrollout.summarize`) when changing models.

## Adding a task

A task is a `DatasetEnvironment` subclass registered under a `dataset_type`. `cptool_env.py` is the worked example.

```python
from mimoagent.environments.datasets.base import DatasetEnvironment

class MyTaskEnvironment(DatasetEnvironment):
    REPO_PATH = "/work"          # working directory in the sandbox
    HAS_VERIFIER = True          # the environment computes a reward

    @classmethod
    def default_docker_image(cls, instance):
        return "my/sandbox:0"    # tools the agent needs, nothing that gives the answer away

    def _setup_dataset_specific(self):            # put the task into the sandbox
        self.copy_text_to(self.instance["statement"], "/work/task.md")

    def _capture_model_diff(self):                # collect the answer before the sandbox goes away
        out = self.execute("cat /work/answer.txt 2>/dev/null")["output"]
        self._answer = out
        return out, ""

    def _do_calculate_reward(self, timeout=None, model_patch=""):
        ok = check(self.instance, self._answer)    # grade outside the sandbox: hidden data stays hidden
        return float(ok), "passed" if ok else "failed", {"resolved": ok}

def register():
    from mimoagent.environments.datasets import DATASET_REGISTRY
    DATASET_REGISTRY.setdefault("mytask", MyTaskEnvironment)
```

Then:

1. Import and register it in `cli.py`.
2. Write rows with `dataset_type: "mytask"` and a `problem_statement`.
3. Copy `configs/cptool-api.yaml`, adjusting the tools, limits and sandbox `run_args`.

Keep the grader outside the sandbox, make the answer a file rather than a chat message, and unit-check the reward
against known answers (as `cptool_check.py` does) before measuring anything with it.

## For RL training

`configs/cptool-verl.yaml` runs the same agent inside verl's agent loop: the rollout model replaces the HTTP client,
and each rollout's environment runs in its own process. Grading then goes over HTTP to `../graders/judge_server.py`
(`CPTOOL_JUDGE_URL`), so judge containers are shared instead of started per process. `cp_reward.py` is the verl
reward function for single-turn training against the same service.
