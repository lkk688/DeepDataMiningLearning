# llmrollout: serving RL rollouts of hybrid models from one config file

`llmtrain` is the training side of post-training; `llmrollout` is the rollout side. It serves the policy for
agentic RL rollouts, generates them, and measures how fast a server delivers them. It targets hybrid models that
mix Gated DeltaNet (linear-attention) layers with full attention, such as Qwen3.8-Flash-Next and
MiMo-V2.6-Distill-Qwen-9B, and the two load shapes of agentic RL:

- **branched rollouts**: many samples continuing one shared context (pass@k, branching from a failed episode);
- **multi-turn agent episodes**: long contexts that pause for tool calls between turns.

```bash
cd DeepDataMiningLearning/llm          # or wherever tools/sync.sh copied it; it needs only Python and PyYAML
python -m llmrollout -c llmrollout/configs/flashnext_branch_slots.yaml \
    --site llmrollout/configs/sites/h200_shared.yaml server.gpu=6            # every variant, one after another
python -m llmrollout -c ... --dry-run                                      # resolve, validate, print the commands
python -m llmrollout.summarize <runs>/flashnext_branch_slots                # the table
python -m llmrollout -c llmrollout/configs/thor_qwen27b_mtp.yaml --site llmrollout/configs/sites/jetson_thor.yaml
```

## Why hybrid models need their own rollout serving

A hybrid model keeps two kinds of per-sequence memory:

- **KV pages** for the attention layers. They grow by one entry per token, and sequences with a common prefix can
  share them.
- **A recurrent state** for the DeltaNet layers. It is fixed-size and rewritten on every token, so each running
  sequence needs its own copy (a *state slot*). A cached prefix needs a saved state *checkpoint*.

Engines size the slot pool for the worst case, as if no two requests shared a checkpoint. Branches of one problem do
share theirs, so concurrency is capped while slots sit idle. MTP adds one state snapshot per draft token. And the
memory split between KV and slots that suits branches (many slots) is wrong for multi-turn agents (a lot of KV).
`llmrollout` makes these choices explicit in the config, and `sglang_patch/` changes the ones the engine gets wrong.

## Layout

| path | what it is |
|---|---|
| `config.py` | The typed spec: paths, model, server, patch flags, workloads, gate, agent. Every key is documented there. |
| `yamlcfg.py` | The YAML machinery (`defaults:` inheritance, `key.sub=value` overrides, unknown key = error), copied from nanolm so the package stands alone. |
| `configs/` | `base.yaml` plus one YAML per experiment, each a list of `variants` to compare. |
| `configs/sites/` | What depends on the machine: paths, the vLLM image, docker options, start-up hooks. `h200_shared.yaml` (a shared 8x H200 server), `jetson_thor.yaml` (a Jetson AGX Thor). |
| `run.py` | The entry point (`python -m llmrollout`): for each variant, start the server, run the workloads, stop; then write `REPORT.md`. |
| `servers/` | `sglang.py` (TP=1 from its venv, patch flags in its environment) and `vllm.py` (docker). |
| `workloads/` | `sweep.py` (independent prompts and branches of one context), `passk.py` (verified pass@k), `agent.py` (multi-turn harness), `branch.py` (continuations from failure states), `solve.py` (every problem within a token budget under a rollout policy), `tbagent.py` (tallybench's agentic benchmarks from a copy of its BatchAgent release, under the batchagent or the mimoagent harness, optionally with the memory module). |
| `gate.py` | Episode admission gate: an HTTP proxy that bounds live agent episodes, AIMD on the prefix-cache hit rate. |
| `summarize.py` | One table per output folder: server capacity, sweep, pass@k, agent, branch and solve runs. |
| `report.py` | `REPORT.md` of an output folder, written by every run: dates, git commit, host, command, the config and what differs between variants, the results (for `solve`: P(solved within T) per policy and paired differences with bootstrap intervals). |
| `sglang_patch/apply.py` | SGLang 0.5.23 patch, off unless its flags are set: branch slot accounting and episode KV retention, optionally steered by the harness's KV hints. |
| `harness/` | The agent harness: mimoagent with the cptool task, tools in a Docker sandbox; `policies.py` + `solve.py` (rollout policies, including the model's own `fork` tool), `branch.py` (continuations from saved states), `value_states.py` (branch-point value map states). See `harness/README.md`. |
| `memory/` | Long-horizon memory independent of the harness: side calls on the cached prefix, memory systems (icl, facts, progress), a Routed-CL router, KV hints for the server. See `memory/README.md`. |
| `graders/` | Answer scoring outside the sandbox, chosen by config (`grader.name`, or a row's `grader`): `cp_stdio` (LiveCodeBench testing_util in judge containers), `cp_remote` (the same over HTTP, `judge_server.py`), `cp_ioi` (C++ IOI subtasks). See `graders/__init__.py`. |
| `analysis/` | Offline analysis of finished runs: branching vs re-runs, branch methods, policy simulation, the success estimator. See `analysis/README.md`. |
| `tools/` | `install_sglang.sh`, `sync.sh`, `pick_rows.py`, and the `prefill_probe.py` / `seed_probe.py` probes. |

The OpenAI-API clients (`rollout_client.py`, `prefill_client.py`, `passk_eval.py`, `memory_balloon.py`) live in
`../mac_inference/`, shared with the Mac inference tutorial; `tools/sync.sh` copies them into `llmrollout/clients/`.
The package needs only Python 3.9+ with PyYAML to run, plus `tokenizers` for the clients.

## The config file

Same machinery as llmtrain (copied into `yamlcfg.py`):

- `defaults: [base.yaml]` inherits;
- `key.sub=value` on the command line overrides;
- a misspelled key is an error, never a silently ignored setting.

On top of that:

- **Variants.** An experiment lists variants: each is a label plus only the keys it changes. Every variant is
  resolved and validated separately, then run on its own server, one after another on one GPU.
- **Sites.** A site file (`--site`) holds what depends on the machine, so the same experiment runs on an H200
  server or a Jetson. The merge order is: experiment → site → variant → command line.

```yaml
defaults: [base.yaml]
name: flashnext_branch_slots
workloads: [sweep, passk]          # run in this order against each variant's server
server:
  mtp: 0                           # MTP draft depth; on a hybrid each draft token costs a state snapshot
  max_running: 64
  mem_fraction: 0.94
  mamba_ratio: 3                   # state slots : KV; branches of one context need slots
variants:
  - {label: stock}
  - {label: patched, patch: {branch_slots: true}}
```

Main sections:

- **`paths`**: the data root, outputs, the Hugging Face cache, the SGLang venv, the client Python, the vLLM image.
- **`model`**: the preset (`flashnext`, `qwen27b`, `mimo9b`, `custom`) and its checkpoint, either a local folder or
  a Hugging Face id loaded offline from the cache.
- **`server`**: engine, GPU, port, MTP, concurrency, memory split, extra flags, `pre_start` hooks, `docker` options
  (GPU by UUID or `all`, runtime, host network, mounts).
- **`patch`**: flags for `sglang_patch`.
- **`sweep`**, **`passk`**, **`agent`**, **`branch`**, **`solve`**, **`tbagent`**: the workloads.
- **`grader`**: how answers are scored (`cp_stdio` | `cp_remote` | `cp_ioi`), passed to the harness.
- **`policy`**: the rollout policy of the `solve` workload (`rerun` | `restart_at_stuck` | `branch_at_stuck`) and its
  token budgets. Comparing policies is a list of variants that differ only in `policy.name`
  (`configs/flashnext_policy.yaml`).
- **`gate`**: the episode gate.

`python -m llmrollout --list` shows the presets and workloads.

## Running

```bash
# from the laptop: copy the package and the clients (REMOTE is an ssh host; nothing about it is kept in the repo)
REMOTE=gpubox REMOTE_DIR=/data0/Developer/agentrl/code llmrollout/tools/sync.sh
REMOTE=jetson llmrollout/tools/sync.sh                             # default REMOTE_DIR: ~/llmrollout_code

# once per machine, for the engine it runs
llmrollout/tools/install_sglang.sh                                 # SGLang venv (no docker), CUDA toolchain pins
$SGLANG_VENV/bin/python -I llmrollout/sglang_patch/apply.py        # the patch; its flags stay off by default
llmrollout/harness/install_harness.sh                              # for the agent workload: mimoagent, images
# (vLLM needs only its docker image: paths.vllm_image)

# on the machine, in REMOTE_DIR
python -m llmrollout -c llmrollout/configs/flashnext_agent.yaml --site llmrollout/configs/sites/h200_shared.yaml \
    server.gpu=6 agent.rows=$PWD/rows.jsonl
python -m llmrollout.summarize /data0/Developer/agentrl/runs/perf/flashnext_agent
```

- **GPUs.** The machine is shared. A run refuses a busy GPU but cannot reserve one, so check before starting.
- **Sites differ.** On the shared H200 server, SGLang runs from a venv and vLLM in docker with one GPU by UUID. On
  the Jetson, vLLM runs in NVIDIA's container with the host network, and `pre_start` returns pooled memory first.
- **Resuming.** A variant that finished has a `<label>.done` file and is skipped. To resume or extend an experiment,
  run it again, or add variants to its file.

**Output folder** (`<paths.runs>/<name>`), per variant:

- `config.<label>.yaml`: the resolved spec;
- `meta.<label>.json`: git commit, host, command;
- `server.<label>.log`;
- the workload logs, plus `rollouts.jsonl`, `passk.jsonl`, `agent.jsonl` and the trajectories in `agent_<label>/`;
- for `solve`: `attempts_<label>.jsonl`, `problems_<label>.jsonl`, and every attempt's trajectory in
  `solve.traj_dir` (default `traj_<label>/<instance>/a<NN>_<kind>/`);
- `REPORT.md`, rewritten after every variant;
- `<label>.done` (the status);
- `queue.log`, shared by all variants: what ran when.

## Extending

- **A model.** Add a preset to `config.PRESETS`: checkpoint folder, served name, the server flags it needs. Or use
  `preset: custom` with `model.path`, `model.served_name` and the flags in `server.extra_args`.
- **A machine.** Add a site file: paths, the vLLM image, docker options, `pre_start` hooks.
- **A workload.** Add a module with `run(spec, url, out) -> dict` in `workloads/`, register it in
  `workloads/__init__.py`, and add a section to `Spec` if it has settings.
- **An agent task.** Add a `DatasetEnvironment` subclass, as in `harness/README.md`.
- **A grader.** Add a module to `graders/` with a class that has `answer_file`, `grade(instance, answer)` and
  `close()`, and a line in `graders.REGISTRY`; select it with `grader.name` (or a row's `grader` field).
- **A rollout policy.** Add its name to `harness/policies.py` `POLICIES` and its rule to `next_attempt` (pure logic,
  tested by `python harness/policies.py`); new knobs go in both `Policy` and `config.PolicySpec` (checked equal).
- **An engine change.** Add an edit to `sglang_patch/apply.py`, behind a new environment flag. Each edit replaces an
  exact anchor; a missing anchor leaves SGLang untouched. Add a `PatchSpec` field mapped to the flag in
  `servers/sglang.py`. Check it with `apply.py --root <copy>` before touching the live venv.
