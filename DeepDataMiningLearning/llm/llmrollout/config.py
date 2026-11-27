"""One typed config for every rollout experiment: a server (engine, model, memory split, patch flags), the workloads
run against it, and the variants to compare.

    engine    : sglang | vllm
    workloads : sweep (independent prompts and branches of one shared context) | passk | agent (multi-turn harness)
                | branch (m continuations of each failure state of earlier agent episodes)
                | solve (every problem solved within a token budget under a rollout `policy`)
                | tbagent (tallybench's agentic benchmarks under the batchagent or the mimoagent harness)
    grader    : how an answer is scored (graders/: cp_stdio | cp_remote | cp_ioi), for every harness workload

An experiment file lists `variants`, each a label plus the keys it changes; every variant is resolved, validated and
run on its own server, one after another on one GPU. A *site* file (configs/sites/) holds what depends on the machine:
paths, the vLLM image and docker options. The YAML machinery (yamlcfg.py: `defaults:` inheritance, `key.sub=value`
overrides, typo = error) is the one llmtrain uses, so an experiment is a config file, never an edited line of code.

Merge order: experiment file (with its defaults) -> site file -> the variant's keys -> command-line overrides.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

from .yamlcfg import deep_merge, from_dict, load_yaml_with_defaults, parse_overrides, save_config, to_dict  # noqa: F401

ENGINES = ("sglang", "vllm")
WORKLOADS = ("sweep", "passk", "agent", "branch", "solve", "tbagent")
PKG = Path(__file__).resolve().parent

# model presets: default checkpoint folder (under paths.models), served name, and the server flags the model needs
PRESETS = {
    # Qwen3.8-Flash-Next-FP8: Gated DeltaNet + compressed sparse attention layers, MoE, an MTP head, and a 51 GB
    # n-gram (PLE / engram) table that stays in host RAM, so the model fits one H200
    "flashnext": {"dir": "Qwen3.8-Flash-Next-FP8", "name": "Qwen3.8-Flash-Next",
                  "sglang": ["--kv-cache-dtype", "fp8_e4m3", "--ple-offload-embedding", "--mamba-ssm-dtype", "bfloat16",
                             "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder"],
                  "vllm": ["--moe-backend", "triton", "--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
                           "--engram-config", '{"cpu_offload":true}', "--limit-mm-per-prompt", '{"image":0,"video":0}',
                           "--enable-auto-tool-choice", "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder"]},
    # Qwen3.8-27B: dense hybrid (Gated DeltaNet + attention) with an MTP head; e.g. nvidia/Qwen3.8-27B-NVFP4
    "qwen27b": {"dir": "Qwen3.8-27B", "name": "Qwen3.8-27B",
                "sglang": ["--mamba-ssm-dtype", "bfloat16", "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder"],
                "vllm": ["--mamba-ssm-cache-dtype", "bfloat16", "--enable-auto-tool-choice", "--reasoning-parser", "qwen3",
                         "--tool-call-parser", "qwen3_coder"]},
    # MiMo-V2.6-Distill-Qwen-9B: 24 Gated DeltaNet + 8 full-attention layers, dense
    "mimo9b": {"dir": "MiMo-V2.6-Distill-Qwen-9B", "name": "mimo-9b",
               "sglang": ["--reasoning-parser", "mimo", "--tool-call-parser", "qwen3_coder"], "vllm": []},
    # anything else: give model.path and model.served_name, and every flag in server.extra_args
    "custom": {"dir": "", "name": "model", "sglang": [], "vllm": []},
}


@dataclass
class PathsSpec:
    root: str = "~/llmrollout"                        # data root: models/, runs/, data/cp/ (harness tests), repos/, tools/bin/
    models: str = ""                                  # "" = <root>/models
    runs: str = ""                                    # "" = <root>/runs; an experiment writes <runs>/<name>
    hf_cache: str = "~/.cache/huggingface"            # where a Hugging Face model id is loaded from (vLLM docker mounts it)
    sglang_venv: str = ""                             # engine sglang: tools/install_sglang.sh, then sglang_patch/apply.py
    client_python: str = ""                           # python for the clients and the gate ("" = the one running this)
    clients: str = ""                                 # rollout_client.py etc. ("" = llmrollout/clients, else ../mac_inference)
    mimoagent: str = ""                               # "" = <root>/repos/mimoagent (harness/install_harness.sh)
    vllm_image: str = "vllm/vllm-openai:v0.32.0"      # e.g. ghcr.io/nvidia-ai-iot/vllm:<tag> on a Jetson


@dataclass
class ModelSpec:
    preset: str = "flashnext"                         # flashnext | qwen27b | mimo9b | custom (see PRESETS)
    path: str = ""                                    # local folder, or a Hugging Face id ("" = <paths.models>/<preset dir>)
    revision: str = ""                                # Hugging Face revision (vLLM --revision)
    served_name: str = ""                             # "" = the preset's name


@dataclass
class DockerSpec:
    # how the vLLM container gets the GPU, the network and the model (engine vllm)
    gpus: str = "uuid"                                # uuid: --gpus device=<uuid of server.gpu> | all (one-GPU boards, Jetson)
    runtime: str = ""                                 # --runtime (e.g. nvidia on Jetson)
    network: str = ""                                 # "" = publish 127.0.0.1:<port> | host (vLLM listens on server.port)
    mounts: list = field(default_factory=list)        # extra "src:dst[:ro]" (~ is expanded), e.g. a compile cache
    offline: bool = True                              # HF_HUB_OFFLINE=1: load from the cache, never download


@dataclass
class ServerSpec:
    engine: str = "sglang"                            # sglang | vllm (docker)
    gpu: int = -1                                     # GPU index; required. A busy GPU is refused (the box may be shared)
    port: int = 30078
    context_len: int = 65536
    mtp: int = 0                                      # MTP draft depth, 0 = off. On a hybrid each draft token keeps a
                                                      # state snapshot, so deeper MTP leaves fewer concurrent sequences
    max_running: int = 32                             # sglang --max-running-requests / vllm --max-num-seqs
    mem_fraction: float = 0.0                         # sglang --mem-fraction-static, vllm --gpu-memory-utilization (0 = default)
    # sglang: how the memory left after the weights is split. mamba_ratio = state slots : KV (--mamba-full-memory-ratio,
    # 0 = SGLang's 0.9). Branches of one context want slots (e.g. 3); long multi-turn contexts want KV (the default).
    mamba_ratio: float = 0.0
    max_mamba_slots: int = 0                          # --max-mamba-cache-size: pin the slot pool (0 = sized by SGLang)
    mamba_strategy: str = "extra_buffer_lazy"         # --mamba-radix-cache-strategy: extra_buffer | extra_buffer_lazy | no_buffer
    schedule_policy: str = ""                         # sglang --schedule-policy ("" = fcfs); lpm with episode retention
    kv_cache_bytes: int = 0                           # vllm --kv-cache-memory: vLLM's default KV budget is small on one card
    metrics: bool = True                              # sglang --enable-metrics (the agent workload reads the counters)
    cache_report: bool = True                         # cached tokens in each response's usage (the gate's reuse signal):
                                                      # sglang --enable-cache-report, vllm --enable-prompt-tokens-details
    extra_args: list = field(default_factory=list)    # appended verbatim (later flags win)
    env: dict = field(default_factory=dict)           # extra environment for the server process (or container)
    pre_start: list = field(default_factory=list)     # shell commands run before each start; {clients} = the clients folder
    post_stop: list = field(default_factory=list)     # shell commands run after each stop (e.g. give memory back)
    ready_timeout_s: int = 1200                       # loading Flash-Next takes 3-4 min
    docker: DockerSpec = field(default_factory=DockerSpec)


@dataclass
class PatchSpec:
    # sglang_patch/apply.py, installed once in paths.sglang_venv; these only set its flags for the server process
    branch_slots: bool = False                        # SGLANG_BRANCH_SLOT_ACCOUNTING: admit on real free state slots
    slot_reserve: int = 2                             # SGLANG_BRANCH_SLOT_RESERVE: slots kept free for new checkpoints
    episode_ttl_s: int = 0                            # SGLANG_EPISODE_KV_TTL: keep a finished turn's prefix this long (0 = off)
    episode_max_pct: int = 50                         # SGLANG_EPISODE_KV_MAX_PCT: retained share of the KV pool
    episode_min_running: int = 8                      # SGLANG_EPISODE_KV_MIN_RUNNING: below this, retention gives way
    episode_hints: bool = False                       # SGLANG_EPISODE_KV_HINTS: the harness sends KV hints (episode, when it
                                                      # is back from its tool, release at its end) and retention follows them
    episode_max_ttl_s: int = 600                      # SGLANG_EPISODE_KV_MAX_TTL: longest hold a hint may ask for
    skip_decode_lock: bool = False                    # SGLang's own SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK (frees one slot per request)


@dataclass
class SweepSpec:
    # clients/rollout_client.py: N independent short prompts, and N samples (T=0.7) of one shared `prefix`-token context
    ns: list = field(default_factory=lambda: [1, 4, 8, 16, 32])
    prefix: int = 8192
    max_tokens: int = 256


@dataclass
class PassKSpec:
    # clients/passk_eval.py: k sampled answers per task, verified (GSM8K answer, HumanEval unit tests); needs the two
    # datasets in the local Hugging Face cache
    suites: list = field(default_factory=lambda: ["gsm8k", "humaneval"])
    tasks: int = 30
    k: int = 8
    conc: int = 32                                    # requests in flight
    max_tokens: int = 1024


@dataclass
class GateSpec:
    # gate.py between the agent harness and the server: bounds live episodes, AIMD on the prefix-cache hit rate
    enabled: bool = False
    port: int = 30079
    start: int = 12                                   # initial bound L
    lo: int = 4
    hi: int = 64
    live_s: float = 60                                # an episode stays live this long after its last request (tool time)
    tick_s: float = 10
    signal: str = "reuse"                             # reuse: share of reusable prefix lost (needs server.cache_report)
                                                      # | hit: overall prefix-cache hit rate (cold first turns lower it)
    max_loss: float = 0.25                            # reuse: lost / reusable above this halves L
    min_hit: float = 0.7                              # hit: hit rate below this halves L
    policy: str = "aimd"                              # kv: L = alpha x KV pool / expected context (analysis/kvsim) | aimd
    alpha: float = 1.0                                # kv: share of the KV pool the live episodes may expect
    ctx: float = 0                                    # kv: expected episode context in tokens (0 = learn from ended episodes)
    kv_pool: int = 0                                  # kv: KV pool in tokens (0 = the server's max_total_num_tokens)


@dataclass
class AgentSpec:
    # harness/: mimoagent + the cptool task (tools in a Docker sandbox, hidden-test grading); see harness/README.md
    rows: str = ""                                    # dataset JSONL (dataset_type cptool); required for workload agent
    workers: int = 32                                 # episodes at a time: size it to the KV pool, not to the CPUs
    k: int = 1                                        # episodes per row
    harness_config: str = ""                          # "" = harness/configs/cptool-api.yaml
    teacher_dir: str = ""                             # also copy the trajectories to <teacher_dir>/<teacher_prefix><label>
    teacher_prefix: str = ""
    teacher_readme: str = ""                          # a README.md copied next to them


@dataclass
class BranchSpec:
    # harness/branch.py: continue earlier failed agent episodes from their failure states (a turn cut off at the
    # length limit, or a bash error), m branches per state, each replayed in a fresh sandbox. Branches of a state share
    # its whole prefix (often 20-50K tokens), and each continues for many tool turns: the branched-rollout load.
    states: str = ""                                  # states JSONL (harness/branch.py states ...); or from_agent
    # true: build the states from this variant's agent run (agent_<label>/) right before branching, e.g. the stuck
    # points that online grading recorded (harness/configs/cptool-online.yaml)
    from_agent: bool = False
    kinds: str = "stuck"                              # state kinds taken with from_agent (trunc,error,stop,stuck)
    min_left: int = 16384                             # skip states with less output budget left than this
    budget: int = 65536                               # the harness's output_token_budget
    m: int = 4                                        # branches per state
    workers: int = 32                                 # continuations at a time (the m branches of a state run together)
    harness_config: str = ""                          # "" = harness/configs/cptool-api.yaml


@dataclass
class GraderSpec:
    # graders/: scores an answer outside the sandbox, for the agent, branch and solve workloads (the harness reads it
    # from $LLMROLLOUT_GRADER). A dataset row may name its own grader ("grader": "cp_ioi").
    name: str = "cp_stdio"                            # cp_stdio | cp_remote | cp_ioi (graders/__init__.py REGISTRY)
    judges: int = 8                                   # judge containers of this run (cp_stdio, cp_ioi)
    mode: str = "per_test"                            # cp_stdio: per_test (fraction passed) | official (stop at 1st fail)
    budget_s: float = 90                              # cp_stdio: seconds per submission, then the rest count as TLE
    url: str = ""                                     # cp_remote: judge_server.py


@dataclass
class PolicySpec:
    # harness/policies.py, for workload solve: how a problem's token budget is spent across attempts
    name: str = "rerun"                               # rerun | restart_at_stuck | branch_at_stuck | fork
    problem_budget: int = 131072                      # output tokens per problem, all attempts together
    attempt_budget: int = 65536                       # output tokens per rollout (a branch: prefix + continuation)
    min_attempt: int = 4096                           # no new attempt with less budget left
    max_attempts: int = 16
    branches: int = 1                                 # branch_at_stuck: continuations from a failed rollout's stuck state
    stuck_after_tokens: int = 24576                   # a stuck point: past this many output tokens, ...
    stuck_lo: float = 0.5                             # ... the best version passes a fraction in [stuck_lo, 1) ...
    stuck_turns: int = 3                              # ... and has not improved for this many turns
    fork_max: int = 3                                 # fork: the model's fork tool splits an attempt into 2..fork_max
    fork_min_branch: int = 4096                       # fork: refused when a branch would get fewer output tokens
    fork_hint: bool = False                           # fork: also say in the task when to fork (cptool_env.FORK_HINT)
    budget_hint: bool = False                         # say the attempt's output budget in the task
    budget_readout: list = field(default_factory=list)  # tell the remaining budget at these fractions
    budget_pivot: bool = False                        # each readout also says to switch approach when stuck
    restart_notes: bool = False                       # a failed attempt writes notes that later attempts see
    notes_style: str = "free"                         # free | objective (what was tried and checked, try another)
    trunc_summary: bool = False                       # a cut-off turn is replaced by a summary of its reasoning


@dataclass
class SolveSpec:
    # harness/solve.py: every problem of `rows` gets policy.problem_budget output tokens; its attempts run one after
    # another (fresh rollouts or branches, as the policy decides) until one passes every hidden test
    rows: str = ""                                    # dataset JSONL; required for workload solve
    workers: int = 32                                 # problems at a time
    harness_config: str = "harness/configs/cptool-online.yaml"   # needs online_grade and stop_on_pass
    traj_dir: str = ""                                # every attempt's trajectory ("" = <out>/traj_<label>)
    limit: int = 0                                    # first N rows only (smoke tests)
    report_budgets: list = field(default_factory=lambda: [16384, 32768, 65536, 98304, 131072])   # P(solved within T)


@dataclass
class TBAgentSpec:
    """workload tbagent (workloads/tbagent.py): tallybench's agentic benchmarks from a copy of its BatchAgent release,
    one process per task, under either harness. Only for system research: never train or tune a model on them."""
    release: str = ""                                 # copy of tallybench's batchagent_core release ("" = <root>/batchagent_v61)
    harness: str = "batchagent"                       # batchagent | mimoagent (agentic_eval --harness)
    harness_profile: str = "tallybench_eval_v6"       # batchagent: profile in the release's BatchAgent/profiles/
    harness_set: list = field(default_factory=list)   # batchagent: "section.key=value" profile overrides (a new condition)
    mimo_agent: str = "default"                       # mimoagent: default | bashonly-agent | mimocode-agent | ...
    mimo_max_tokens: int = 8192                       # mimoagent: per-turn max_tokens (BatchAgent sends none)
    benches: list = field(default_factory=list)       # [{name, dataset, k, max_turns, judge, n | per | ids, args}]
    npar: int = 8                                     # tasks at a time: size it to the KV pool (~208K / mean context)
    image: str = "biomnibench-sandbox:v5"             # sandbox image
    temperature: float = 1.0
    stream_idle_s: int = 240                          # AGENT_LLM_STREAM_IDLE_TIMEOUT_S (= BatchAgent's HTTP read timeout)
    judge_base_url: str = "https://api.minimaxi.com/v1"
    judge_model: str = "MiniMax-M3"
    judge_key_env: str = "MINIMAX_API_KEY"            # read from the environment, never from a file or the command line
    data_env: dict = field(default_factory=dict)      # dataset roots (TB_BIXBENCH_ROOT, BIOMNI_EVAL1_PARQUET, ...): site file
    harness_env: dict = field(default_factory=dict)   # switches the harness copy reads from the environment (TB_MIMO_LAST_CALL, ...)
    memory: dict = field(default_factory=dict)        # {} = off; else TBMemory kwargs (memory/adapters/tallybench.py):
                                                      # router, default_system, icl_answers, icl_max_tokens, ...


@dataclass
class Spec:
    name: str = "rollout"
    label: str = ""                                   # the variant; set from `variants` ("" = name)
    out_dir: str = ""                                 # "" = <paths.runs>/<name>
    workloads: list = field(default_factory=lambda: ["sweep"])   # run in this order against each variant's server
    paths: PathsSpec = field(default_factory=PathsSpec)
    model: ModelSpec = field(default_factory=ModelSpec)
    server: ServerSpec = field(default_factory=ServerSpec)
    patch: PatchSpec = field(default_factory=PatchSpec)
    sweep: SweepSpec = field(default_factory=SweepSpec)
    passk: PassKSpec = field(default_factory=PassKSpec)
    gate: GateSpec = field(default_factory=GateSpec)
    agent: AgentSpec = field(default_factory=AgentSpec)
    branch: BranchSpec = field(default_factory=BranchSpec)
    grader: GraderSpec = field(default_factory=GraderSpec)
    policy: PolicySpec = field(default_factory=PolicySpec)
    solve: SolveSpec = field(default_factory=SolveSpec)
    tbagent: TBAgentSpec = field(default_factory=TBAgentSpec)

    # ---- resolved paths and names
    def root(self) -> Path:
        return Path(self.paths.root).expanduser()

    def out(self) -> Path:
        return Path(self.out_dir or Path(self.paths.runs or self.root() / "runs") / self.name).expanduser()

    def model_ref(self) -> str:
        """A local checkpoint folder, or a Hugging Face model id."""
        if self.model.path:
            local = self.model.path.startswith(("/", "~", "."))
            return str(Path(self.model.path).expanduser().resolve()) if local else self.model.path
        return str(Path(self.paths.models or self.root() / "models").expanduser() / PRESETS[self.model.preset]["dir"])

    def model_is_local(self) -> bool:
        return self.model_ref().startswith("/")

    def hf_cache(self) -> Path:
        return Path(self.paths.hf_cache).expanduser()

    def tokenizer_json(self) -> str:
        """tokenizer.json of the model: in its folder, or in the Hugging Face cache snapshot of the id."""
        if self.model_is_local():
            return str(Path(self.model_ref()) / "tokenizer.json")
        snaps = self.hf_cache() / "hub" / f"models--{self.model_ref().replace('/', '--')}" / "snapshots"
        cands = [snaps / self.model.revision] if self.model.revision else sorted(snaps.glob("*"), key=lambda p: p.stat().st_mtime)
        for c in reversed(cands):
            if (c / "tokenizer.json").exists():
                return str(c / "tokenizer.json")
        return str(snaps / "<not in the cache>/tokenizer.json")

    def served_name(self) -> str:
        return self.model.served_name or PRESETS[self.model.preset]["name"]

    def clients(self) -> Path:
        if self.paths.clients:
            return Path(self.paths.clients).expanduser()
        return PKG / "clients" if (PKG / "clients").is_dir() else PKG.parent / "mac_inference"

    def mimoagent(self) -> Path:
        return Path(self.paths.mimoagent or self.root() / "repos/mimoagent").expanduser()

    def traj_dir(self) -> Path:
        return Path(self.solve.traj_dir).expanduser() if self.solve.traj_dir else self.out() / f"traj_{self.label}"


def _module(path: Path, name: str):
    """A module of the package that the harness also runs on its own (no package imports), loaded by file."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod          # dataclasses look their module up while the class is built
        spec.loader.exec_module(mod)
    return sys.modules[name]


def validate(spec: Spec) -> None:
    s = spec.server
    if s.engine not in ENGINES:
        raise ValueError(f"server.engine {s.engine!r} not in {ENGINES}")
    if spec.model.preset not in PRESETS:
        raise ValueError(f"model.preset {spec.model.preset!r} not in {sorted(PRESETS)}")
    if spec.model.preset == "custom" and not (spec.model.path and spec.model.served_name):
        raise ValueError("model.preset custom needs model.path and model.served_name")
    bad = [w for w in spec.workloads if w not in WORKLOADS]
    if bad:
        raise ValueError(f"workloads {bad} not in {WORKLOADS}")
    if s.gpu < 0:
        raise ValueError("server.gpu is required (e.g. server.gpu=0 on the command line)")
    if s.engine == "sglang" and not spec.paths.sglang_venv:
        raise ValueError("engine sglang needs paths.sglang_venv (a site file sets it; tools/install_sglang.sh makes it)")
    if s.engine == "sglang" and not spec.model_is_local():
        raise ValueError("engine sglang loads a local folder: set model.path to the checkpoint folder")
    if spec.gate.signal not in ("reuse", "hit"):
        raise ValueError("gate.signal is reuse | hit")
    if spec.gate.policy not in ("kv", "aimd"):
        raise ValueError("gate.policy is kv | aimd")
    if spec.gate.enabled and spec.gate.signal == "reuse" and not s.cache_report:
        raise ValueError("gate.signal reuse needs server.cache_report")
    if s.docker.gpus not in ("uuid", "all") or s.docker.network not in ("", "host"):
        raise ValueError("server.docker.gpus is uuid | all, server.docker.network is '' | host")
    if "agent" in spec.workloads and not spec.agent.rows:
        raise ValueError("workload agent needs agent.rows (a cptool dataset JSONL)")
    if (spec.patch.branch_slots or spec.patch.episode_ttl_s or spec.patch.skip_decode_lock) and s.engine != "sglang":
        raise ValueError("patch.* applies to SGLang only")
    if spec.patch.episode_hints and not spec.patch.episode_ttl_s:
        raise ValueError("patch.episode_hints steers episode retention: it needs patch.episode_ttl_s")
    if spec.patch.episode_ttl_s and s.schedule_policy != "lpm":
        raise ValueError("patch.episode_ttl_s needs server.schedule_policy: lpm (returning episodes first)")
    if "branch" in spec.workloads and not spec.branch.states and not spec.branch.from_agent:
        raise ValueError("workload branch needs branch.states (harness/branch.py states ...) or branch.from_agent")
    w = spec.workloads
    if spec.branch.from_agent and not ("agent" in w and "branch" in w and w.index("agent") < w.index("branch")):
        raise ValueError("branch.from_agent needs the workloads agent, then branch")
    if spec.gate.enabled and not {"agent", "branch"} & set(spec.workloads):
        raise ValueError("gate.enabled only applies to the agent and branch workloads")
    registry = _module(PKG / "graders/__init__.py", "_graders").REGISTRY
    if spec.grader.name not in registry:
        raise ValueError(f"grader.name {spec.grader.name!r} not in {sorted(registry)}")
    if spec.grader.name == "cp_remote" and not spec.grader.url:
        raise ValueError("grader cp_remote needs grader.url (graders/judge_server.py)")
    pol = _module(PKG / "harness/policies.py", "_policies")
    if {f.name for f in fields(PolicySpec)} != {f.name for f in fields(pol.Policy)}:
        raise ValueError("config.PolicySpec and harness/policies.py Policy have different fields")
    if spec.policy.name not in pol.POLICIES:
        raise ValueError(f"policy.name {spec.policy.name!r} not in {pol.POLICIES}")
    if "solve" in spec.workloads and not spec.solve.rows:
        raise ValueError("workload solve needs solve.rows (a dataset JSONL)")
    if "tbagent" in spec.workloads:
        t = spec.tbagent
        if t.harness not in ("batchagent", "mimoagent"):
            raise ValueError("tbagent.harness is batchagent | mimoagent")
        if not t.benches or any(not {"name", "dataset"} <= set(b) for b in t.benches):
            raise ValueError("workload tbagent needs tbagent.benches, each with a name and a dataset")


def load_specs(path: str, overrides: list[str] | None = None, site: str | None = None) -> list[Spec]:
    """One Spec per variant: experiment file (with its `defaults:`) -> site file -> the variant's keys -> command-line
    overrides. An experiment without `variants` is a single variant labelled by its name."""
    raw = load_yaml_with_defaults(path)
    if site:
        site_raw = load_yaml_with_defaults(site)
        site_raw.pop("variants", None)
        raw = deep_merge(raw, site_raw)
    variants = raw.pop("variants", None) or [{}]
    cli = parse_overrides(overrides or [])
    specs = []
    for v in variants:
        spec = from_dict(Spec, deep_merge(deep_merge(raw, dict(v)), cli))
        spec.label = spec.label or spec.name
        validate(spec)
        specs.append(spec)
    labels = [s.label for s in specs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"variant labels must be unique: {labels}")
    return specs
