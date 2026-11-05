# llmrollout benchmark results

Measurements of rollout serving for hybrid (Gated DeltaNet + attention) models on two platforms, 2026-11-03 to
2026-11-05. Every folder holds the raw rows as the clients wrote them, plus `servers.json` (one record per server
configuration, read from its log by `collect.py`) and, for agent runs, `agent.json`. The tables below are computed
from those files. Single runs, no repeats: treat differences under about 10 % as noise.

## Platforms

| | shared 8x H200 server | Jetson AGX Thor developer kit |
|---|---|---|
| GPU used | one H200 (141 GB HBM3e, 4.8 TB/s), x86_64 | Thor (Blackwell), aarch64, 128 GB unified LPDDR5X (~273 GB/s) |
| software | NVIDIA driver 595.91 (CUDA 13.2); vLLM 0.32.0 (docker); SGLang 0.5.23 (venv; torch 2.14.1 + CUDA 13.0) with `../sglang_patch` | JetPack 7 (L4T R38.4); vLLM 0.28.1rc1 (`ghcr.io/nvidia-ai-iot/vllm:qwen3.8-next-jetson-thor`) |
| models | Qwen3.8-Flash-Next-FP8 (n-gram table in host RAM); MiMo-V2.6-Distill-Qwen-9B (bf16) | nvidia/Qwen3.8-27B-NVFP4 |
| notes | other users' jobs run on the other GPUs | memory pooled by the driver is returned before and after each server (`memory_balloon.py`) |

The Mac results of the same clients are in `../../mac_inference/results_*.jsonl` (see `TUTORIAL_mac_inference.md`).

## Workloads

- **sweep** (`rollouts.jsonl`, `clients/rollout_client.py`). For each N:
  - `independent`: N different short prompts;
  - `rollouts`: N samples at T=0.7 (distinct seeds) of one shared context of `prefix` tokens, sent once first so
    it is cached. This is the shape of a pass@k or branching harvest.

  Each row has the aggregate tok/s (all generated tokens / wall time) and every request's TTFT and decode speed. The
  "1 stream" columns below are the decode speed of a single request.
- **passk** (`passk.jsonl`, `clients/passk_eval.py`): 30 GSM8K and 30 HumanEval tasks, k = 8 samples each, verified,
  `conc` requests in flight. Reports pass@1, pass@8 and verified-correct samples per minute. `determinism` sends
  8 greedy GSM8K prompts alone twice, then all at once, and counts identical answers.
- **agent** (`agent.json`): the cptool harness (`../harness`) with Flash-Next. Each of 32 competitive-programming
  problems is one episode: up to 60 tool steps in a Docker sandbox, a 65,536-token context, graded on hidden tests.
  Every episode runs to completion. `generated_tokens_per_hour` and the prompt-token cache share come from SGLang's
  counters over the whole run. "ModelQueryError" episodes ran out of context; their last solution is still graded.

## H200: Flash-Next, vLLM vs SGLang (`h200/flashnext_vllm_vs_sglang`)

Flash-Next FP8 fits one H200 only with the 51 GB n-gram table in host RAM. Labels:

- `fn1_*` are vLLM, with `_mtpN` the MTP depth. `_kv10` sets `--kv-cache-memory 10.5e9`; vLLM's default leaves
  4.5 GiB, which caps it at 5 sequences.
- `sgl_*_lazy` are SGLang with the lazy tracking buffer and bf16 state.

Aggregate tok/s; prefix 8,192 tokens.

| engine, MTP | 1 stream | 16 independent | 32 independent | 16 branches | 32 branches | prefix hits |
|---|---:|---:|---:|---:|---:|---:|
| vLLM, MTP 3 | 326 | 1,205 | 1,232 | 549 | 596 | 38 % |
| vLLM, MTP 1 | 241 | 1,434 | 1,359 | 485 | 633 | 37 % |
| vLLM, no MTP | 145 | 1,114 | 1,727 | 510 | 710 | 74 % |
| SGLang (stock), MTP 3 | 334 | 504 | 512 | 439 | 453 | 97 % |
| SGLang (stock), MTP 1 | 236 | 560 | 598 | 519 | 550 | 94 % |
| SGLang (stock), no MTP | 144 | 859 | 1,084 | 320* | 1,054 | 97 % |

\* first-use JIT compiles at that batch size.

- **Branch start-up.** vLLM keeps DeltaNet state only at 3,200-token blocks, so a new branch of a fresh 8K context
  recomputes the tail: 3–6 s to the first token. SGLang tracks state every 256 tokens: 0.06–0.15 s.
- **SGLang's concurrency cap.** Stock SGLang reserves 4–5 state slots per request, which caps it at 3–16 running
  requests on one card.
- **Determinism.** vLLM repeats greedy answers 8/8 alone but 3/8 batched. SGLang repeats 3/8 alone and 2/8 batched.
- **Accuracy** is the same on both engines (pass@8 = 1.0).
- `fn1_mtp3_kv10_mb512` ran out of memory; `sgl_mtp1_nobuf` is refused by this model (`no_buffer` needs page size 1).

## H200: branch slot accounting on Flash-Next (`h200/flashnext_branch_slots`)

`fn_stock_*` is SGLang 0.5.23 as shipped; `fn_patch_*` sets `SGLANG_BRANCH_SLOT_ACCOUNTING=1`. Label suffixes:

- `_mtpN`: MTP depth;
- `_r3` / `_r5`: `--mamba-full-memory-ratio`, the state-slot : KV split;
- `_64`: up to 64 running requests;
- `_rspec`: `--enable-linear-replayssm-spec`.

The same memory split, 64 in flight, no MTP:

| | running (slots used) | 32 independent | 64 independent | 32 branches | 64 branches | TTFT p50, 64 branches | GSM8K / HumanEval correct per min |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock | 25 (56 / 102) | 1,153 | 1,381 | 1,067 | 1,252 | 4.70 s | 297 / 521 |
| patched | 49 (99 / 102) | 1,810 | 1,852 | 1,613 | 1,601 | 0.29 s | 341 / 654 |

- **What the patch fixes.** Stock SGLang caps at its reservation with half the slot pool idle. The patch admits on
  real free slots and gains 28–57 % in throughput at identical accuracy.
- **MTP costs state memory.** MTP keeps a state snapshot per draft token: the intermediate cache grows from 0.63 to
  1.48 GB as the request cap rises. Patched MTP 3 gets only 10 slots and 4 running requests (`fn_patch_mtp3`).
- **The memory split.** Ratio 3 helps branch loads (`fn_stock_mtp1` vs `fn_stock_mtp1_r3`: 553 → 781 tok/s at 32
  branches). Ratio 5 adds nothing.
- **ReplaySSM spec** (`_rspec`) removes the snapshots but reserves a replay ring per allowed request, leaving fewer
  slots.
- `fn_unified_*`: `--enable-unified-memory` is refused for this architecture.

## H200: where the state slots go, MiMo 9B (`h200/mimo9b_branch_slots`)

Branches of one 20K-token context, 512 tokens each. The slot pool is pinned to 64 to match the Flash-Next budget.

| | slots per request (cap) | running (slots used) | 96 independent | 96 branches | TTFT p50, 96 branches | GSM8K pass@1 / correct per min (64 in flight) |
|---|---:|---:|---:|---:|---:|---:|
| `b9_extra` (default) | 5 (12) | 12 (37) | 1,900 | 1,474 | 14.4 s | |
| `b9_lazy` | 4 (16) | 16 (34) | 2,335 | 2,069 | 11.1 s | 0.853 / 623 (`b9_lazy_passk`) |
| `b9_lazy_skip` (skip decode lock) | 3 (21) | 21 (45) | 2,795 | 2,024 | 10.0 s | |
| `b9_branch` (patched) | 2 (32) | 30 (61) | 3,323 | 2,356 | 5.5 s | 0.884 / 738 |

Branches gain less than independent prompts. Each branch still reads the whole 20K shared prefix every decode step,
so attention work grows with the batch.

## H200: multi-turn agent episodes, Flash-Next (`h200/flashnext_agent`)

32 problems, one episode each, no MTP. `workers16/` used `--mem-fraction-static 0.94` (329K KV tokens); `workers32/`
used 0.92 (208K KV tokens). Labels:

- `patch`: branch slots;
- `r3`: memory ratio 3;
- `hicache`: 120 GB host KV tier;
- `slru`: segmented-LRU eviction;
- `ttl30`: episode retention 30 s, first version;
- `ttl30b`: retention that gives way when fewer than 8 requests run, with `--schedule-policy lpm`;
- `gate`: the episode gate.

| run | workers | wall | generated tokens per hour | prompt tokens from cache | prefill recomputed | solved |
|---|---:|---:|---:|---:|---:|---:|
| `workers16/stock_r1` | 16 | 1,680 s | 2.01M | 84.5 % | 2.1M | 11 / 32 |
| `w32_stock_r1` | 32 | 2,663 s | 1.24M | 31.6 % | 9.7M | 11 / 32 |
| `w32_patch_r1` | 32 | 2,111 s | 1.60M | 26.7 % | 10.8M | 10 / 32 |
| `w32_patch_slru` | 32 | 2,247 s | 1.50M | 29.3 % | 9.1M | 12 / 32 |
| `w32_patch_hicache` | 32 | 3,216 s | 1.05M | 98.5 % | 0.27M | 12 / 32 |
| `w32_patch_r3` | 32 | 3,848 s | 0.84M | 30.4 % | 11.2M | 13 / 32 |
| `w32_patch_ttl30` | 32 | 4,250 s | 0.85M | 30.1 % | 11.2M | 7 / 32 |
| `w32_patch_ttl30b` | 32 | 2,038 s | 1.68M | 85.9 % | 2.2M | 11 / 32 |
| `w32_patch_ttl30b_gate` | 32 | 2,273 s | 1.58M | 87.7 % | 1.8M | 8 / 32 |

- **KV binds first for agents.** With 32 workers the KV pool fills: episodes evict each other's contexts, and every
  turn re-prefills its history (more than 10× the generated tokens).
- **Retention restores reuse.** Retention that gives way to an underfilled GPU (`ttl30b`) brings the cache share back
  to 86 %. Without that rule (`ttl30`), retention starved the GPU.
- **HiCache removes recomputation but serializes load-backs.** The GPU KV pool sat at 32 % while 23 requests
  waited.
- **The memory split must follow the load.** Ratio 3, the best setting for branches, halves agent throughput.
- **Failed runs, kept for completeness.** `workers16/patch_r1` ran out of activation memory at 0.94. `w32_patch_lpm`
  and `w32_patch_lpm_gate` hit a stale-node bug in an earlier version of the patch, since fixed. Their counters are
  zero.
- **Still running at the time of writing:** LPM alone, LPM with the gate, and 96-problem runs on another problem set.

## Jetson Thor: Qwen3.8-27B NVFP4, MTP depth (`jetson_thor/qwen27b_vllm_mtp`)

vLLM, `--gpu-memory-utilization 0.5`, up to 8 sequences, prefix 4,096 tokens. Aggregate tok/s. The configs are
`config.mtp0.yaml` and `config.mtp3.yaml`.

| N | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| independent, no MTP | 10.7 | 21.6 | 47.1 | 90.8 |
| independent, MTP 3 | 35.6 | 55.9 | 108.9 | 186.0 |
| branches, no MTP | 9.7 | 19.6 | 38.0 | 77.9 |
| branches, MTP 3 | 17.3 | 39.7 | 73.5 | 114.3 |

- **MTP pays at every batch size tried.** Decode on Thor is bandwidth-bound, so the 2.78-token acceptance is nearly
  free. On an H200 the crossover is near 16 sequences.
- **The cost is KV.** MTP takes the pool from 535K to 422K tokens.
- **Branch start-up.** One branch of a fresh 4K context starts after 5.5 s: vLLM's block-aligned state checkpoints
  again.

## Reproducing

New runs: `python -m llmrollout -c ../configs/<experiment>.yaml --site ../configs/sites/<site>.yaml`, then
`python collect.py <runs>/<experiment> <platform>/<experiment>`. The H200 folders above were produced by the
scripts that preceded `llmrollout`. Their server settings are recorded per label in `servers.json`; the same
experiments as `llmrollout` configs are `flashnext_vllm.yaml`, `flashnext_branch_slots.yaml`,
`flashnext_mtp_memsplit.yaml`, `mimo9b_branch_slots.yaml` and `flashnext_agent.yaml`.
