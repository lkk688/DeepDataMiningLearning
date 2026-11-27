# kvsim: trace-driven simulator of agent rollouts on one hybrid-model server

Replays recorded BatchAgent episodes (per turn: prompt tokens, generated tokens, tool time) against a model of one
SGLang server running Flash-Next on an H200: a KV pool (207,872 tokens), 40 recurrent-state slots (2 per running
request, 1 per cached prefix), a decode step that costs the same for 1 to 8 requests, and chunked prefill. It answers
admission and caching questions without a GPU. Built 2026-11-27 from the logs of runs already done; no new GPU runs.

| File | What it does |
|---|---|
| `extract.py` | per-turn records of BatchAgent sessions (times from file mtimes, tokens from `llm_call.json`) |
| `serverlog.py`, `fit_decode.py` | SGLang decode/prefill log lines; decode step time by batch size |
| `kvsim.py` | the simulator: retention locks, LPM or FCFS order, decode reservation, tail eviction, hybrid checkpoint reuse rule, fixed / KV-budget / AIMD (gate.py) admission |
| `calibrate.py`, `validate.py` | fit on the 4/8/12-episode sweep; check on two runs not used to fit |
| `experiments.py`, `longctx.py`, `gate_eval.py` | server policies, admission, hybrid variants, long contexts, the gate's AIMD |
| `whyqueue.py` | what is full while requests queue |

Run on the machine with the runs: `python3 -I extract.py <out.jsonl> <run dir>...`, then the scripts above
(`fit_decode.py` needs numpy).

## What the logs show

- **A hit needs a state checkpoint at the match point.** Hits are 64-token aligned. With the original BatchAgent
  history (the assistant turn dropped) the next prompt diverges a few tokens before the previous prompt's end, where
  the checkpoint is; the hit falls back to the checkpoint before (`prompt[-2]` in 428 of 1,106 turns at 4 episodes,
  where nothing is evicted). The cache serves 85.2% of prompt tokens against 91.9% reusable. With reasoning and tool
  calls replayed, hits land 64–256 tokens before the previous prompt + completion.
- **Decode step time is a step function of the batch:** 7.6 ms (1 request), 8.3 (2), 10.0 (3–4), 12.2 (5–8), 14.2
  (9–10); KV length barely matters (sparse attention reads 2,048 selected tokens).
- **Requests queue on KV, not on state slots:** while requests wait, KV usage is 0.89–0.93 and state usage 0.38.

## Calibration and validation

Fitted (prefill 18K tokens/s, 0.8 s client overhead per turn, 8,192 decode tokens reserved per running request, the
end-of-prompt checkpoint usable in half the turns without replay):

| run | wall sim / measured | cache hit sim / measured | queue sim / measured |
|---|---|---|---|
| sweep, 4 episodes | 2.45 / 2.40 h | 82.8 / 84.5% | 0.00 / 0.00 |
| sweep, 8 | 1.91 / 1.93 h | 76.3 / 74.4% | 0.50 / 0.98 |
| sweep, 12 | 1.72 / 1.72 h | 67.1 / 67.8% | 1.44 / 2.50 |
| out of sample: original BatchAgent, nonv50 k=2, 8 | 3.80 / 3.85 h | 63.3 / 70.1% | 1.04 / 1.76 |
| out of sample: history fix, nonv50, 8 | 0.99 / 0.99 h | 73.4 / 76.6% | 0.82 / 2.18 |

Wall time within 2%; hit rate within 2 points in sample and 3–7 points low out of sample; queue length about half the
measured. Use it to compare policies, not for absolute hit rates.

## Results (213 rollouts: the history-fix traces x3; rollouts per hour on one server)

| server | 4 | 8 | 12 | 24 episodes | hit at 8 → 24 |
|---|---|---|---|---|---|
| stock: LRU, FCFS | 49.9 | 68.5 | 61.4 | 58.3 | 61% → 8% |
| LRU, LPM | 49.9 | 72.8 | 73.7 | 74.7 | 74% → 59% |
| LPM + 30 s retention (ours) | 50.0 | 72.6 | 73.4 | 73.4 | 73% → 58% |
| strict 30 s pinning | 49.7 | 66.3 | 65.9 | 66.4 | 86% → 84% |
| LPM, history without replay | 48.6 | 67.8 | 68.5 | 68.0 | 58% → 46% |
| LPM, checkpoint at the exact reuse point | 50.0 | 73.4 | 74.1 | 74.3 | 75% → 59% |
| LPM, smaller state (SEED-like, +88K KV tokens) | 50.1 | 83.2 | 93.3 | 95.2 | 90% → 67% |
| LPM, 2x state slots, same KV | 50.0 | 72.6 | 73.4 | 73.8 | as ours |

- From 6 episodes on the GPU is busy 99–100% of the time; throughput is the batch the KV pool lets run (about 4)
  over a step that costs the same up to 8, minus the prefill of evicted prefixes.
- Over-admission collapses only under FCFS. LPM order admits returning episodes first and acts as admission control;
  retention adds nothing on top, and strict pinning takes KV from the running batch (-9%).
- Admission by KV budget (alpha x pool / expected context) reaches at most 70.5; the gate's AIMD on the reuse-loss
  signal 71–73 under LPM and 63 under FCFS (it oscillates), with longer turn latency than a fixed cap of 8 (72.8,
  14 s per turn). A fixed cap at pool / context with LPM is the best simple policy.
- Turn latency grows with the cap (14 s at 8, 51 s at 24) at flat throughput: for RL, staleness argues for the knee.
- The prompt shape of the harness costs 7% (no replay); the KV freed by a smaller recurrent state gives +15–30%, and
  +20–35% with prompts x2 / x4 (to 126K), where throughput falls to 38–39 / 24 rollouts per hour under LPM.
