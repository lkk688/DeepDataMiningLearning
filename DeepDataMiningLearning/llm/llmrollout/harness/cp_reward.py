"""verl reward function for P2 (P2_PREREG.md §2): single-round competitive coding graded by lib/cp/judge_server.py.

Used as reward.custom_reward_function (path=/code/lib/cp/cp_reward.py, name=compute_score) with the v1 trainer's
reward loop (verl/experimental/reward_loop, manager "naive"): it calls compute_score once per rollout, many rollouts
concurrently (run_in_executor), so each call is one request to the judge service and the parallelism comes from the
loop. compute_score_batch grades a list at once (offline checks).

Per training rollout:
  binary arms (A, C; REWARD_TYPE=binary)   score = 1 if every test passes, else 0      (= NeMo Gym's reward)
  partial arm (B; REWARD_TYPE=partial)     score = fraction of tests passed
  truncated (response reached the token cap), TRUNC_MODE:
    draft (P2 default, 2026-10-02)  graded like any rollout: its last complete code block, written inside the cut-off
                                    thinking, is what extract_code finds and the judge grades (almost always ~0; a
                                    draft that already passes gets its credit). No incentive to run long.
    mask                            and not full credit -> INVALID (-999): out of the group mean, advantage 0 (DAPO
                                    overlong filtering). lib/cp/trunc_diag.py on the smoke test: 88% of truncated
                                    rollouts are on problems nobody in the group solved, 1% hold a passing draft, so
                                    masking mostly withholds a fair 0 and lets the policy dodge negative advantage.
  a judge fault -> INVALID (-999) in both modes
Validation rows (extra_info.split != "train") always score full credit (0/1) and are never masked: truncation
counts as a failure there, as in the held-out evaluation.
Every row also returns full / frac / truncated / masked / passed / total / no_code for the step metrics.

Truncation is detected by re-tokenizing the decoded response: the batch reward manager passes text only, and a
cut-off response is within a few tokens of MAX_RESPONSE_LEN (EOS and other special tokens are stripped by decode).
Every graded row is also appended to REWARD_LOG (jsonl, with sha1 of the response text) so lib/cp/p2_step_metrics.py
can join it to the trainer's per-step rollout dumps, which carry only uid / text / problem id / final score: that
keeps full credit, partial credit and truncation per rollout for every arm (partial credit is logged in the binary
arms too, for the divergence monitor of P2_PREREG §4).
Environment: REWARD_TYPE, JUDGE_URL (http://172.17.0.1:30041), MAX_RESPONSE_LEN (32768), TOKENIZER_PATH, REWARD_LOG.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stdio_grade import extract_code  # noqa: E402  (pure function; no docker needed in the trainer)

INVALID = -999.0
REWARD_TYPE = os.environ.get("REWARD_TYPE", "binary")
TRUNC_MODE = os.environ.get("TRUNC_MODE", "draft")
JUDGE_URL = os.environ.get("JUDGE_URL", "http://172.17.0.1:30041")
MAX_LEN = int(os.environ.get("MAX_RESPONSE_LEN", "32768"))
TRUNC_SLACK = 64
_TOK = None


def _n_tokens(text):
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(os.environ["TOKENIZER_PATH"])
    return len(_TOK(text, add_special_tokens=False)["input_ids"])


def last_complete_block(text):
    """The body of the last closed fenced code block (P2_PREREG §2.0), CommonMark-style: a block opens on a line that
    starts with ``` (optional info string, e.g. ```python) and closes on the next line that is only ``` (surrounding
    whitespace allowed); a fence line with an info string never closes a block. '' if no block is closed.
    A truncated response can stop inside an unclosed block; LCB's extract_code (text between the last two fence
    lines) would then return the prose between the previous block and the dangling one."""
    last, cur = "", None
    for line in (text or "").split("\n"):
        if cur is None:
            if line.lstrip().startswith("```"):
                cur = []
        elif line.strip() == "```":
            last, cur = "\n".join(cur) + "\n", None
        else:
            cur.append(line)
    return last


def _judge(items):
    body = json.dumps({"items": items, "mode": "per_test", "budget": 90}).encode()
    req = urllib.request.Request(f"{JUDGE_URL}/grade", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())["results"]


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return compute_score_batch([data_source], [solution_str], [ground_truth], [extra_info])[0]


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    infos = [{k: v for k, v in dict(e or {}).items() if k in ("set", "id", "split", "index")} for e in extra_infos]
    truncs = [_n_tokens(s) >= MAX_LEN - TRUNC_SLACK for s in solution_strs]
    # finished responses: NeMo Gym / LCB extraction (validated 99.4%); truncated: the last complete block (prereg)
    codes = [last_complete_block(s) if t else extract_code(s) for s, t in zip(solution_strs, truncs)]
    items = [{"set": i.get("set", ds), "id": i.get("id", gt), "code": c}
             for i, ds, gt, c in zip(infos, data_sources, ground_truths, codes)]
    try:
        res = _judge(items)
    except Exception as e:  # noqa: BLE001 - judge down: every sample masked, the step still runs (and is visible)
        res = [{"passed": 0, "total": 0, "frac": 0.0, "full": False, "error": f"judge unreachable: {e!r}"[:200]}] * len(items)
    out = []
    for info, text, code, r, truncated in zip(infos, solution_strs, codes, res, truncs):
        full, frac = bool(r["full"]), float(r["frac"])
        train = info.get("split", "train") == "train"
        if not train:
            score, masked = float(full), False
        elif r.get("error") and str(r["error"]).startswith(("judge", "runner failed")):
            score, masked = INVALID, True
        elif truncated and not full and TRUNC_MODE == "mask":
            score, masked = INVALID, True
        else:
            score, masked = (frac if REWARD_TYPE == "partial" else float(full)), False
        out.append({"score": score, "full": float(full), "frac": frac, "truncated": float(truncated),
                    "masked": float(masked), "passed": r["passed"], "total": r["total"], "no_code": float(not code)})
    log = os.environ.get("REWARD_LOG")
    if log:
        t = round(time.time(), 1)
        with open(log, "a") as f:
            for info, text, o, r in zip(infos, solution_strs, out, res):
                f.write(json.dumps({"t": t, "id": info.get("id"), "split": info.get("split", "train"),
                                    "sha": hashlib.sha1(text.encode()).hexdigest(), "judge_error": r.get("error"),
                                    **o}) + "\n")
    return out
