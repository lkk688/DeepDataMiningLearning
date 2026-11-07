#!/usr/bin/env python3
"""States for the branch-point value map: where in a rollout is a branch worth its tokens?

Takes finished online-graded rollouts (e.g. the first attempt of every problem in a solve run) and cuts each at the
events below. Every event is decided from the prefix alone (what a runtime policy would see, with the online grader
as the oracle it already is for stuck points), so the source rollout's own continuation is one more sample from the
state, like the m new ones that `branch.py run` adds.

  start        the task only (system + user message): a fresh rollout, the baseline
  t16k         the first turn boundary past 16,384 output tokens: an arbitrary point, the control
  commit       right before the turn that first writes the answer file: exploration done, approach not yet written
  first_test   after the first bash results that follow the first write: the first feedback on the code
  first_error  after the first bash results past the first write that show a failure (traceback, mismatch, ...)
  rewrite      right before a later turn that writes the answer file whole again: the agent changes its approach
  peak         when the online grade first drops below its best so far: cut back to the end of the best turn
  stuck        the stuck point (agent_stuck, cptool_env BudgetConfig.stuck_*)
Events at the same cut of a rollout become one state with several kinds. A state is kept only if the source had not
passed before it, its prefix used at most `--max-prefix` output tokens (so the source's own continuation had at least
`--new` tokens of its 65,536-token budget left), and it is not the start cut (commit with no turn before it).

Each state gets `budget_new` (`branch.py run` gives a continuation prefix + budget_new output tokens), `m` (how many
new continuations `branch.py run` adds: --m, or --m-start for start states, whose problems already have a source
rollout from every traj dir) and the source's outcome within budget_new new tokens (`orig_solved`, `orig_new_tokens`),
counted like the prefix: the assistant tokens as the chat template renders them. --control-per-problem keeps that many
states (at random, seeded) whose only kind is t16k per problem.

  value_states.py <traj dirs...> --rows rows.jsonl --tokenizer tokenizer.json --out states.jsonl [--new 32768]
      [--max-prefix 32768] [--glob '*/a00_fresh'] [--answer /work/solution.py] [--m 2] [--m-start 1]
      [--control-per-problem 1]
"""
import argparse, glob, json, os, random, sys
from collections import Counter
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from branch import _ERR, render_assistant  # noqa: E402

KINDS = ("start", "t16k", "commit", "first_test", "first_error", "rewrite", "peak", "stuck")


def writes_answer(m, answer):
    """Whether assistant message m writes the answer file whole (the write tool)."""
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        if fn.get("name") == "write" and (args or {}).get("file_path") == answer and "content" in (args or {}):
            return True
    return False


def tool_blocks(msgs):
    """[(first, end)] of every run of tool messages: msgs[first:end]."""
    out, i = [], 0
    while i < len(msgs):
        if msgs[i]["role"] == "tool":
            j = i
            while j < len(msgs) and msgs[j]["role"] == "tool":
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


def text(m):
    return m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))


def event_cuts(msgs, reward, used, answer):
    """{kind: prefix length}: where each event happens first (a cut always ends before an assistant message)."""
    starts = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    cum = [0]
    for u in used:
        cum.append(cum[-1] + u)                                   # cum[L] = output tokens of msgs[:L]
    cuts = {"start": 2}
    t = next((i for i in starts if cum[i] >= 16384), None)
    if t is not None:
        cuts["t16k"] = t
    w = [i for i in starts if writes_answer(msgs[i], answer)]
    if w:
        cuts["commit"] = w[0]
        bash_blocks = [(a, b) for a, b in tool_blocks(msgs) if a > w[0] and any(x.get("name") == "bash" for x in msgs[a:b])]
        if bash_blocks:
            cuts["first_test"] = bash_blocks[0][1]
        err = next((b for a, b in bash_blocks if any(x.get("name") == "bash" and _ERR.search(text(x)) for x in msgs[a:b])), None)
        if err is not None:
            cuts["first_error"] = err
        if len(w) > 1:
            cuts["rewrite"] = w[1]
    curve, best = reward.get("agent_curve") or [], None
    for c in curve:                                               # [turn, tokens, frac, sha]
        if best is not None and c[2] < best[2]:
            tb = best[0]                                          # turns = assistant messages so far
            cuts["peak"] = starts[tb] if tb < len(starts) else len(msgs)
            break
        if best is None or c[2] > best[2]:
            best = c
    st = reward.get("agent_stuck")
    if st:
        cuts["stuck"] = st["prefix_len"]
    return cuts, cum


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traj_dirs", nargs="+"); ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--new", type=int, default=32768, help="output tokens of every continuation from a state")
    ap.add_argument("--max-prefix", type=int, default=32768)
    ap.add_argument("--glob", default="*/a00_fresh", help="rollout dirs under each traj dir")
    ap.add_argument("--answer", default="/work/solution.py")
    ap.add_argument("--m", type=int, default=2); ap.add_argument("--m-start", type=int, default=1)
    ap.add_argument("--control-per-problem", type=int, default=0, help="t16k-only states kept per problem (0 = all)")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    rows = {json.loads(l)["instance_id"]: json.loads(l) for f in a.rows for l in open(f)}
    n, kinds, states = Counter(), Counter(), []
    for td in a.traj_dirs:
        for rd in sorted(glob.glob(os.path.join(td, a.glob))):
            tj, rf = glob.glob(f"{rd}/*.traj.json"), Path(rd) / "reward_extra_info.json"
            if not tj or not rf.exists():
                continue
            t, reward = json.load(open(tj[0])), json.load(open(rf))
            msgs, iid = t["trajs"]["main"]["messages"], t["instance_id"]
            solved = str(t["info"].get("exit_status", "")).endswith("Pass") and reward.get("resolved") is True
            used = [len(tok.encode(render_assistant(m)).ids) if m["role"] == "assistant" else 0 for m in msgs]
            cuts, cum = event_cuts(msgs, reward, used, a.answer)
            last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            n["rollouts"] += 1
            by_cut = {}
            for k, L in cuts.items():
                if k != "start" and L <= 2:
                    continue                                      # the same as a fresh rollout
                if L > last or cum[L] > a.max_prefix:
                    n[f"skip {k}"] += 1
                    continue
                by_cut.setdefault(L, []).append(k)
            for L, ks in sorted(by_cut.items()):
                new = cum[-1] - cum[L]                            # the source's own continuation from this cut
                src = f"{Path(td).name}/{Path(rd).name}"
                states.append({
                    "state_id": f"{iid}/{src}/L{L}", "kind": "+".join(sorted(ks, key=KINDS.index)), "kinds": ks,
                    "instance": rows[iid], "prefix": msgs[:L], "prefix_output_tokens": cum[L], "budget_new": a.new,
                    "src": rd, "src_resolved": solved, "src_frac": reward.get("frac"), "reset_context": False,
                    "orig_solved": bool(solved and new <= a.new), "orig_new_tokens": min(new, a.new) if not solved else new,
                    "turn": sum(m["role"] == "assistant" for m in msgs[:L]),
                    "m": a.m_start if ks == ["start"] else a.m})
    if a.control_per_problem:
        ctl = {}
        for s in states:
            if s["kinds"] == ["t16k"]:
                ctl.setdefault(s["instance"]["instance_id"], []).append(s["state_id"])
        rng, keep = random.Random(0), set()
        for ids in ctl.values():
            keep.update(rng.sample(ids, min(len(ids), a.control_per_problem)))
        states = [s for s in states if s["kinds"] != ["t16k"] or s["state_id"] in keep]
    with open(a.out, "w") as out:
        for s in states:
            out.write(json.dumps(s) + "\n")
            for k in s["kinds"]:
                kinds[k] += 1
    n["states"], n["continuations"] = len(states), sum(s["m"] for s in states)
    print(dict(n)); print("states per kind:", dict(kinds))


if __name__ == "__main__":
    main()
