"""Per-turn features of finished cptool rollouts, for a "will this trajectory still succeed" estimator.

Sources: the online-graded run (agent_curve in reward_extra_info) and the offline snapshot curves of teacher rollouts.
One row per (rollout, assistant turn), the state after that turn's tool results:
  tok        output tokens so far            ctx      context size so far (chars / 3.2, approx tokens)
  frac       hidden-test fraction of the current file, best, turns since the best improved, versions so far
  ex_frac    the last public-examples result the model saw (k/n examples passed; -1 = never ran)
  err3, err  bash outputs with an error in the last 3 turns / so far;  trunc  turns cut at max_tokens so far
  y          the answer reaches a full pass after this turn (what continuing would give, stop-on-pass)
stdlib only:
  python3 -I analysis/turn_features.py --online <run>/agent_online --snapshots <snapshots>/curves.jsonl > turns.jsonl
"""
import glob, json, re, sys
from pathlib import Path

ERR = re.compile(r"Traceback|Error\b|\bFAIL|failed|Wrong|mismatch|Timeout|timed out|Killed", re.I)
EX = re.compile(r"(\d+)/(\d+) examples passed")
TRUNC = "Your previous response was cut off at the length limit"


def text(m):
    c = m.get("content")
    c = c if isinstance(c, str) else json.dumps(c or "")
    r = m.get("reasoning_content") if isinstance(m.get("reasoning_content"), str) else ""
    calls = json.dumps(m.get("tool_calls") or []) if m.get("tool_calls") else ""
    return c + r + calls


def rows_of(pid, src, msgs, frac_at, tok_at, final_ok, kind):
    """frac_at(t) -> (frac, sha) after assistant turn t (1-based); tok_at(t) -> output tokens after turn t."""
    out, t, ctx, best, best_t, shas, ex, errs, trunc, err_turn = [], 0, 0, 0.0, 0, set(), -1.0, 0, 0, []
    fr_seq = []
    n_asst = sum(m["role"] == "assistant" for m in msgs)
    for i, m in enumerate(msgs):
        ctx += len(text(m))
        if m["role"] == "tool" and isinstance(m.get("content"), str):
            if ERR.search(m["content"]):
                errs += 1; err_turn.append(t)
            g = EX.findall(m["content"])
            if g:
                k, n = map(int, g[-1]); ex = k / n if n else -1.0
        if m["role"] == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TRUNC):
            trunc += 1
        if m["role"] == "assistant":
            t += 1
        # emit at the end of a turn: next message is an assistant message (or the end)
        nxt = msgs[i + 1]["role"] if i + 1 < len(msgs) else None
        if t and nxt in ("assistant", None) and (not out or out[-1]["turn"] != t):
            f, sha = frac_at(t)
            fr_seq.append(f)
            if sha:
                shas.add(sha)
            if f > best + 1e-9:
                best, best_t = f, t
            out.append({"pid": pid, "src": src, "kind": kind, "turn": t, "n_turns": n_asst, "tok": tok_at(t),
                        "ctx": int(ctx / 3.2), "frac": f, "best": best, "since_best": t - best_t,
                        "versions": len(shas), "has_file": bool(sha), "ex_frac": ex,
                        "err3": sum(1 for x in err_turn if x > t - 3), "err": errs, "trunc": trunc})
    # label: a full pass at a later turn
    for j, r in enumerate(out):
        r["y"] = int(any(x >= 1.0 - 1e-9 for x in fr_seq[j + 1:]))
        r["solved_now"] = int(fr_seq[j] >= 1.0 - 1e-9)
        r["final"] = int(final_ok)
    return out


def online(D):
    for f in sorted(glob.glob(str(D / "*/rollout_*/reward_extra_info.json"))):
        rd = Path(f).parent
        e = json.load(open(f)); tj = glob.glob(str(rd / "*.traj.json"))
        if not tj:
            continue
        msgs = json.load(open(tj[0]))["trajs"]["main"]["messages"]
        curve = e.get("agent_curve") or []
        # output tokens per turn: assistant chars scaled to the recorded total
        lens = [len(text(m)) for m in msgs if m["role"] == "assistant"]
        total, s, cum = e.get("agent_output_tokens") or 0, sum(lens) or 1, []
        acc = 0
        for L in lens:
            acc += L; cum.append(int(total * acc / s))
        # online checks run at turn index = assistant messages so far; exact tokens there override the estimate
        exact = {c[0]: c[1] for c in curve}

        def frac_at(t, curve=curve):
            f, sha = 0.0, ""
            for c in curve:
                if c[0] <= t:
                    f, sha = c[2], c[3]
            return f, sha

        def tok_at(t, cum=cum, exact=exact):
            return exact.get(t, cum[t - 1] if t - 1 < len(cum) else (cum[-1] if cum else 0))

        yield from rows_of(rd.parent.name, str(rd), msgs, frac_at, tok_at, e.get("resolved"), "online")


def snapshot(path):
    for l in open(path):
        r = json.loads(l)
        if "error" in r or not r.get("steps"):
            continue
        tj = glob.glob(r["src"] + "/*.traj.json")
        if not tj:
            continue
        msgs = json.load(open(tj[0]))["trajs"]["main"]["messages"]
        idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        by_msg = {s["turn"]: s for s in r["steps"]}          # snapshot turn = message index of the assistant turn
        steps = [by_msg.get(i) for i in idx]

        def frac_at(t, steps=steps):
            s = steps[t - 1] if t - 1 < len(steps) else None
            return (s["frac"], "" if s.get("no_file") else s.get("sha1", "")) if s else (0.0, "")

        def tok_at(t, steps=steps):
            s = steps[t - 1] if t - 1 < len(steps) else None
            return s["tokens"] if s else 0

        yield from rows_of(r["instance_id"], r["src"], msgs, frac_at, tok_at, r["final"]["resolved"], "teacher")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", help="an online-graded agent run (agent_<label>/ with <instance>/rollout_<k>/)")
    ap.add_argument("--snapshots", help="harness/snapshot.py curves.jsonl of teacher rollouts")
    a = ap.parse_args()
    n = 0
    for gen in ([online(Path(a.online))] if a.online else []) + ([snapshot(a.snapshots)] if a.snapshots else []):
        for row in gen:
            sys.stdout.write(json.dumps(row) + "\n"); n += 1
    print(n, "rows", file=sys.stderr)
