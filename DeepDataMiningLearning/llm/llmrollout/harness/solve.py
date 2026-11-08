#!/usr/bin/env python3
"""Solve every problem of a dataset under a rollout policy (policies.py): the `solve` workload of llmrollout.

Each problem gets `problem_budget` output tokens. Its attempts (fresh rollouts, or branches from an earlier attempt's
stuck state) run one after another until one passes every hidden test, as the policy decides; problems run `-w` at a
time. Every attempt is graded online (the harness config needs online_grade and stop_on_pass, as
configs/cptool-online.yaml), so a solved attempt's tokens are its tokens to the first passing version, and
P(solved within T tokens) is exact for every T up to the budget.

Output:
  <traj dir>/<instance>/a<NN>_<kind>/   every attempt's trajectory in the harness layout (<instance>.traj.json with
                                        every message, reward_extra_info.json with the online-grading curve, and for
                                        fresh rollouts instance.log and agent_msgs/); policy.json, results.jsonl
  --attempts   one line per attempt: problem, attempt, kind, parent, out_tokens (new tokens), solved, frac, exit,
               stuck, seconds, error
  --problems   one line per problem: solved, tokens_to_solve, spent, attempts, kinds (the report reads these)
A problem already in --problems is skipped, so a run resumes; an unfinished problem starts again (its partial
attempts are moved aside to <instance>.partial-<time> and dropped from --attempts). An attempt that ends on a failed model query while the server
no longer answers /health stops the run (exit code 3) instead of being scored: no problem row is written for the
problems in flight, so a rerun after a server crash redoes them.

  cd $MIMOAGENT && uv run --no-sync python <llmrollout>/harness/solve.py --rows rows.jsonl -c cptool-online.yaml \
      --policy '{"name": "branch_at_stuck", "problem_budget": 131072}' --traj-dir out/traj --attempts a.jsonl \
      --problems p.jsonl -w 32
"""
import argparse, concurrent.futures, copy, json, os, sys, threading, time, traceback, urllib.request
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policies import Policy, next_attempt  # noqa: E402

_LOCK = threading.Lock()
_DOWN = threading.Event()                                    # the model server stopped answering


class ServerDown(RuntimeError):
    pass


def server_up(tries=3, wait_s=10) -> bool:
    """Whether the model server ($OPENAI_BASE_URL without /v1) answers /health."""
    url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/").removesuffix("/v1") + "/health"
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - down or refusing
            pass
        if i + 1 < tries:
            time.sleep(wait_s)
    return False


def append(path, row):
    with _LOCK, open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read_attempt(d: Path, iid: str):
    """(messages, reward extras, exit status) of a finished attempt directory, or None."""
    rf, tj = d / "reward_extra_info.json", d / f"{iid}.traj.json"
    if not rf.exists() or not tj.exists():
        return None
    t = json.load(open(tj))
    return t["trajs"]["main"]["messages"], json.load(open(rf)), str(t["info"].get("exit_status", ""))


def run_fresh(instance, config, traj_dir, unit, overrides, pm):
    from mimoagent.run.extra.batch import process_instance
    cfg = copy.deepcopy(config)
    cfg["agent"].update(overrides)
    process_instance(instance, traj_dir, "results.jsonl", cfg, pm, unit_id=unit)
    got = read_attempt(traj_dir / unit, instance["instance_id"])
    if got is None:
        return {"error": "no reward (see instance.log)"}, None
    msgs, extra, exit_status = got
    rec = {"out_tokens": extra.get("agent_output_tokens") or 0, "solved": extra.get("resolved") is True,
           "frac": extra.get("frac"), "exit": exit_status, "stuck": extra.get("agent_stuck"),
           "curve": extra.get("agent_curve")}
    if extra.get("error_category"):
        rec["error"] = f"reward error: {extra['error_category']}"
    return rec, (msgs, extra)


def run_branch(instance, config, traj_dir, unit, overrides, parent_dir, parent_msgs, parent_extra, budget, k):
    import branch
    state = branch.stuck_state(instance, parent_msgs, parent_extra, parent_dir)
    ov = {**overrides, "output_token_budget": state["prefix_output_tokens"] + budget}
    r = branch.continue_one(state, k, config, save_dir=traj_dir / unit, agent_overrides=ov)
    if "error" in r:
        return {"error": r["error"], "out_tokens": 0}
    return {"out_tokens": r.get("out_tokens") or 0, "solved": r.get("reward") == 1.0, "frac": r.get("frac"),
            "exit": f"{r.get('exit')} - {'Pass' if r.get('reward') == 1.0 else 'Fail'}", "stuck": None,
            "curve": r.get("curve"), "prefix_output_tokens": state["prefix_output_tokens"],
            **({"error": "reward error"} if r.get("infra") else {})}


def run_fork(instance, config, traj_dir, unit, policy, msgs, extra, rec, spent):
    """The branches of a fresh attempt that ended on a fork call: one continuation per approach, each in its own
    sandbox with FORK_BRANCH_MSG as the fork tool's result, all at once, the budget left split evenly. Counted as if
    run one after another in the model's order: the attempt's tokens run up to the first branch that passes."""
    import branch, cptool_env
    f = extra["agent_fork"]
    P, k = rec["out_tokens"], len(f["approaches"])
    each = min((policy.problem_budget - spent - P) // k, policy.attempt_budget - P)
    rec["fork"] = {**f, "branch_budget": each}
    if each < policy.min_attempt:
        rec["fork"]["skipped"] = "too little budget left"
        return rec
    L = f["prefix_len"]
    tail = []                                                # the tool results of the fork turn
    for m in msgs[L:]:
        if m["role"] != "tool":
            break
        tail.append(m)
    ov = {**policy.agent_overrides(), "output_token_budget": P + each}   # the harness config's tools: no fork

    def one(j):
        others = "\n".join(f"- {x}" for i, x in enumerate(f["approaches"]) if i != j)
        note = cptool_env.FORK_BRANCH_MSG.format(k=k, i=j + 1, approach=f["approaches"][j], others=others, budget=each)
        prefix = msgs[:L] + [{**m, "content": note} if m.get("name") == "fork" else m for m in tail]
        state = {"state_id": f"{unit}/b{j}", "kind": "fork", "instance": instance, "prefix": prefix,
                 "prefix_output_tokens": P, "src": str(traj_dir / unit), "src_frac": extra.get("frac"),
                 "src_resolved": False, "reset_context": False}
        return branch.continue_one(state, j, config, save_dir=traj_dir / f"{unit}_b{j}", agent_overrides=ov)

    with concurrent.futures.ThreadPoolExecutor(k) as ex:
        kids = list(ex.map(one, range(k)))
    if any(str(r.get("exit", "")).startswith("ModelQueryError") for r in kids) and not server_up():
        _DOWN.set()
        raise ServerDown(f"{unit}: model server down")
    cum, first = P, None
    for j, r in enumerate(kids):
        cum += r.get("out_tokens") or 0
        if r.get("reward") == 1.0:
            first = j
            break
    rec.update(out_tokens=cum, solved=first is not None, exit=f"Fork - {'Pass' if first is not None else 'Fail'}",
               fork_tokens_all=P + sum(r.get("out_tokens") or 0 for r in kids),
               branches=[{"approach": f["approaches"][j], "solved": r.get("reward") == 1.0, "out_tokens": r.get("out_tokens"),
                          "frac": r.get("frac"), "exit": r.get("exit"), "error": r.get("error"), "infra": r.get("infra")}
                         for j, r in enumerate(kids)])
    if all(r.get("error") or r.get("infra") for r in kids):
        rec["error"] = "every branch failed to run"
    return rec


def solve_one(instance, policy, config, traj_dir, a, pm):
    iid, t0 = instance["instance_id"], time.time()
    if policy.fork_hint:                                     # the task says when to fork (branches inherit it)
        import cptool_env
        instance = {**instance, "problem_statement": instance["problem_statement"] + "\n\n" + cptool_env.FORK_HINT}
    pdir = traj_dir / iid
    if pdir.exists():  # an unfinished earlier run of this problem
        pdir.rename(traj_dir / f"{iid}.partial-{int(time.time())}")
    attempts, kept, notes = [], {}, []                       # kept: attempt index -> (messages, extras) of stuck ones
    overrides = policy.agent_overrides()
    if policy.fork_tool():                                   # fork: the model may split an attempt
        overrides["tools"] = list(config["agent"]["tools"]) + [policy.fork_tool()]
    while True:
        if _DOWN.is_set():
            raise ServerDown(iid)
        nxt = next_attempt(policy, attempts)
        if nxt is None:
            break
        i, spent = len(attempts), sum(x.get("out_tokens") or 0 for x in attempts)
        unit = f"{iid}/a{i:02d}_{nxt['kind']}"
        t1 = time.time()
        try:
            if nxt["kind"] == "fresh":
                inst = instance
                if notes:                                    # restart_notes: what the failed attempts learned
                    import cptool_env
                    head = cptool_env.NOTES_OBJ_HEAD if policy.notes_style == "objective" else cptool_env.NOTES_HEAD
                    inst = {**inst, "problem_statement": inst["problem_statement"] + "\n\n" + head
                            + "".join(f"\n\nAttempt {j + 1}:\n{n}" for j, n in enumerate(notes))}
                if policy.budget_hint:                       # this attempt's budget, in its task
                    import cptool_env
                    hint = cptool_env.BUDGET_HINT.format(budget=nxt["budget"], readout=(
                        " You will be told how much remains as you go." if policy.budget_readout else ""))
                    inst = {**inst, "problem_statement": inst["problem_statement"] + "\n\n" + hint}
                rec, got = run_fresh(inst, config, traj_dir, unit, {**overrides, "output_token_budget": nxt["budget"]}, pm)
                if got:
                    for key in ("agent_side_calls", "agent_notes"):
                        if got[1].get(key):
                            rec[key[len("agent_"):]] = got[1][key]
                    rec["compressed_turns"] = len(got[1].get("agent_compressed") or [])
                    if policy.restart_notes and not rec.get("solved") and got[1].get("agent_notes"):
                        notes.append(got[1]["agent_notes"])
                if got and got[1].get("agent_fork") and not rec.get("error"):
                    rec = run_fork(instance, config, traj_dir, unit, policy, got[0], got[1], rec, spent)
                elif got and rec.get("stuck"):
                    kept[i] = got
            else:
                msgs, extra = kept[nxt["parent"]]
                parent_dir = traj_dir / f"{iid}/a{nxt['parent']:02d}_fresh"
                rec = run_branch(instance, config, traj_dir, unit, overrides, parent_dir, msgs, extra, nxt["budget"], i)
        except Exception as e:  # noqa: BLE001 - recorded; the policy goes on with the next attempt
            rec = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:], "out_tokens": 0}
        rec.update(problem=iid, attempt=i, kind=nxt["kind"], parent=nxt.get("parent"), budget=nxt["budget"],
                   spent_before=spent, dir=unit, seconds=round(time.time() - t1, 1))
        rec.setdefault("solved", False)
        if rec.get("branches"):                              # a fresh attempt that forked (fork policy)
            rec["kind"] = "fork"
        if str(rec.get("exit", "")).startswith("ModelQueryError") and not server_up():
            _DOWN.set()
            raise ServerDown(f"{iid} attempt {i}: model server down")
        attempts.append(rec)
        append(a.attempts, rec)
    cum, to_solve = 0, None
    for x in attempts:
        cum += x.get("out_tokens") or 0
        if x.get("solved"):
            to_solve = cum
            break
    row = {"problem": iid, "policy": policy.name, "solved": to_solve is not None, "tokens_to_solve": to_solve,
           "spent": sum(x.get("out_tokens") or 0 for x in attempts), "attempts": len(attempts),
           "kinds": [x["kind"] for x in attempts], "solved_by": next((x["kind"] for x in attempts if x.get("solved")), None),
           "errors": sum(bool(x.get("error")) for x in attempts), "seconds": round(time.time() - t0, 1)}
    append(a.problems, row)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True); ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--policy", required=True, help="Policy fields as JSON (policies.py)")
    ap.add_argument("--traj-dir", required=True); ap.add_argument("--attempts", required=True)
    ap.add_argument("--problems", required=True); ap.add_argument("-w", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke tests)")
    a = ap.parse_args()
    import cptool_env
    cptool_env.register()
    from mimoagent.run.extra.batch import load_configs
    from mimoagent.run.extra.utils.batch_progress import RunBatchProgressManager
    config = load_configs([Path(a.config)])[0][1]
    for k in ("online_grade", "stop_on_pass"):
        if not config["agent"].get(k):
            sys.exit(f"the harness config needs agent.{k}: true (P(solved within T) needs the first passing version)")
    policy = Policy(**json.loads(a.policy))
    traj_dir = Path(a.traj_dir).resolve()
    traj_dir.mkdir(parents=True, exist_ok=True)
    (traj_dir / "policy.json").write_text(json.dumps({"policy": policy.to_dict(), "harness_config": str(a.config),
                                                      "agent": config["agent"]}, indent=1, default=str))
    rows = [json.loads(l) for l in open(a.rows)][: a.limit or None]
    done = {json.loads(l)["problem"] for l in open(a.problems)} if os.path.exists(a.problems) else set()
    todo = [r for r in rows if r["instance_id"] not in done]
    if os.path.exists(a.attempts):                           # attempts of unfinished problems are redone
        keep = [l for l in open(a.attempts) if json.loads(l)["problem"] in done]
        Path(a.attempts).write_text("".join(keep))
    print(f"policy {policy.to_dict()}\n{len(rows)} problems, {len(done)} done, {len(todo)} to solve, -w {a.w}", flush=True)
    pm = RunBatchProgressManager(len(todo) * policy.max_attempts)
    n, solved = 0, 0
    with concurrent.futures.ThreadPoolExecutor(a.w) as ex:
        futs = [ex.submit(solve_one, r, policy, config, traj_dir, a, pm) for r in todo]
        for f in concurrent.futures.as_completed(futs):
            try:
                row = f.result()
            except ServerDown as e:
                print(f"{time.strftime('%H:%M:%S')} {e}: stopping", flush=True)
                _DOWN.set()
                ex.shutdown(wait=True, cancel_futures=True)
                break
            n += 1; solved += row["solved"]
            print(f"{time.strftime('%H:%M:%S')} {n}/{len(todo)} {row['problem']} solved={row['solved']} "
                  f"tokens={row['tokens_to_solve'] or row['spent']} attempts={row['kinds']}  ({solved} solved)", flush=True)
    cptool_env.graders.close_all()
    if _DOWN.is_set():
        print("LLMROLLOUT_SOLVE_SERVER_DOWN", {"problems": n, "solved": solved}, flush=True)
        sys.exit(3)
    print("LLMROLLOUT_SOLVE_DONE", {"problems": n, "solved": solved}, flush=True)


if __name__ == "__main__":
    main()
