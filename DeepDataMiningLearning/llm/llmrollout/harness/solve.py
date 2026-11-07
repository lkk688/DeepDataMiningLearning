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


def solve_one(instance, policy, config, traj_dir, a, pm):
    iid, t0 = instance["instance_id"], time.time()
    pdir = traj_dir / iid
    if pdir.exists():  # an unfinished earlier run of this problem
        pdir.rename(traj_dir / f"{iid}.partial-{int(time.time())}")
    attempts, kept = [], {}                                  # kept: attempt index -> (messages, extras) of stuck ones
    overrides = policy.agent_overrides()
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
                rec, got = run_fresh(instance, config, traj_dir, unit, {**overrides, "output_token_budget": nxt["budget"]}, pm)
                if got and rec.get("stuck"):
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
