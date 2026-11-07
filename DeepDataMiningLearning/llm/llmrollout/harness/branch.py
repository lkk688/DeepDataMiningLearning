#!/usr/bin/env python3
"""Continue cptool rollouts from their failure states: the branching workload (llmrollout workloads/branch.py).

A state is a prefix of a failed tools-on rollout (bin/cptool_run.sh output) at a point where the agent had something
to recover from:
  trunc   the user message that follows a turn cut off at max_tokens (cptool_env.TRUNCATED_MSG)
  error   the tool results of a turn whose bash output shows a failure (traceback, error, FAIL, a mismatch)
  stop    everything before the final assistant message of a rollout that stopped by itself with a wrong file
  stuck   where an online-graded rollout got stuck half-correct (cptool_env BudgetConfig.stuck_after_tokens records
          agent_stuck); taken from every rollout, solved ones too, so "continue" and "branch" start from the same state
  peak    the same stuck rollout, cut back to the turn that wrote its best-graded version (before it went astray)
  fresh_file  the peak state's /work (the best version in /work/solution.py) under a fresh conversation: the task
          and a note that an earlier attempt left its code there; whether the history matters or only the file
  The three online kinds get the same output budget left (the stuck point's tokens count as spent): they are three
  ways to go on from the moment the rollout got stuck.
Each state is replayed in a fresh sandbox: every tool call of the prefix is executed again in order (outputs
discarded), which rebuilds /work and the agent's tool state; then the agent continues from the prefix messages with
the remaining output budget (98,304 minus the prefix's assistant tokens, counted with the model's tokenizer as the
chat template renders them). The continuation is graded on all hidden tests like any rollout.

  states  <run dirs...> --rows <dataset jsonl...> --out states.jsonl --tokenizer <model>/tokenizer.json
          [--max-per-rollout 3] [--min-left 16384] [--problems ids] [--budget 98304] [--best-per-problem N]
          [--kinds trunc,error] [--limit N]
          (needs `tokenizers`)
          run dirs: harness outputs with K >= 2 (<dir>/<instance>/rollout_<k>/) or K = 1 (<dir>/<instance>/)
          --tokenizer: the model whose tokens the budget counts
          --budget: the harness's output_token_budget (65,536 for configs/cptool-api.yaml)
          --kinds: state kinds to keep (stop states rescued 0 of 304 in an earlier search, so trunc,error; or stuck)
          --limit: keep the first N states (in order of the run dirs and instances)
  run     --states states.jsonl --out results.jsonl -m 4 -w 48 [-c configs/cptool-api.yaml]
          appends one line per continuation; states already in --out are skipped (resumable). A state with
          budget_new (value_states.py: the branch-point value map) continues for that many output tokens instead
"""
import argparse, concurrent.futures, copy, glob, json, os, re, sys, threading, time, traceback
from collections import Counter
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BUDGET = 98304
_ERR = re.compile(r"Traceback|Error\b|\bFAIL|failed|Wrong|mismatch|expected|Timeout|timed out|Killed", re.I)
TRUNC_HEAD = "Your previous response was cut off at the length limit"
ONLINE_KINDS = {"stuck", "peak", "fresh_file"}
RESET_NOTE = ("An earlier attempt at this task left its code in /work/solution.py. It may be wrong or incomplete: check "
              "it against the problem, test it, and fix it or rewrite it. The answer is /work/solution.py.")


def online_points(msgs, reward):
    """[(kind, prefix length, reset_context)] of a rollout with agent_stuck: the stuck point, and the end of the turn
    that wrote the best version graded up to it (peak, and fresh_file replaying the same prefix)."""
    st = reward.get("agent_stuck")
    if not st:
        return []
    starts = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    curve = [c for c in reward.get("agent_curve") or [] if c[0] <= st["turn"]]
    pts = [("stuck", st["prefix_len"], False)]
    if curve:
        best = max(c[2] for c in curve)
        tb = next(c[0] for c in curve if c[2] == best)          # turn = assistant messages so far
        Lb = starts[tb] if tb < len(starts) else len(msgs)       # through that turn's tool results
        pts += [("peak", Lb, False), ("fresh_file", Lb, True)]
    return pts


def render_assistant(m):
    """The assistant tokens as the chat template renders them (= what the model generated for that turn)."""
    calls = ""
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        args = args if isinstance(args, str) else "".join(
            f"<parameter={k}>{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}</parameter>"
            for k, v in (args or {}).items())
        calls += f"<tool_call><function={fn.get('name')}>{args}</function></tool_call>"
    content = m.get("content") if isinstance(m.get("content"), str) else ""
    reasoning = m.get("reasoning_content") if isinstance(m.get("reasoning_content"), str) else ""
    return f"<think>{reasoning}</think>{content}{calls}<|im_end|>"


def load_rollouts(run_dirs, keep=None):
    for d in run_dirs:
        dirs = sorted(glob.glob(f"{d}/*/rollout_*")) or sorted(p for p in glob.glob(f"{d}/*/") if glob.glob(f"{p}*.traj.json"))
        for rd in dirs:
            rd = rd.rstrip("/")
            if keep is not None and Path(rd).parent.name not in keep:
                continue
            rf, tj = Path(rd) / "reward_extra_info.json", glob.glob(f"{rd}/*.traj.json")
            if not rf.exists() or not tj:
                continue
            t = json.load(open(tj[0]))
            yield {"dir": rd, "instance_id": t["instance_id"], "reward": json.load(open(rf)),
                   "exit": str(t["info"].get("exit_status", "")), "messages": t["trajs"]["main"]["messages"]}


def branch_points(msgs, exit_status, no_file):
    """[(kind, prefix length)] in order of appearance; a prefix always ends after a complete tool-result block or a
    user message, never inside one."""
    pts = []
    for i, m in enumerate(msgs):
        if m["role"] == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TRUNC_HEAD):
            pts.append(("trunc", i + 1))
        elif m["role"] == "tool" and (i + 1 == len(msgs) or msgs[i + 1]["role"] != "tool"):
            j = i
            while j > 0 and msgs[j - 1]["role"] == "tool":
                j -= 1
            block = [x for x in msgs[j:i + 1] if x.get("name") == "bash"]
            if any(_ERR.search(x["content"] if isinstance(x["content"], str) else json.dumps(x["content"])) for x in block):
                pts.append(("error", i + 1))
    if exit_status.startswith("Idle") and not no_file and msgs and msgs[-1]["role"] == "assistant":
        pts.append(("stop", len(msgs) - 1))
    return pts


def cmd_states(a):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    rows = {json.loads(l)["instance_id"]: json.loads(l) for f in a.rows for l in open(f)}
    keep = set(open(a.problems).read().split()) if a.problems else None
    n, kinds, out = Counter(), Counter(), open(a.out, "w")
    online_only = a.kinds <= ONLINE_KINDS
    failed = [r for r in load_rollouts(a.run_dirs, keep)
              if (r["reward"].get("agent_stuck") if online_only else not r["reward"].get("resolved"))
              and (keep is None or r["instance_id"] in keep)]
    if a.best_per_problem:  # branch only from the failed rollouts that came closest (best fraction of tests)
        by = {}
        for r in failed:
            by.setdefault(r["instance_id"], []).append(r)
        failed = [r for g in by.values()
                  for r in sorted(g, key=lambda r: -(r["reward"].get("frac") or 0))[:a.best_per_problem]]
    for r in failed:
        n["failed rollouts"] += 1
        msgs = r["messages"]
        used = [len(tok.encode(render_assistant(m)).ids) if m["role"] == "assistant" else 0 for m in msgs]
        pts = branch_points(msgs, r["exit"], bool(r["reward"].get("no_file"))) if not r["reward"].get("resolved") else []
        pts = [(k, L, False) for k, L in pts]
        on = online_points(msgs, r["reward"])
        stuck_spent = sum(used[:on[0][1]]) if on else None
        pts = sorted(pts + on, key=lambda p: p[1])
        pts = [p for p in pts if p[0] in a.kinds]
        # one state per kind, earliest first, and only where enough budget is left to recover
        seen, chosen = set(), []
        for kind, L, reset in pts:
            spent = stuck_spent if kind in ONLINE_KINDS else sum(used[:L])
            if kind in seen or a.budget - spent < a.min_left:
                continue
            seen.add(kind); chosen.append((kind, L, spent, reset))
        for kind, L, spent, reset in chosen[:a.max_per_rollout]:
            # the source run and rollout in the id, so states from several runs of one problem stay distinct
            rd = Path(r["dir"])
            src = rd.parent.parent.name if rd.name.startswith("rollout_") else rd.parent.name
            sid = f"{r['instance_id']}/{src}/{rd.name}/{kind}{L}"
            out.write(json.dumps({"state_id": sid, "kind": kind, "instance": rows[r["instance_id"]],
                                  "prefix": msgs[:L], "prefix_output_tokens": spent, "src": r["dir"],
                                  "src_frac": r["reward"].get("frac"), "src_no_file": r["reward"].get("no_file"),
                                  "src_exit": r["exit"].split(" - ")[0],
                                  "src_resolved": bool(r["reward"].get("resolved")), "reset_context": reset}) + "\n")
            kinds[kind] += 1
            n["states"] += 1
            if a.limit and n["states"] >= a.limit:
                print(dict(n), "states:", dict(kinds), "(limit)")
                return
    print(dict(n), "states:", dict(kinds))


_LOCK = threading.Lock()


def stuck_state(instance, messages, reward, src):
    """The stuck state of a finished online-graded rollout (its agent_stuck record): the prefix up to the stuck point,
    with the output tokens the harness counted there (exact, from the server's usage). None if it never got stuck."""
    st = reward.get("agent_stuck")
    if not st:
        return None
    L = st["prefix_len"]
    return {"state_id": f"{instance['instance_id']}/{Path(src).name}/stuck{L}", "kind": "stuck", "instance": instance,
            "prefix": messages[:L], "prefix_output_tokens": st["tokens"], "src": str(src),
            "src_frac": reward.get("frac"), "src_no_file": reward.get("no_file"), "src_resolved": bool(reward.get("resolved")),
            "reset_context": False}


def save_trajectory(save_dir, state, agent, status, reward, extra, n0):
    """A continuation in the harness's layout (<dir>/<instance>.traj.json + reward_extra_info.json), so the analysis
    reads branches and fresh rollouts alike; info records the state it started from."""
    d = Path(save_dir)
    d.mkdir(parents=True, exist_ok=True)
    iid = state["instance"]["instance_id"]
    outcome = "RewardError" if extra.get("error_category") else ("Pass" if reward == 1.0 else "Fail")
    data = {"instance_id": iid, "info": {"exit_status": f"{status} - {outcome}", "reward": reward,
                                         "branch_of": state["src"], "state_id": state["state_id"], "kind": state["kind"],
                                         "prefix_messages": n0, "prefix_output_tokens": state["prefix_output_tokens"]},
            "trajs": {"main": {"messages": agent.messages}}}
    (d / f"{iid}.traj.json").write_text(json.dumps(data))
    (d / "reward_extra_info.json").write_text(json.dumps(extra, indent=1, default=str))


def continue_one(state, k, config, out_path=None, save_dir=None, agent_overrides=None):
    """Replay `state` in a fresh sandbox and continue it; one record (to out_path when given). save_dir: also save the
    trajectory there; agent_overrides: agent config keys of this continuation (e.g. its output_token_budget)."""
    from mimoagent.agents.base import NonTerminatingException, TerminatingException
    from mimoagent.agents.factory import make_agent
    from mimoagent.environments.utils import make_dataset_env
    from mimoagent.models import get_model
    t0, env, agent, rec = time.time(), None, None, {"state_id": state["state_id"], "k": k}
    try:
        env = make_dataset_env(state["instance"], **config["environment"])
        env.setup_environment()
        agent_cfg = dict(config["agent"]); agent_type = agent_cfg.pop("type")
        agent_cfg["prefix_output_tokens"] = state["prefix_output_tokens"]
        agent_cfg["stuck_after_tokens"] = 0  # a continuation does not record branch points of its own
        agent_cfg.update(agent_overrides or {})
        model = get_model(config=copy.deepcopy(config["model"]))
        agent = make_agent(agent_type, model, env.env, **agent_cfg)
        prefix = copy.deepcopy(state["prefix"])
        replay_fail = 0
        for m in prefix:  # rebuild /work and the tool state
            for call in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
                if (call.get("function") or {}).get("name") == "fork":
                    continue  # the branch point itself (solve.py fork policy): nothing to rebuild
                try:
                    agent.execute_action(agent._parse_tool_call(call))
                except Exception:
                    replay_fail += 1
        if state.get("reset_context"):  # fresh_file: /work as rebuilt, a new conversation
            agent.messages = prefix[:2] + [{"role": "user", "content": RESET_NOTE}]
        else:
            agent.messages = prefix
        agent._steps_taken = sum(m["role"] == "assistant" for m in agent.messages)
        n0 = len(agent.messages)
        agent.extra_template_vars["task"] = state["instance"]["problem_statement"]
        online = getattr(agent, "online_check", None)
        if callable(online):
            online()  # grade the replayed file: the start of the continuation's curve
        status = "Idle"
        while True:  # BaseAgent.run without the priming messages
            try:
                if agent.step() is None:
                    break
                agent.after_step()
            except NonTerminatingException as e:
                agent.add_message("user", str(e)); agent.after_step()
            except TerminatingException as e:
                agent.add_message("user", str(e)); status = type(e).__name__; break
        close = getattr(agent, "close", None)
        if callable(close):
            close()
        restore = getattr(agent, "restore_best", None)
        if callable(restore):
            restore()
        env.attach_rollout(agent=agent)  # agent stats (curve, harness events) go into the reward extras
        reward, _, extra = env.calculate_reward()
        if save_dir:
            save_trajectory(save_dir, state, agent, status, reward, extra, n0)
        rec.update(reward=reward, frac=extra.get("frac"), no_file=extra.get("no_file"), exit=status,
                   infra=bool(extra.get("error_category")),
                   curve=extra.get("agent_curve"), restored_best=extra.get("agent_restored_best"),
                   events=extra.get("agent_harness_events"),
                   replay_fail=replay_fail, out_tokens=agent.model.token_stats.output_tokens if hasattr(agent.model, "token_stats") else None,
                   continuation=agent.messages[n0:])
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
    finally:
        if env is not None:
            try:
                env.cleanup()
            except Exception:
                pass
    rec["seconds"] = round(time.time() - t0, 1)
    if out_path:
        with _LOCK, open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def cmd_run(a):
    import cptool_env
    cptool_env.register()
    from mimoagent.run.extra.batch import load_configs
    config = load_configs([Path(a.config)])[0][1]
    states = [json.loads(l) for l in open(a.states)]
    done = Counter()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            if "error" not in r:
                done[r["state_id"]] += 1
    jobs = [(s, k) for s in states for k in range(done[s["state_id"]], s.get("m", a.m))]  # a state's own m first
    print(f"{len(states)} states x {a.m}: {len(jobs)} continuations to run", flush=True)
    ok = Counter()
    with concurrent.futures.ThreadPoolExecutor(a.w) as ex:
        # a state's budget_new (value_states.py): its continuations get prefix + budget_new output tokens
        run = lambda j: continue_one(j[0], j[1], config, a.out, agent_overrides={  # noqa: E731
            "output_token_budget": j[0]["prefix_output_tokens"] + j[0]["budget_new"]} if "budget_new" in j[0] else None)
        for i, rec in enumerate(ex.map(run, jobs)):
            ok["error" if "error" in rec else ("solved" if rec.get("reward") == 1.0 else "failed")] += 1
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} {dict(ok)}", flush=True)
    print("CPTOOL_BRANCH_DONE", dict(ok), flush=True)
    cptool_env.graders.close_all()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states"); s.add_argument("run_dirs", nargs="+"); s.add_argument("--rows", nargs="+", required=True)
    s.add_argument("--out", required=True); s.add_argument("--max-per-rollout", type=int, default=3)
    s.add_argument("--tokenizer", required=True, help="tokenizer.json of the model that wrote the rollouts")
    s.add_argument("--limit", type=int, default=0, help="keep the first N states (0 = all)")
    s.add_argument("--min-left", type=int, default=16384); s.add_argument("--problems")
    s.add_argument("--budget", type=int, default=BUDGET)
    s.add_argument("--kinds", type=lambda v: set(v.split(",")), default={"trunc", "error", "stop"})
    s.add_argument("--best-per-problem", type=int, default=0, help="keep only the N failed rollouts per problem with "
                   "the highest fraction of tests passed (0 = all)")
    r = sub.add_parser("run"); r.add_argument("--states", required=True); r.add_argument("--out", required=True)
    r.add_argument("-m", type=int, default=4); r.add_argument("-w", type=int, default=48)
    r.add_argument("-c", "--config", default=os.path.join(HERE, "configs/cptool-api.yaml"))
    a = ap.parse_args()
    cmd_states(a) if a.cmd == "states" else cmd_run(a)


if __name__ == "__main__":
    main()
