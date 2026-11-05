#!/usr/bin/env python3
"""How good was a trajectory along the way? Replays finished cptool rollouts in fresh sandboxes and grades the answer
file after every assistant turn, giving each rollout a curve: hidden-test pass fraction vs output tokens spent.

Used offline to decide when a rollout is worth continuing, pruning or branching: how often a rollout that ends
wrong was right (or nearly) earlier, how early the curve predicts the outcome, and how many tokens pruning saves.
The grader is the reward oracle of RL data generation, so using it for these decisions never shows the model the
hidden tests.

Replay: write and edit calls are re-run in order; a bash call is re-run only when its command mentions the answer file
(tests that only read it do not change it, and are the slow part). After each assistant turn /work/solution.py is read;
a version not seen before is graded on every hidden test (per-test mode, as the reward), identical versions once.

  python snapshot.py <run dirs...> --rows <dataset jsonl> --tokenizer <model>/tokenizer.json --out curves.jsonl
      [--problems ids.txt] [--limit N] [-w 16] [-c configs/cptool-api.yaml]
  run dirs: harness outputs with K >= 2 (<dir>/<instance>/rollout_<k>/) or K = 1 (<dir>/<instance>/)
  (in mimoagent's uv environment, with `tokenizers`; the judge pool size is CPTOOL_JUDGES)

One line per rollout: instance_id, src, final {resolved, frac}, total output tokens, and steps
[{turn, tokens (cumulative output tokens after the turn), frac, passed, total, no_file, sha1}].
"""
import argparse, base64, concurrent.futures, copy, hashlib, json, os, sys, threading, time, traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from branch import load_rollouts, render_assistant  # noqa: E402

ANSWER = "/work/solution.py"
_LOCK = threading.Lock()
_GRADES: dict = {}          # (instance, sha1) -> grade, shared across rollouts of one problem


def touches_answer(call) -> bool:
    fn = call.get("function") or {}
    if fn.get("name") in ("write", "edit"):
        return True
    args = fn.get("arguments")
    return fn.get("name") == "bash" and "solution.py" in (args if isinstance(args, str) else json.dumps(args or {}))


def read_answer(env) -> bytes:
    out = str(env.execute(f"test -f {ANSWER} && base64 {ANSWER} || echo __NOFILE__", timeout=120).get("output", ""))
    return b"" if "__NOFILE__" in out else base64.b64decode("".join(out.split()))


def grade(instance, code: bytes) -> dict:
    import cptool_env
    key = (instance["instance_id"], hashlib.sha1(code).hexdigest())
    with _LOCK:
        if key in _GRADES:
            return _GRADES[key]
    reward, _, extra = cptool_env.grade_solution(instance["cp_set"], instance["cp_id"], code, instance.get("func_name"))
    g = {"frac": extra.get("frac", 0.0), "passed": extra.get("passed", 0), "total": extra.get("total", 0),
         "no_file": extra.get("no_file", not code.strip()), "sha1": key[1][:12], "resolved": reward == 1.0}
    with _LOCK:
        _GRADES[key] = g
    return g


def curve_one(r, instance, config, tok, out_path):
    from mimoagent.agents.factory import make_agent
    from mimoagent.environments.utils import make_dataset_env
    from mimoagent.models import get_model
    t0, env, rec = time.time(), None, {"instance_id": r["instance_id"], "src": r["dir"],
                                       "final": {"resolved": bool(r["reward"].get("resolved")), "frac": r["reward"].get("frac")}}
    try:
        env = make_dataset_env(instance, **config["environment"])
        env.setup_environment()
        agent_cfg = dict(config["agent"]); agent_type = agent_cfg.pop("type")
        agent = make_agent(agent_type, get_model(config=copy.deepcopy(config["model"])), env.env, **agent_cfg)
        steps, spent, last, replay_fail = [], 0, None, 0
        for i, m in enumerate(r["messages"]):
            if m["role"] != "assistant":
                continue
            spent += len(tok.encode(render_assistant(m)).ids)
            changed = False
            for call in m.get("tool_calls") or []:
                if not touches_answer(call):
                    continue
                changed = True
                try:
                    agent.execute_action(agent._parse_tool_call(call))
                except Exception:
                    replay_fail += 1
            if not changed and last is not None:
                steps.append({**steps[-1], "turn": i, "tokens": spent})
                continue
            code = read_answer(env)
            g = grade(instance, code)
            steps.append({"turn": i, "tokens": spent, **{k: g[k] for k in ("frac", "passed", "total", "no_file", "sha1", "resolved")}})
            last = g
        rec.update(steps=steps, total_tokens=spent, replay_fail=replay_fail)
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    finally:
        if env is not None:
            try:
                env.cleanup()
            except Exception:
                pass
    rec["seconds"] = round(time.time() - t0, 1)
    with _LOCK, open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+"); ap.add_argument("--rows", nargs="+", required=True, help="the dataset JSONL")
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--problems"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("-w", type=int, default=16)
    ap.add_argument("-c", "--config", default=os.path.join(HERE, "configs/cptool-api.yaml"))
    a = ap.parse_args()
    import cptool_env
    cptool_env.register()
    from mimoagent.run.extra.batch import load_configs
    from tokenizers import Tokenizer
    config, tok = load_configs([Path(a.config)])[0][1], Tokenizer.from_file(a.tokenizer)
    rows = {json.loads(l)["instance_id"]: json.loads(l) for f in a.rows for l in open(f)}
    keep = set(open(a.problems).read().split()) if a.problems else None
    done = {json.loads(l)["src"] for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [r for r in load_rollouts(a.run_dirs, keep) if r["dir"] not in done and r["instance_id"] in rows]
    jobs = jobs[: a.limit] if a.limit else jobs
    print(f"{len(jobs)} rollouts to replay", flush=True)
    n = 0
    with concurrent.futures.ThreadPoolExecutor(a.w) as ex:
        for rec in ex.map(lambda r: curve_one(r, rows[r["instance_id"]], config, tok, a.out), jobs):
            n += 1
            if n % 20 == 0:
                print(f"{n}/{len(jobs)} ({'error' if 'error' in rec else len(rec['steps'])} last)", flush=True)
    print("SNAPSHOT_DONE", flush=True)
    if cptool_env._POOL["pool"]:
        cptool_env._POOL["pool"].close()


if __name__ == "__main__":
    main()
