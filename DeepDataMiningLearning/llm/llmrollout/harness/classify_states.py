#!/usr/bin/env python3
"""A one-token self-assessment of rollout states: can it tell the harness where to diversify (branch, restart) and
where to keep going? Offline check against the branch-point value map (configs/flashnext_value_map.yaml), whose states
have a measured solve rate.

For each state (harness/value_states.py) two requests go to the server, each the state's conversation plus one short
question, with the rollout's tools, an assistant turn whose thinking is already closed (cptool_env.SIDE_NO_THINK, sent
with continue_final_message) and max_tokens 1. In a live rollout the prompt is the cached prefix, so a request costs
the question's prefill and one decoded token. The answer is read from the first token's top log-probabilities:

  chance   CHANCE_PROMPT: a digit 0-9 for the chance that continuing leads to a solution; chance = the expected digit
           under the probabilities of the ten digit tokens, divided by 9
  state    STATE_PROMPT: A exploring / B implementing a promising approach / C stuck / D done; the four probabilities

Each output line also has the oracle at the state (the best and the current hidden-test fraction of the source
rollout's online-grading curve up to the state's turn), which the model never sees: a baseline for the analysis.

    cd $MIMOAGENT && uv run --no-sync python <llmrollout>/harness/classify_states.py --states states.jsonl \
        --base-url http://127.0.0.1:30090/v1 --model Qwen3.8-Flash-Next -c <llmrollout>/harness/configs/cptool-online.yaml \
        --out classify.jsonl -w 16
(analysis/classifier_eval.py scores it against the value map's continuations)
"""
import argparse, concurrent.futures, json, math, os, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CHANCE_PROMPT = ("Pause and assess, without continuing the task: how likely is it that continuing from this point leads "
                 "to a /work/solution.py that passes every hidden test? Answer with a single digit from 0 (no chance) to 9 "
                 "(certain) and nothing else.")
STATE_PROMPT = ("Pause and assess, without continuing the task: which best describes where you are now? Answer with a "
                "single letter and nothing else.\n"
                "A: still understanding the problem or exploring ideas\n"
                "B: implementing or testing an approach that looks promising\n"
                "C: stuck: repeated failures or no progress with the current approach\n"
                "D: the solution is complete and checked")
LABELS = {"chance": [str(d) for d in range(10)], "state": ["A", "B", "C", "D"]}


def wire(messages):
    """Stored harness messages as chat-completions messages (tool-call arguments as JSON strings)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or {})
                if not isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def oracle(state):
    """(best, current) hidden-test fraction of the source rollout up to the state's turn; (0, 0) before any version."""
    try:
        curve = json.load(open(Path(state["src"]) / "reward_extra_info.json")).get("agent_curve") or []
    except OSError:
        return None, None
    seen = [c for c in curve if c[0] <= state["turn"]]
    return (max(c[2] for c in seen), seen[-1][2]) if seen else (0.0, 0.0)


def ask(client, model, tools, state, prompt, labels):
    from cptool_env import SIDE_NO_THINK
    msgs = wire(state["prefix"]) + [{"role": "user", "content": prompt}, {"role": "assistant", "content": SIDE_NO_THINK}]
    r = client.chat.completions.create(model=model, messages=msgs, tools=tools, tool_choice="auto", max_tokens=1,
                                       temperature=1.0, logprobs=True, top_logprobs=20,
                                       extra_body={"continue_final_message": True})
    lp = r.choices[0].logprobs.content[0].top_logprobs if r.choices[0].logprobs else []
    probs = {lab: 0.0 for lab in labels}
    for t in lp:
        tok = t.token.strip()
        if tok in probs:
            probs[tok] += math.exp(t.logprob)
    usage = r.usage
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
    return probs, {"prompt_tokens": usage.prompt_tokens, "cached_tokens": cached}


def classify(client, model, tools, state):
    rec = {"state_id": state["state_id"], "kinds": state["kinds"], "problem": state["instance"]["instance_id"],
           "prefix_output_tokens": state["prefix_output_tokens"], "turn": state["turn"]}
    rec["oracle_best"], rec["oracle_cur"] = oracle(state)
    try:
        pc, uc = ask(client, model, tools, state, CHANCE_PROMPT, LABELS["chance"])
        ps, us = ask(client, model, tools, state, STATE_PROMPT, LABELS["state"])
    except Exception as e:  # noqa: BLE001 - recorded, the state is left out of the analysis
        return {**rec, "error": f"{type(e).__name__}: {e}"[:300]}
    mass = sum(pc.values())
    rec.update(chance=(sum(int(d) * p for d, p in pc.items()) / mass / 9) if mass else None, chance_mass=mass,
               chance_probs=pc, state_probs=ps, state=max(ps, key=ps.get) if any(ps.values()) else None,
               usage=[uc, us])
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--states", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("-c", "--config", required=True, help="harness config whose tools the rollouts had")
    ap.add_argument("-w", type=int, default=16)
    a = ap.parse_args()
    from openai import OpenAI
    from mimoagent.run.extra.batch import load_configs
    from mimoagent.tools.mimocode import MimocodeToolRegistry
    import cptool_env
    cptool_env.register()
    config = load_configs([Path(a.config)])[0][1]
    tools = MimocodeToolRegistry.from_config(config["agent"]["tools"]).get_function_definitions()
    client = OpenAI(base_url=a.base_url, api_key="none", timeout=600)
    states = [json.loads(l) for l in open(a.states)]
    done = {json.loads(l)["state_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [s for s in states if s["state_id"] not in done]
    print(f"{len(states)} states, {len(todo)} to classify", flush=True)
    with open(a.out, "a") as f, concurrent.futures.ThreadPoolExecutor(a.w) as ex:
        for i, rec in enumerate(ex.map(lambda s: classify(client, a.model, tools, s), todo)):
            f.write(json.dumps(rec) + "\n"); f.flush()
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(todo)}", flush=True)
    print("CLASSIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
