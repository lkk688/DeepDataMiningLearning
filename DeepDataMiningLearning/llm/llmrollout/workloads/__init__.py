"""Workloads run against a variant's server, each `run(spec, server_url, out) -> dict` (one summary line):

    sweep  clients/rollout_client.py: N independent prompts and N branches of one shared context -> rollouts.jsonl
    passk  clients/passk_eval.py: k verified samples per task (GSM8K, HumanEval) -> passk.jsonl
    agent  harness/ (mimoagent, cptool): multi-turn episodes with tools, optionally through gate.py -> agent.jsonl
    branch harness/branch.py: m continuations of each failure state of earlier episodes -> branch.jsonl
    solve  harness/solve.py: every problem within a token budget under a rollout policy -> problems_<label>.jsonl
    tbagent tallybench's agentic benchmarks (a BatchAgent release copy) under batchagent or mimoagent -> tbagent.jsonl
"""
from . import agent, branch, passk, solve, sweep, tbagent

WORKLOADS = {"sweep": sweep.run, "passk": passk.run, "agent": agent.run, "branch": branch.run, "solve": solve.run,
             "tbagent": tbagent.run}
