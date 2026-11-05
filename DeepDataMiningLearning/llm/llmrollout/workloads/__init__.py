"""Workloads run against a variant's server, each `run(spec, server_url, out) -> dict` (one summary line):

    sweep  clients/rollout_client.py: N independent prompts and N branches of one shared context -> rollouts.jsonl
    passk  clients/passk_eval.py: k verified samples per task (GSM8K, HumanEval) -> passk.jsonl
    agent  harness/ (mimoagent, cptool): multi-turn episodes with tools, optionally through gate.py -> agent.jsonl
    branch harness/branch.py: m continuations of each failure state of earlier episodes -> branch.jsonl
"""
from . import agent, branch, passk, sweep

WORKLOADS = {"sweep": sweep.run, "passk": passk.run, "agent": agent.run, "branch": branch.run}
