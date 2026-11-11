"""Memory for long-horizon agents, independent of the harness and designed with the inference server (README.md).

  sidecall   side calls on a live conversation, answered from its cached prefix, without thinking
  prompts    the fixed prompts; no prompt writes solution memory (approaches, verdicts)
  systems    memory systems a cluster can hold: icl, state, facts, progress
  router     routes an instance to a cluster (Routed CL)
  manager    clusters, routing and the rules (no memory from an instance's own earlier attempts; memory text once, at
             the start of an episode)
  hints      what the harness can tell the server (episode, branch point, tool wait, shared memory prefix)
  adapters/  mimoagent (this repo's harness); BatchAgent and CL-Bench next
"""
from .hints import KVHints
from .manager import Cluster, MemoryManager
from .router import Router
from .sidecall import NO_THINK, SideCaller, SideResult, openai_query
from .systems import (SYSTEMS, Context, EpisodeRecord, FactMemory, ICLHistory, MemorySystem, ProgressLog,
                      StateMemory)

__all__ = ["KVHints", "Cluster", "MemoryManager", "Router", "NO_THINK", "SideCaller", "SideResult", "openai_query",
           "SYSTEMS", "Context", "EpisodeRecord", "FactMemory", "ICLHistory", "MemorySystem", "ProgressLog",
           "StateMemory"]
