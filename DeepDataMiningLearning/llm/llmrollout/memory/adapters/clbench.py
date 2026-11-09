"""Continual Learning Bench (github.com/pgasawa/continual-learning-bench): the memory module as a CL-Bench system.

Each instance runs as its own conversation: the system prompt (if any) plus the memory text from
MemoryManager.begin(), then the task's queries and feedback, answered through CL-Bench's own structured-output call
(the same path as its ICL baseline in chat mode). When the task marks the instance complete, MemoryManager.end() updates
the instance's cluster, writing with side calls on that conversation (the server's cached prefix). reset() clears the
conversation and the memory: CL-Bench calls it once per run and, in its stateless baseline phase, between instances.

CL-Bench discovers systems inside its own package and runs baseline instances in worker processes (the system class
is pickled by name), so its tree holds a small shim with a module-level class over this mixin, CL-Bench's base class,
Response and structured-output call (memory/adapters/clbench_shim.py, copied to src/systems/llmrollout_memory/system.py
by tools/clbench_install.sh). Run with a local OpenAI-compatible server:

    HOSTED_VLLM_API_BASE=http://127.0.0.1:30090/v1 clbench run exploitable_poker --schedule quick_test \
        --system llmrollout_memory --system.model hosted_vllm/Qwen3.8-Flash-Next --system.router true

Side-call tokens are not CL-Bench usage events (they bypass LiteLLM); they are in the run artifacts (side_calls).
"""
from __future__ import annotations

import os

from ..manager import MemoryManager
from ..router import Router
from ..sidecall import SideCaller, openai_query
from ..systems import SYSTEMS, EpisodeRecord


def _flag(v) -> bool:
    return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")


class MemorySystemMixin:
    """The CL-Bench system's behavior. The shim's class sets `_response_cls` (CL-Bench's Response) and `_complete`
    (completion_with_structured_output) and lists ContinualLearningSystem after this mixin, so this module never
    imports CL-Bench."""
    parallel_safe = True                      # in-memory state only
    _response_cls = None
    _complete = None

    def __init__(self, model: str = "hosted_vllm/Qwen3.8-Flash-Next", api_base: str = "", served_model: str = "",
                 router=True, default_system: str = "facts", same_instance: str = "exclude",
                 system_prompt: str = "", name: str = "llmrollout_memory", icl_max_tokens: int = 100000):
        super().__init__()
        self._name, self.model, self.system_prompt = name, model, system_prompt
        self.base_url = api_base or os.environ.get("HOSTED_VLLM_API_BASE") or os.environ.get("OPENAI_API_BASE", "")
        self.served_model = served_model or model.split("/", 1)[-1]
        self.config = {"router": _flag(router), "default_system": default_system, "same_instance": same_instance,
                       "icl_max_tokens": int(icl_max_tokens)}
        self.side_calls: list[dict] = []
        self.reset()

    @property
    def name(self) -> str:
        return self._name

    def _query(self):
        import openai
        client = openai.OpenAI(base_url=self.base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))
        return openai_query(client, self.served_model)

    def reset(self) -> None:
        c = self.config
        self.query = self._query()
        self.mem = MemoryManager(router=Router(self.query, SYSTEMS, c["default_system"]) if c["router"] else None,
                                 default_system=c["default_system"], same_instance=c["same_instance"],
                                 system_kwargs={"icl": {"max_tokens": c["icl_max_tokens"]}})
        self.episode, self.instance, self.task, self.memory_text = [], None, "", ""

    def _start(self, query) -> None:
        self.instance, self.task = query.instance_id, query.prompt or ""
        self.memory_text = self.mem.begin(str(query.instance_id), self.task)
        system = "\n\n".join(x for x in (self.system_prompt, self.memory_text) if x)
        self.episode = [{"role": "system", "content": system}] if system else []

    def respond(self, query):
        if query.instance_id != self.instance:
            self._start(query)
        self.episode.append({"role": "user", "content": query.prompt or "(no content)"})
        action, usage_event = self._complete(model=self.model, messages=self.episode,
                                             response_schema=query.response_schema)
        self.record_usage_event(usage_event)
        self.episode.append({"role": "assistant", "content": action.model_dump_json()})
        return self._response_cls(action=action, metadata={
            "system_type": "llmrollout_memory", "instance": query.instance_id,
            "memory_chars": len(self.memory_text), "cluster": self.mem.assignment.get(str(query.instance_id))})

    def observe(self, observation, next_query=None) -> None:
        content = (observation.content or "").strip()
        if content:
            self.episode.append({"role": "user", "content": f"FEEDBACK: {content}"})
        if getattr(observation, "instance_complete", True) and self.instance is not None:
            side = SideCaller(self.query, {})
            final = next((m["content"] for m in reversed(self.episode) if m["role"] == "assistant"), "")
            self.mem.end(EpisodeRecord(str(self.instance), self.task, list(self.episode), final, content, side))
            self.side_calls += side.log
            self.instance = None

    def get_run_artifacts(self):
        return {"artifact_type": "llmrollout_memory", "config": self.config, "clusters": self.mem.snapshot(),
                "log": self.mem.log, "side_calls": self.side_calls}
