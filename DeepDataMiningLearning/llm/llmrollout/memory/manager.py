"""MemoryManager: clusters of memory state, the router that assigns instances to them, and the rules between them.

    m = MemoryManager(router=Router(query, SYSTEMS))          # router=None: one cluster with `default_system`
    text = m.begin(instance_id, task)                         # memory to put in the episode's first context ('' = none)
    text = m.begin(instance_id, task, group="capsule-7")      # or: instances of one group share one cluster
    ctx = m.begin_context(instance_id, task)                  # or: system text + earlier turns + a brief to strip
    ... the episode runs ...
    m.end(EpisodeRecord(instance_id, task, messages, final, feedback, side))

Rules:
  - an instance keeps the cluster it was first routed to, so its retries read and write the same state;
  - instances given the same `group` (e.g. questions on one dataset) share one cluster: the router picks the system for
    the group's first instance and never joins it to another group's cluster. Measured (tallybench nonv50, 2026-11-15):
    routed on the question text alone, 6 of 22 clusters mixed datasets, and tasks shown another dataset's state solved
    4/30 against 8/30 without memory;
  - same_instance="exclude" (default): an episode is never shown entries from earlier attempts at its own instance.
    Inheriting a failed attempt's content anchored retries on the failed approach (README.md); "include" turns it off;
  - the memory text goes in once, at the start of the episode, and is never rewritten during it, so the episode's
    prompt stays append-only for the prefix cache. Episodes of one cluster share that text: routed to the same server
    (KVHints.cluster), its prefill is shared too.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .systems import SYSTEMS, Context, EpisodeRecord, MemorySystem


@dataclass
class Cluster:
    id: str
    system: MemorySystem
    description: str = ""
    count: int = 0
    instances: set = field(default_factory=set)


class MemoryManager:
    def __init__(self, router=None, systems: dict | None = None, default_system: str = "facts",
                 same_instance: str = "exclude", system_kwargs: dict | None = None):
        self.router, self.systems = router, systems or SYSTEMS
        self.default, self.same_instance = default_system, same_instance
        self.system_kwargs = system_kwargs or {}
        self.clusters: list[Cluster] = []
        self.assignment: dict[str, str] = {}          # instance_id -> cluster id
        self.groups: dict[str, str] = {}              # group -> cluster id
        self.log: list[dict] = []                     # one line per routing decision and per update

    def _new(self, system: str, description: str) -> Cluster:
        c = Cluster(f"cluster-{len(self.clusters) + 1:04d}", self.systems[system](**self.system_kwargs.get(system, {})),
                    description)
        self.clusters.append(c)
        return c

    def cluster_of(self, instance_id: str, task: str, group: str | None = None) -> Cluster:
        if instance_id in self.assignment:
            return next(c for c in self.clusters if c.id == self.assignment[instance_id])
        if group is not None and group in self.groups:
            c = next(x for x in self.clusters if x.id == self.groups[group])
            decision = {"kind": "group"}
        elif self.router is None:
            c = (self._new(self.default, f"group {group}") if group is not None
                 else self.clusters[0] if self.clusters else self._new(self.default, "all tasks"))
            decision = {"kind": "single"}
        else:
            d = self.router.route(task, [] if group is not None else self.clusters)
            c = (next(x for x in self.clusters if x.id == d.cluster_id) if d.kind == "existing"
                 else self._new(d.system, d.description))
            decision = {"kind": d.kind, "system": c.system.name, "description": c.description}
        if group is not None:
            self.groups.setdefault(group, c.id)
            decision["group"] = group
        self.assignment[instance_id] = c.id
        self.log.append({"event": "route", "instance": instance_id, "cluster": c.id, **decision})
        return c

    def begin(self, instance_id: str, task: str, group: str | None = None) -> str:
        c = self.cluster_of(instance_id, task, group)
        return c.system.read(task, exclude=self._exclude(instance_id))

    def begin_context(self, instance_id: str, task: str, group: str | None = None) -> Context:
        """Like begin(), as a Context: icl's earlier episodes come as turns that keep the prompt append-only."""
        c = self.cluster_of(instance_id, task, group)
        return c.system.context(task, exclude=self._exclude(instance_id))

    def _exclude(self, instance_id):
        return instance_id if self.same_instance == "exclude" else None

    def end(self, record: EpisodeRecord) -> None:
        c = self.cluster_of(record.instance_id, record.task)
        before = len(c.system.entries)
        c.system.update(record)
        c.count += 1
        c.instances.add(record.instance_id)
        self.log.append({"event": "update", "instance": record.instance_id, "cluster": c.id,
                         "entries_added": len(c.system.entries) - before})

    def snapshot(self) -> list[dict]:
        return [{"id": c.id, "system": c.system.name, "description": c.description, "episodes": c.count,
                 "entries": [{"instance": e.instance_id, "text": e.text} for e in c.system.entries]}
                for c in self.clusters]
