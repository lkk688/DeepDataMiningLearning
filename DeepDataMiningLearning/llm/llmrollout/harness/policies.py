"""Rollout policies: how one problem's output-token budget is spent across attempts (harness/solve.py runs them).

An attempt is either a fresh rollout of the problem or a branch: a continuation from the stuck state of an earlier
attempt of the same problem (branch.py continue_one, the prefix replayed in a fresh sandbox; its tokens were already
paid for). Attempts of a problem run one after another until one passes every hidden test (online grading with
stop_on_pass), the budget is spent, or max_attempts is reached. A stuck point is where an online-graded rollout has
passed at least 24,576 output tokens, its best version passes a fraction in [stuck_lo, 1) of the tests, and that has
not improved for stuck_turns turns (cptool_env BudgetConfig.stuck_*).

    rerun             fresh rollouts only; a stuck rollout goes on to its own end. Since the continuation of a stuck
                      rollout is itself one branch from its stuck state, this is also "probe the stuck state with one
                      branch, restart if it fails".
    restart_at_stuck  fresh rollouts that end at their stuck point (stop_on_stuck); the rest of the budget goes to a
                      new rollout.
    branch_at_stuck   as rerun, but when a rollout that got stuck fails, `branches` more continuations are run from its
                      stuck state (one after another) before the next fresh rollout.

A budget is checked before each model call, and one call may generate up to max_tokens (8,192), so an attempt can
end a few thousand tokens past its budget. The report counts the tokens actually generated, so P(solved within T)
stays exact; a problem's last attempt may run past problem_budget.

Pure logic, no mimoagent: `next_attempt` is unit-tested offline (python harness/policies.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

POLICIES = ("rerun", "restart_at_stuck", "branch_at_stuck")


@dataclass
class Policy:
    name: str = "rerun"
    problem_budget: int = 131072       # output tokens per problem, all attempts together
    attempt_budget: int = 65536        # output tokens per rollout (a branch: prefix + continuation)
    min_attempt: int = 4096            # no new attempt with less budget left than this
    max_attempts: int = 16
    branches: int = 1                  # branch_at_stuck: continuations from a failed rollout's stuck state
    stuck_after_tokens: int = 24576
    stuck_lo: float = 0.5
    stuck_turns: int = 3

    def __post_init__(self):
        if self.name not in POLICIES:
            raise ValueError(f"policy {self.name!r} not in {POLICIES}")

    def agent_overrides(self) -> dict:
        """Agent config of every attempt under this policy (on top of the harness config)."""
        return {"stuck_after_tokens": self.stuck_after_tokens, "stuck_lo": self.stuck_lo,
                "stuck_turns": self.stuck_turns, "stop_on_stuck": self.name == "restart_at_stuck"}

    def to_dict(self) -> dict:
        return asdict(self)


def next_attempt(p: Policy, attempts: list) -> dict | None:
    """The next attempt given the problem's attempts so far (dicts with kind, parent, solved, out_tokens, stuck
    (agent_stuck or None), error), or None to stop. -> {"kind": "fresh"} | {"kind": "branch", "parent": i,
    "budget": output tokens it may generate}; a fresh attempt's budget is min(attempt_budget, left)."""
    spent = sum(a.get("out_tokens") or 0 for a in attempts)
    left = p.problem_budget - spent
    if any(a.get("solved") for a in attempts) or left < p.min_attempt or len(attempts) >= p.max_attempts:
        return None
    if p.name == "branch_at_stuck" and attempts:
        # the latest fresh rollout, if it failed after getting stuck and has had fewer than `branches` branches
        root = max(i for i, a in enumerate(attempts) if a["kind"] == "fresh")
        r = attempts[root]
        n_br = sum(1 for a in attempts if a["kind"] == "branch" and a.get("parent") == root)
        if r.get("stuck") and not r.get("solved") and not r.get("error") and n_br < p.branches:
            room = min(p.attempt_budget - r["stuck"]["tokens"], left)
            if room >= p.min_attempt:
                return {"kind": "branch", "parent": root, "budget": room}
    return {"kind": "fresh", "budget": min(p.attempt_budget, left)}


def _selftest():
    st = {"tokens": 30000}
    p = Policy(name="branch_at_stuck", problem_budget=131072)
    assert next_attempt(p, []) == {"kind": "fresh", "budget": 65536}
    a = [{"kind": "fresh", "solved": False, "out_tokens": 65536, "stuck": st}]
    assert next_attempt(p, a) == {"kind": "branch", "parent": 0, "budget": 35536}
    a.append({"kind": "branch", "parent": 0, "solved": False, "out_tokens": 35536})
    assert next_attempt(p, a) == {"kind": "fresh", "budget": 30000}           # one branch per stuck rollout
    a.append({"kind": "fresh", "solved": False, "out_tokens": 30000, "stuck": None})
    assert next_attempt(p, a) is None                                            # 0 left
    assert next_attempt(Policy(name="rerun"), [{"kind": "fresh", "solved": False, "out_tokens": 65536,
                                                 "stuck": st}]) == {"kind": "fresh", "budget": 65536}
    assert next_attempt(p, [{"kind": "fresh", "solved": True, "out_tokens": 9000, "stuck": None}]) is None
    assert Policy(name="restart_at_stuck").agent_overrides()["stop_on_stuck"] is True
    assert Policy().agent_overrides()["stop_on_stuck"] is False
    print("policies: ok")


if __name__ == "__main__":
    _selftest()
