# analysis: offline analysis of finished rollout runs

These scripts read the output folders of earlier runs (trajectories, `reward_extra_info.json`, branch records) and
answer one question each, without a GPU. Most of them need only the standard library. `value_model.py` and
`value_ckpt.py` also need numpy and scikit-learn. A run's own `REPORT.md` (`../report.py`) covers the headline numbers
of the run; these scripts are the follow-up questions asked of it.

| script | question | input |
|---|---|---|
| `branch_vs_rerun.py` | Do branches from stuck points beat independent re-runs at equal output tokens? (strategies A/B/C) | earlier runs, an online-graded agent run, its states and branches (`configs/flashnext_branch_vs_rerun.yaml`) |
| `branch_methods.py` | From a stuck rollout, which is best: the full history (`stuck`), the history cut back to the best version (`peak`), or the best file in a fresh conversation (`fresh_file`)? | states + branch records (`configs/flashnext_branch_methods.yaml`) |
| `fresh_vs_branch.py` | After a stuck rollout's own continuation failed, which is better: branching again or a fresh rollout? | states, branch records, fresh agent runs on the same problems |
| `stuck_policy.py` | What should a policy do at a stuck point (restart now, k branches then restart, branches only)? Offline simulation at equal budget, with bootstrap intervals | the same inputs as `fresh_vs_branch.py` |
| `value_map.py` | Where in a rollout is a branch worth its tokens? Solve rate, gain over a fresh rollout, and sibling disagreement per event (commit, first test, first error, rewrite, peak, stuck; t16k as the control) | `harness/value_states.py` states + their continuations (`configs/flashnext_value_map.yaml`) |
| `turn_features.py` | Per-turn features (tokens, context, grade so far, errors) of finished rollouts, labelled with whether the rollout still solves | online-graded run, `harness/snapshot.py` curves |
| `value_model.py` | Can a learned estimator tell a good trajectory from a bad one? Leave-problem-out AUC, plus a prune-and-restart simulation | `turn_features.py` output |
| `value_ckpt.py` | The same estimator evaluated at fixed token checkpoints, one row per rollout | `turn_features.py` output |
| `restart_cutoff.py` | Does a fixed restart cutoff (stop any rollout not solved by c tokens) help? | `turn_features.py` output |
| `snapshot_curves.py` | How good were rollouts along the way (hidden-test fraction per turn), and what would pruning rules have done? | `harness/snapshot.py` curves |

The online counterpart of `stuck_policy.py` is the `solve` workload: `harness/policies.py` runs the same policies
for real, and `configs/flashnext_policy.yaml` compares them.
