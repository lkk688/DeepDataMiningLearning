# Third-party code and dependencies

- `lcb_testing_util.py`: vendored unchanged from NVIDIA-NeMo/Gym
  (`resources_servers/code_gen/lcb_integration/testing_util.py`, commit 409986e), itself from LiveCodeBench
  (commit 28fef95). Apache License 2.0; the original header is kept in the file. It is not edited, so grading
  semantics stay identical to NeMo Gym's code_gen server and LiveCodeBench.
- `cp_ioi.py`: `add_includes` and `test_status` follow open-r1's `run_tests/utils.py` and
  `scoring._extract_single_status` (huggingface/open-r1, Apache License 2.0).
- `cp_stdio.extract_code` follows NeMo Gym's `lcb_integration.extraction_utils.extract_code` (Apache License 2.0).
- mimoagent (github.com/XiaomiMiMo/mimoagent, MIT License; Copyright (c) 2026 Xiaomi Corporation, Copyright (c) 2025
  Kilian A. Lieret and Carlos E. Jimenez for mini-swe-agent) is a dependency, not vendored: `../harness/install_harness.sh`
  installs it at commit 467f0a19016f0ac4d63b8d17a1f0da9ba07f232c.

The rest of this folder and of `../harness/` comes from our agentrl project's competitive-programming harness. Its comments refer to the
experiments it was built for (P1–P10); those notes are not part of this repository.
