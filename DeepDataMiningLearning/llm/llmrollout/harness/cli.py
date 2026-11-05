#!/usr/bin/env python3
"""mimoagent's batch CLI with the cptool dataset type and the budget-mimocode agent registered (cptool_env.py).

Run it in mimoagent's uv environment (llmrollout/workloads/agent.py does), e.g.
  cd $MIMOAGENT && uv run --no-sync python <llmrollout>/harness/cli.py -c configs/cptool-api.yaml --dataset rows.jsonl \
      --num-rollouts 1 -w 16 -o out/
Every row of the dataset is one episode; rows carry dataset_type "cptool" (cptool_env.py prep writes them).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cptool_env  # noqa: E402

cptool_env.register()

from mimoagent.run.extra.batch import app  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "mimoagent"
    app()
