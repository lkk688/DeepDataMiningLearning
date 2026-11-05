#!/usr/bin/env bash
# Set up the agent harness on the GPU machine:
#   1. mimoagent (github.com/XiaomiMiMo/mimoagent, MIT) at the commit this harness was written against, in its own uv
#      environment. With MIMOAGENT_SRC set, it is copied from that checkout instead of cloned (useful where GitHub is
#      slow: clone on the laptop, rsync it over, point MIMOAGENT_SRC at it).
#   2. the two Docker images: agentrl/py-judge:0 (sandbox and Python judge) and agentrl/cpp-judge:0 (C++ judge).
# usage: [AGENTRL_ROOT=/data0/Developer/agentrl] [MIMOAGENT=dir] [MIMOAGENT_SRC=dir] install_harness.sh
# (uv comes from $AGENTRL_ROOT/tools/bin or PATH)
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
AGENTRL_ROOT=${AGENTRL_ROOT:-/data0/Developer/agentrl}
MIMOAGENT=${MIMOAGENT:-$AGENTRL_ROOT/repos/mimoagent}
export PATH=$AGENTRL_ROOT/tools/bin:$PATH
COMMIT=467f0a19016f0ac4d63b8d17a1f0da9ba07f232c
if [ ! -f "$MIMOAGENT/pyproject.toml" ]; then
  mkdir -p "$(dirname "$MIMOAGENT")"
  if [ -n "${MIMOAGENT_SRC:-}" ]; then cp -a "$MIMOAGENT_SRC" "$MIMOAGENT"
  else git clone https://github.com/XiaomiMiMo/mimoagent "$MIMOAGENT"; fi
fi
git -C "$MIMOAGENT" checkout -q "$COMMIT" && echo "mimoagent at $(git -C "$MIMOAGENT" rev-parse --short HEAD)"
(cd "$MIMOAGENT" && uv sync && uv run python -c "import mimoagent; print('mimoagent ok')")
docker build -t agentrl/py-judge:0 -f "$H/docker/Dockerfile.py-judge" "$H/docker"
docker build -t agentrl/cpp-judge:0 -f "$H/docker/Dockerfile.cpp-judge" "$H/docker"
echo "harness ready; test data goes under \$AGENTRL_ROOT/data/cp/stdio (prep_stdio.py)"
