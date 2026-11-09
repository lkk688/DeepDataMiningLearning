#!/usr/bin/env bash
# Install the llmrollout memory system into a Continual Learning Bench checkout
# (github.com/pgasawa/continual-learning-bench): CL-Bench discovers systems as packages under src/systems/, so this
# copies a shim there (memory/adapters/clbench_shim.py); the implementation stays in memory/adapters/clbench.py.
#   tools/clbench_install.sh <continual-learning-bench dir>
#   LLMROLLOUT_ROOT=<folder holding llmrollout/> clbench run ... --system llmrollout_memory --system.model hosted_vllm/<name>
set -euo pipefail
CLB=${1:?usage: tools/clbench_install.sh <continual-learning-bench dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
D=$CLB/src/systems/llmrollout_memory
mkdir -p "$D"
cp "$HERE/memory/adapters/clbench_shim.py" "$D/system.py"
echo 'from .system import LlmrolloutMemorySystem  # noqa: F401' > "$D/__init__.py"
echo "installed llmrollout_memory into $D"
