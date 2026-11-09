"""CL-Bench shim: copied to <clbench>/src/systems/llmrollout_memory/system.py (tools/clbench_install.sh) so that CL-Bench's
registry discovers the system; the implementation is memory/adapters/clbench.py. LLMROLLOUT_ROOT is the folder that
holds the llmrollout package."""
import os
import sys

sys.path.insert(0, os.environ.get("LLMROLLOUT_ROOT", "/data0/Developer/agentrl/code"))

from llmrollout.memory.adapters.clbench import make_system_class  # noqa: E402

from ...interface import ContinualLearningSystem, Response  # noqa: E402
from ...registry import register_system  # noqa: E402
from ..utils import completion_with_structured_output  # noqa: E402

LlmrolloutMemorySystem = register_system("llmrollout_memory")(
    make_system_class(ContinualLearningSystem, Response, completion_with_structured_output))
