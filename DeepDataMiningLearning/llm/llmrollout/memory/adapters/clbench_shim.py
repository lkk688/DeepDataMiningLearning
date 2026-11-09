"""CL-Bench shim: copied to <clbench>/src/systems/llmrollout_memory/system.py (tools/clbench_install.sh) so that CL-Bench's
registry discovers the system; the implementation is memory/adapters/clbench.py. The class is module-level because
CL-Bench pickles it by name for its worker processes. LLMROLLOUT_ROOT is the folder that holds the llmrollout package."""
import os
import sys

sys.path.insert(0, os.environ.get("LLMROLLOUT_ROOT", "/data0/Developer/agentrl/code"))

from llmrollout.memory.adapters.clbench import MemorySystemMixin  # noqa: E402

from ...interface import ContinualLearningSystem, Response  # noqa: E402
from ...registry import register_system  # noqa: E402
from ..utils import completion_with_structured_output  # noqa: E402


@register_system("llmrollout_memory")
class LlmrolloutMemorySystem(MemorySystemMixin, ContinualLearningSystem):
    _response_cls = Response
    _complete = staticmethod(completion_with_structured_output)
