"""Inference servers for one variant: start on one GPU, wait until /v1/models answers, stop, keep the log.

    make_server(spec, out, dry=False) -> SGLangServer | VLLMServer
"""
from .base import Server, gpu_free  # noqa: F401
from .sglang import SGLangServer
from .vllm import VLLMServer


def make_server(spec, out, dry=False):
    return {"sglang": SGLangServer, "vllm": VLLMServer}[spec.server.engine](spec, out, dry)
