"""vLLM in docker (paths.vllm_image), TP=1, prefix caching on. server.docker says how the container gets the GPU (one
device by UUID, or all of a one-GPU board such as a Jetson), the network (a published port, or the host's) and the
model (a local folder mounted read-only, or a Hugging Face id loaded offline from paths.hf_cache). The container is
named llmrollout-vllm-gpu<N>; its log is copied to server.<label>.log at readiness and when the variant ends."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ..config import PRESETS
from .base import Server, wait_gpu_free


class VLLMServer(Server):
    def __init__(self, spec, out, dry=False):
        super().__init__(spec, out, dry)
        self.name = f"llmrollout-vllm-gpu{self.s.gpu}"

    def command(self) -> list[str]:
        s, sp, d = self.s, self.spec, self.s.docker
        cmd = ["docker", "run", "-d", "--init", "--name", self.name, "--ipc", "host"]
        if d.runtime:
            cmd += ["--runtime", d.runtime]
        cmd += ["--gpus", "all" if d.gpus == "all" else f'"device={self.device()}"']
        cmd += ["--network", "host"] if d.network == "host" else ["-p", f"127.0.0.1:{s.port}:8000"]
        env = {**({"HF_HUB_OFFLINE": "1"} if d.offline else {}), **{k: str(v) for k, v in s.env.items()}}
        for k, v in env.items():
            cmd += ["-e", f"{k}={v}"]
        if sp.model_is_local():
            cmd += ["-v", f"{sp.model_ref()}:/models/model:ro"]
            model = ["/models/model"]
        else:
            cmd += ["-v", f"{sp.hf_cache()}:/root/.cache/huggingface"]
            model = [sp.model_ref()] + (["--revision", sp.model.revision] if sp.model.revision else [])
        for m in d.mounts:
            src, _, rest = str(m).partition(":")
            cmd += ["-v", f"{Path(src).expanduser()}:{rest}"]
        port = s.port if d.network == "host" else 8000
        cmd += [sp.paths.vllm_image, *model, "--served-model-name", sp.served_name(), "--host", "0.0.0.0",
                "--port", str(port), "--max-model-len", str(s.context_len), "--max-num-seqs", str(s.max_running),
                "--enable-prefix-caching", *PRESETS[sp.model.preset]["vllm"]]
        if s.mem_fraction:
            cmd += ["--gpu-memory-utilization", str(s.mem_fraction)]
        if s.cache_report:
            cmd += ["--enable-prompt-tokens-details"]
        if s.kv_cache_bytes:
            cmd += ["--kv-cache-memory", str(s.kv_cache_bytes)]
        if s.mtp:
            cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": s.mtp})]
        return cmd + [str(a) for a in s.extra_args]

    def start(self) -> None:
        self.check_gpu()
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        subprocess.run(self.command(), check=True, capture_output=True)

    def alive(self) -> bool:
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name], capture_output=True, text=True)
        return r.stdout.strip() == "true"

    def keep_log(self) -> None:
        with open(self.log, "w") as f:
            subprocess.run(["docker", "logs", self.name], stdout=f, stderr=subprocess.STDOUT)

    def wait_ready(self) -> bool:
        ok = super().wait_ready()
        self.keep_log()
        return ok

    def stop(self) -> None:
        self.keep_log()
        subprocess.run(["docker", "stop", "-t", "120", self.name], capture_output=True)   # graceful: frees memory faster
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        wait_gpu_free(self.s.gpu)
