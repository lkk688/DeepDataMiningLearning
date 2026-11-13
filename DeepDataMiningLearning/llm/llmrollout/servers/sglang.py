"""SGLang (TP=1) from its own venv (tools/install_sglang.sh), with the patch flags of the variant in its environment.

SGLang JIT-compiles kernels at startup and on first use. Without a system CUDA toolkit they build with the pip CUDA
(CUDA_HOME = the venv's nvidia/cu13) and need ninja on PATH (the venv's bin).
"""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

from ..config import PRESETS
from .base import Server, wait_gpu_free


def patch_env(p) -> dict:
    """PatchSpec -> the environment variables read by sglang_patch/apply.py's edits (and SGLang's own skip-lock flag).
    A tuning value is only set when its feature is on, so an unpatched variant's environment is untouched."""
    env = {}
    if p.branch_slots:
        env.update(SGLANG_BRANCH_SLOT_ACCOUNTING="1", SGLANG_BRANCH_SLOT_RESERVE=str(p.slot_reserve))
    if p.episode_ttl_s:
        env.update(SGLANG_EPISODE_KV_TTL=str(p.episode_ttl_s), SGLANG_EPISODE_KV_MAX_PCT=str(p.episode_max_pct),
                   SGLANG_EPISODE_KV_MIN_RUNNING=str(p.episode_min_running))
        if p.episode_hints:
            env.update(SGLANG_EPISODE_KV_HINTS="1", SGLANG_EPISODE_KV_MAX_TTL=str(p.episode_max_ttl_s))
    if p.skip_decode_lock:
        env["SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"] = "1"
    return env


class SGLangServer(Server):
    def __init__(self, spec, out, dry=False):
        super().__init__(spec, out, dry)
        self.venv = Path(spec.paths.sglang_venv)
        self.proc = None

    def command(self) -> list[str]:
        s, sp = self.s, self.spec
        cmd = [str(self.venv / "bin/python"), "-m", "sglang.launch_server", "--model-path", sp.model_ref(),
               "--served-model-name", sp.served_name(), "--host", "127.0.0.1", "--port", str(s.port), "--tp", "1",
               "--context-length", str(s.context_len), "--max-running-requests", str(s.max_running),
               "--mamba-radix-cache-strategy", s.mamba_strategy, *PRESETS[sp.model.preset]["sglang"]]
        if s.mem_fraction:
            cmd += ["--mem-fraction-static", str(s.mem_fraction)]
        if s.mamba_ratio:
            cmd += ["--mamba-full-memory-ratio", str(s.mamba_ratio)]
        if s.max_mamba_slots:
            cmd += ["--max-mamba-cache-size", str(s.max_mamba_slots)]
        if s.schedule_policy:
            cmd += ["--schedule-policy", s.schedule_policy]
        if s.metrics:
            cmd += ["--enable-metrics"]
        if s.cache_report:
            cmd += ["--enable-cache-report"]
        if s.mtp:
            cmd += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", str(s.mtp),
                    "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(s.mtp + 1)]
        return cmd + [str(a) for a in s.extra_args]

    def environ(self) -> dict:
        cu13 = subprocess.run([str(self.venv / "bin/python"), "-I", "-c",
                               "import nvidia, os; print(os.path.join(nvidia.__path__[0], 'cu13'))"],
                              capture_output=True, text=True, check=True).stdout.strip()
        env = {**os.environ, "PATH": f"{self.venv / 'bin'}:{os.environ.get('PATH', '')}", "CUDA_HOME": cu13,
               "CUDA_VISIBLE_DEVICES": self.device(), **patch_env(self.spec.patch)}
        return {**env, **{k: str(v) for k, v in self.s.env.items()}}

    def start(self) -> None:
        self.check_gpu()
        self.proc = subprocess.Popen(self.command(), stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env=self.environ(), start_new_session=True)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.proc.wait(30)
                    break
                except subprocess.TimeoutExpired:
                    pass
        wait_gpu_free(self.s.gpu)
