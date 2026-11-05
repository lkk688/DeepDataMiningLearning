"""What every server shares: GPU checks on a shared machine, the readiness wait, and the capacity lines of its log."""
from __future__ import annotations

import re
import subprocess
import time
import urllib.request
from pathlib import Path


def gpu_free(idx: int) -> bool:
    out = subprocess.run(["nvidia-smi", "-i", str(idx), "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return not out.strip()


def gpu_uuid(idx: int) -> str:
    return subprocess.run(["nvidia-smi", "-i", str(idx), "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()


def wait_gpu_free(idx: int, timeout_s: float = 150) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if gpu_free(idx):
            return True
        time.sleep(5)
    return False


class Server:
    """One inference server for one variant. Subclasses build the command and start/stop the process."""

    def __init__(self, spec, out: Path, dry: bool = False):
        self.spec, self.s, self.dry = spec, spec.server, dry
        self.log = Path(out) / f"server.{spec.label}.log"
        self.url = f"http://127.0.0.1:{self.s.port}"

    def device(self) -> str:
        """The GPU's UUID (a placeholder in a dry run, which may happen on a machine without GPUs)."""
        return f"<uuid of GPU {self.s.gpu}>" if self.dry else gpu_uuid(self.s.gpu)

    def command(self) -> list[str]:
        raise NotImplementedError

    def start(self) -> None:
        raise NotImplementedError

    def alive(self) -> bool:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def check_gpu(self) -> None:
        if not gpu_free(self.s.gpu):
            raise RuntimeError(f"GPU {self.s.gpu} is busy")

    def wait_ready(self) -> bool:
        t0 = time.time()
        while time.time() - t0 < self.s.ready_timeout_s:
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=5).read()
                return True
            except Exception:
                if not self.alive():
                    return False
                time.sleep(10)
        return False

    def summary(self) -> str:
        """Capacity lines worth keeping: SGLang's state-slot cap and KV tokens, or vLLM's KV cache size."""
        if not self.log.exists():
            return ""
        text = self.log.read_text(errors="replace")
        pats = [r"capped to \d+ by the mamba state cache \([^)]*\)", r"max_total_num_tokens=\d+", r"GPU KV cache size: [\d,]+ tokens"]
        return " ".join(dict.fromkeys(m for p in pats for m in re.findall(p, text)))

    def last_error(self) -> str:
        if not self.log.exists():
            return ""
        lines = [l for l in self.log.read_text(errors="replace").splitlines() if "Error" in l or "error" in l]
        return lines[-1][:200] if lines else ""
