"""Long-lived judge containers shared by the graders: `Pool` hands out containers, `dexec` runs a script in one.

Containers run with --network none, one CPU, a memory cap and a pid cap each, and carry the label
agentrl.judge=$AGENTRL_JUDGE_LABEL when it is set, so a launcher can remove its own judges by label when it exits.
"""
import os, queue, subprocess, uuid
from pathlib import Path

A = Path(os.environ.get("AGENTRL_ROOT", "/data0/Developer/agentrl"))   # data root: data/cp/<set>, runs/cp/judge_scratch


class Pool:
    """N long-lived judge containers; `with pool.get() as box:` hands one out."""

    def __init__(self, n, scratch, image, cpus=1, memory="4g", mounts=None):
        self.scratch = Path(scratch); self.scratch.mkdir(parents=True, exist_ok=True)
        self.q, self.names = queue.Queue(), []
        mounts = mounts or []
        vols = [x for m in mounts for x in ("-v", m)]
        # a launcher can label its judges (AGENTRL_JUDGE_LABEL) and remove them by label when it exits, since worker
        # processes that create their own pools are not guaranteed to close them
        lab = os.environ.get("AGENTRL_JUDGE_LABEL")
        vols += ["--label", f"agentrl.judge={lab}"] if lab else []
        for _ in range(n):
            name = f"agentrl-judge-{uuid.uuid4().hex[:8]}"
            subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--init",
                            "--user", f"{os.getuid()}:{os.getgid()}", f"--cpus={cpus}", f"--memory={memory}",
                            f"--memory-swap={memory}", "--pids-limit=512",
                            "-v", f"{self.scratch}:/scratch", *vols, image, "sleep", "infinity"],
                           check=True, capture_output=True, timeout=120)
            self.names.append(name); self.q.put(name)

    def get(self):
        pool = self

        class _Lease:
            def __enter__(self):
                self.name = pool.q.get(); return self.name

            def __exit__(self, *exc):
                pool.q.put(self.name)
        return _Lease()

    def close(self):
        for n in self.names:
            subprocess.run(["docker", "rm", "-f", n], capture_output=True, timeout=60)


def dexec(box, script, timeout):
    """Run `script` in container `box`; returns (rc, stdout, stderr); rc 124 when our outer timeout fired."""
    try:
        p = subprocess.run(["docker", "exec", box, "bash", "-c", script], capture_output=True, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "exec", box, "bash", "-c", "pkill -9 -u $(id -u) -f 'graders/|checker' || true"],
                       capture_output=True, timeout=30)
        return 124, "", "outer timeout"
