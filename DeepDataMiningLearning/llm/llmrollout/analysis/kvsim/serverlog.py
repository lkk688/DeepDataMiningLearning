"""Parse SGLang server logs: decode-batch and prefill-batch lines.
Decode lines are printed every N decode steps; their gen throughput gives the step time (running / throughput)."""
import re
from datetime import datetime

DEC = re.compile(r"^\[(\S+ \S+)\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), "
                 r"mamba num: (\d+), mamba usage: ([\d.]+).*gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
PRE = re.compile(r"^\[(\S+ \S+)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), full token usage: ([\d.]+), "
                 r"mamba usage: ([\d.]+), #running-req: (\d+), #queue-req: (\d+)")

def ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()

def parse(path):
    dec, pre = [], []
    for line in open(path, errors="ignore"):
        m = DEC.match(line)
        if m:
            t, run, full, use, mn, mu, thr, q = m.groups()
            dec.append(dict(t=ts(t), running=int(run), full=int(full), usage=float(use), mamba=int(mn), mamba_use=float(mu),
                            thr=float(thr), queue=int(q)))
            continue
        m = PRE.match(line)
        if m:
            t, ns, nt, ct, use, mu, run, q = m.groups()
            pre.append(dict(t=ts(t), seqs=int(ns), new=int(nt), cached=int(ct), usage=float(use), mamba_use=float(mu),
                            running=int(run), queue=int(q)))
    return dec, pre
