#!/usr/bin/env python3
"""stdin/stdout (and LeetCode-style functional) problem sets under data/cp -> one uniform layout per set.

  data/cp/stdio/<set>/problems.jsonl   one row per problem, no tests:
      id, set, source, title, statement, difficulty, date, time_limit_s, memory_mb (None where the data has none),
      testtype ("stdin" | "functional"), starter_code, func_name, n_tests, checker (relative path or None)
  data/cp/stdio/<set>/tests/<id>.json.gz   {"inputs": [...], "outputs": [...]}          (nemo_*, lcb)
  data/cp/stdio/<set>/tests/<id>/         the unpacked zip: checker.cpp, config.yaml, testdata/*.in|*.ans (lcbpro)

Sets:
  nemo_train  nvidia/Nemotron-RL-coding-competitive_coding data/ (16,083; CodeContests + open-r1/codeforces; the
              prompt asks for Python). Exact-output tests; problems with several valid answers have no checker here.
  nemo_val    its validation.jsonl (322)
  lcb         livecodebench/code_generation_lite v1-v6 (1,055; AtCoder stdin + LeetCode functional), public +
              private tests (private ones are base64 zlib pickles of a JSON string, as in LCB's own loader)
  lcbpro      QAQAQAQAQ/LiveCodeBench-Pro problems that have a test zip (Codeforces, testlib checker)

usage (mimoagent uv env): prep_stdio.py [--sets nemo_train,nemo_val,lcb,lcbpro] [--root .../data/cp]
"""
import argparse, base64, glob, gzip, json, os, pickle, zipfile, zlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def statement_of(msgs):
    return next((m["content"] for m in reversed(list(msgs)) if m["role"] == "user"), "")


def write_tests(d, pid, inputs, outputs):
    with gzip.open(d / "tests" / f"{pid}.json.gz", "wt") as f:
        json.dump({"inputs": list(inputs), "outputs": list(outputs)}, f)


def row(set_, pid, **kw):
    base = dict(id=pid, set=set_, source=None, title=None, statement="", difficulty=None, date=None,
                time_limit_s=None, memory_mb=None, testtype="stdin", starter_code="", func_name=None, n_tests=0,
                checker=None)
    base.update(kw)
    return base


def nemo(root, out, which):
    src = root / "nvidia__Nemotron-RL-coding-competitive_coding"
    d = out / f"nemo_{which}"; (d / "tests").mkdir(parents=True, exist_ok=True)
    rows = []

    def add(r, i):
        ut = r["verifier_metadata"]["unit_tests"]
        pid = r.get("hash_id") or r["verifier_metadata"].get("problem_id") or f"val{i:04d}"
        write_tests(d, pid, ut["inputs"], ut["outputs"])
        fn = ut.get("fn_name")  # validation rows (LiveCodeBench v5) include LeetCode call-based problems
        extra = {}
        if "reward" in r:  # validation rows carry a gpt-4.1 response and NeMo Gym's reward for it
            text = "".join(c.get("text", "") for o in r["response"].get("output", []) for c in (o.get("content") or []))
            extra = {"ref_model": r["response"].get("model"), "ref_response": text, "ref_reward": r["reward"]}
        rows.append(row(d.name, pid, source=f"{r.get('dataset')}/{r.get('source')}",
                        statement=statement_of(r["responses_create_params"]["input"]), n_tests=len(ut["inputs"]),
                        testtype="functional" if fn else "stdin", func_name=fn, **extra))
    if which == "train":
        for f in sorted(glob.glob(str(src / "data/*.parquet"))):
            for r in pq.read_table(f).to_pylist():
                add(r, len(rows))
    else:
        for i, l in enumerate(open(src / "validation.jsonl")):
            add(json.loads(l), i)
    return d, rows


def lcb(root, out):
    d = out / "lcb"; (d / "tests").mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for f in sorted(glob.glob(str(root / "livecodebench__code_generation_lite/test*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            pid = r["question_id"]
            if pid in seen:
                continue
            seen.add(pid)
            pub = json.loads(r["public_test_cases"])
            priv = r["private_test_cases"]
            try:
                priv = json.loads(priv)
            except json.JSONDecodeError:
                priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv.encode("utf-8")))))
            tests = pub + priv
            write_tests(d, pid, [t["input"] for t in tests], [t["output"] for t in tests])
            meta = json.loads(r["metadata"] or "{}")
            rows.append(row("lcb", pid, source=r["platform"], title=r["question_title"], statement=r["question_content"],
                            difficulty=r["difficulty"], date=r["contest_date"][:10], testtype=tests[0]["testtype"],
                            starter_code=r["starter_code"], func_name=meta.get("func_name"), n_tests=len(tests),
                            n_public=len(pub)))
    return d, rows


def lcbpro(root, out):
    d = out / "lcbpro"; (d / "tests").mkdir(parents=True, exist_ok=True)
    frames = [pd.read_parquet(f).assign(split=Path(f).name.split("-")[0])
              for f in sorted(glob.glob(str(root / "QAQAQAQAQ__LiveCodeBench-Pro/data/*.parquet")))]
    p = pd.concat(frames)
    splits = p.groupby("problem_id")["split"].apply(lambda s: sorted(set(s))).to_dict()
    rows = []
    for r in p.drop_duplicates("problem_id").itertuples():
        z = root / "QAQAQAQAQ__LiveCodeBench-Pro-Testcase" / f"{r.problem_id}.zip"
        if not z.exists():
            continue
        td = d / "tests" / r.problem_id
        if not td.exists():
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():  # reject absolute paths and traversal
                    if m.startswith("/") or ".." in Path(m).parts:
                        raise SystemExit(f"{z}: unsafe member {m}")
                zf.extractall(td)
        n = len(list((td / "testdata").glob("*.in"))) if (td / "testdata").exists() else 0
        rows.append(row("lcbpro", r.problem_id, source=r.platform, title=r.problem_title, statement=r.problem_statement,
                        difficulty=r.difficulty, time_limit_s=r.time_limit / 1000, memory_mb=int(r.memory_limit),
                        n_tests=n, checker=f"tests/{r.problem_id}/checker.cpp" if (td / "checker.cpp").exists() else None,
                        splits=splits[r.problem_id], link=r.link))
    return d, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.environ.get("AGENTRL_ROOT", "/data0/Developer/agentrl"), "data/cp"))
    ap.add_argument("--sets", default="nemo_train,nemo_val,lcb,lcbpro")
    a = ap.parse_args()
    root = Path(a.root); out = root / "stdio"
    for s in a.sets.split(","):
        d, rows = {"nemo_train": lambda: nemo(root, out, "train"), "nemo_val": lambda: nemo(root, out, "val"),
                   "lcb": lambda: lcb(root, out), "lcbpro": lambda: lcbpro(root, out)}[s]()
        with open(d / "problems.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = [r["n_tests"] for r in rows]
        print(f"{s}: {len(rows)} problems, tests per problem median {sorted(n)[len(n) // 2] if n else 0}, "
              f"min {min(n) if n else 0}, 0-test problems {sum(1 for x in n if x == 0)} -> {d}", flush=True)


if __name__ == "__main__":
    main()
