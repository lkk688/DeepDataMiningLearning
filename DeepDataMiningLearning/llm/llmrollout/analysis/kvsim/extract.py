"""Per-turn records of BatchAgent sessions: times from file mtimes, tokens from llm_call.json.
    python3 -I extract.py <out.jsonl> <run dir>...   (every .session under each run dir)"""
import glob, json, os, sys

def mt(p):
    try: return os.stat(p).st_mtime
    except OSError: return None

def session_turns(sess):
    ds = sorted(d for d in glob.glob(f"{sess}/[0-9][0-9][0-9][0-9]") if os.path.isdir(d))
    out = []
    for i, d in enumerate(ds):
        t0 = mt(f"{d}/prompt_delta.json") or mt(f"{d}/latest_instruction.md")
        t1, t2 = mt(f"{d}/llm_call.json"), mt(f"{d}/tool_execution_results.md")
        try:
            lc = json.load(open(f"{d}/llm_call.json"))
            pdl = json.load(open(f"{d}/prompt_delta.json")) if os.path.exists(f"{d}/prompt_delta.json") else {}
        except Exception:
            continue
        u = lc.get("usage") or {}
        if not (t0 and t1 and u.get("prompt_tokens")):
            continue
        out.append(dict(i=i, t0=t0, t1=t1, t2=t2 if t2 and t2 >= t1 else None,
                        prompt=u.get("prompt_tokens", 0), cached=u.get("cached_tokens", 0) or 0,
                        gen=u.get("completion_tokens", 0), keep=pdl.get("unchanged_prefix_len"),
                        nmsg=pdl.get("total_messages"), finish=lc.get("finish_reason")))
    return out

if __name__ == "__main__":
    n = 0
    with open(sys.argv[1], "w") as f:
        for run in sys.argv[2:]:
            for sess in sorted(glob.glob(f"{run}/**/.session", recursive=True)):
                turns = session_turns(sess)
                if turns:
                    f.write(json.dumps(dict(run=run, ep=sess[len(run):].strip("/"), turns=turns)) + "\n"); n += 1
    print("episodes", n)
