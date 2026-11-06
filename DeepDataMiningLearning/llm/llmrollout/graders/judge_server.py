#!/usr/bin/env python3
"""HTTP grading service for training: cp_stdio (LCB testing_util in agentrl/py-judge containers) behind one port.

The verl trainer container calls it from cp_reward.py (and the cp_remote grader); it binds to the docker bridge address only, so
containers on this host reach it and nothing outside does.

  POST /grade  {"items": [{"set": "nemo_train", "id": "...", "code": "..."}], "mode": "per_test", "budget": 90}
           ->  {"results": [{"passed", "total", "frac", "full", "error"}, ...]}   (items graded in parallel)
  GET  /health

usage (mimoagent uv env, on the GPU machine):
  judge_server.py [--host 172.17.0.1] [--port 30041] [--judges 24]
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_stdio  # noqa: E402

STATE = {"pool": None, "ex": None, "graded": 0, "t0": time.time(), "lock": threading.Lock()}
_FN = {}


def tests_of(set_, pid):
    if set_ not in _FN:  # id -> func_name for the whole set, read once
        _FN[set_] = {r["id"]: r.get("func_name") for r in map(json.loads, open(cp_stdio.STDIO / set_ / "problems.jsonl"))}
    t = cp_stdio.load_tests(set_, pid)  # not cached: a gz read is cheap, 2,000 problems' tests are not
    return t["inputs"], t["outputs"], _FN[set_].get(pid)


def grade_one(item, mode, budget):
    try:
        ins, outs, fn = tests_of(item["set"], item["id"])
        g = cp_stdio.grade(STATE["pool"], item.get("code") or "", ins, outs, fn, mode=mode, budget=budget)
        return {"passed": g["passed"], "total": g["total"], "frac": g["frac"], "full": g["reward"] == 1.0,
                "error": g["meta"].get("error")}
    except Exception as e:  # noqa: BLE001 - a grading fault is reported to the caller, which masks the sample
        return {"passed": 0, "total": 0, "frac": 0.0, "full": False, "error": f"judge: {e!r}"[:300]}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "graded": STATE["graded"], "uptime": round(time.time() - STATE["t0"])})
        else:
            self._send(404, {})

    def do_POST(self):
        if self.path != "/grade":
            return self._send(404, {})
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mode, budget = req.get("mode", "per_test"), float(req.get("budget", 90))
        futs = [STATE["ex"].submit(grade_one, it, mode, budget) for it in req["items"]]
        res = [f.result() for f in futs]
        with STATE["lock"]:
            STATE["graded"] += len(res)
        self._send(200, {"results": res})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="172.17.0.1"); ap.add_argument("--port", type=int, default=30041)
    ap.add_argument("--judges", type=int, default=24)
    a = ap.parse_args()
    STATE["pool"] = cp_stdio.make_pool(a.judges)
    STATE["ex"] = ThreadPoolExecutor(a.judges)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"judge server on {a.host}:{a.port} with {a.judges} judge containers", flush=True)
    try:
        srv.serve_forever()
    finally:
        STATE["pool"].close()


if __name__ == "__main__":
    main()
