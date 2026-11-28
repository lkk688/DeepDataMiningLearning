#!/bin/zsh
# Agent trace replay (llmrollout/clients/agent_replay.py) against Splash on this Mac: 1, 2 and 4 episodes in flight.
#   zsh run_replay_splash.sh <trace.jsonl> <out dir> [model]
cd "$(dirname "$0")"
TRACE=$1; OUT=$2; M=${3:-mlx-community/Qwen3.8-27B-4bit}
S=~/opt/splash-1.4.0-arm64-macos26
mkdir -p $OUT logs
$S/python/bin/python3 $S/install/launcher.py serve --port 8000 --default-reasoning-effort none --idle-release off \
  --model $M > logs/replay_splash.server.log 2>&1 &
SP=$!
until curl -sf http://127.0.0.1:8000/v1/models > /dev/null 2>&1; do
  sleep 3; kill -0 $SP 2>/dev/null || { echo "server exited"; tail -20 logs/replay_splash.server.log; exit 1; }
done
echo "ready $(date '+%T')"
for N in 1 2 4; do
  ~/venvs/omlx/bin/python ../llmrollout/clients/agent_replay.py --url http://127.0.0.1:8000/v1 --model $M --trace $TRACE \
    --episodes $N --max-episodes 8 --max-turns 12 --max-ctx 20000 --ignore-eos --out $OUT/splash_27b_n$N.jsonl \
    | tee $OUT/splash_27b_n$N.summary.json
done
LP=$(lsof -t -nP -iTCP:8000 -sTCP:LISTEN | head -1)
kill -INT $LP 2>/dev/null; sleep 5; kill -TERM $SP $LP 2>/dev/null
echo "REPLAY_SPLASH_DONE $(date '+%T')"
