#!/bin/bash
# Copy kept in the repo; on the Thor it runs from ~/llmbench/replay with agent_replay.py and the trace next to it.
# Agent trace replay against vLLM + Qwen3.8-27B NVFP4 (MTP 3) on this Thor: 1, 2, 4 and 8 episodes in flight.
cd ~/llmbench/replay
python3 ~/llmbench/llm/mac_inference/memory_balloon.py 4
docker rm -f lkk-replay-vllm >/dev/null 2>&1
docker run -d --name lkk-replay-vllm --runtime=nvidia --network host --ipc=host -e HF_HUB_OFFLINE=1 \
  -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.cache/vllm:/root/.cache/vllm \
  ghcr.io/nvidia-ai-iot/vllm:qwen3.8-next-jetson-thor nvidia/Qwen3.8-27B-NVFP4 --port 8000 \
  --gpu-memory-utilization 0.5 --max-num-seqs 8 --max-model-len 32768 --mamba-ssm-cache-dtype bfloat16 \
  --enable-prefix-caching --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":3}" \
  --default-chat-template-kwargs "{\"enable_thinking\": false}" > /dev/null
t0=$(date +%s)
until curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do
  sleep 5
  docker ps --format "{{.Names}}" | grep -q lkk-replay-vllm || { echo "server exited"; docker logs --tail 30 lkk-replay-vllm; exit 1; }
done
echo "ready after $(( $(date +%s) - t0 )) s"
for N in 1 2 4 8; do
  ~/llmbench/bin/python agent_replay.py --url http://127.0.0.1:8000/v1 --model nvidia/Qwen3.8-27B-NVFP4 --trace trace.jsonl \
    --episodes $N --max-episodes 8 --max-turns 12 --max-ctx 20000 --ignore-eos --out thor_27b_n$N.jsonl | tee thor_27b_n$N.summary.json
done
docker logs lkk-replay-vllm > server.log 2>&1
docker rm -f lkk-replay-vllm > /dev/null
python3 ~/llmbench/llm/mac_inference/memory_balloon.py 4
echo "REPLAY_THOR_DONE $(date +%T)"
