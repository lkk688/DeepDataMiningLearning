#!/usr/bin/env bash
# Copy llmrollout to a GPU machine, with the API clients from ../mac_inference in llmrollout/clients (and
# memory_balloon.py, used by the Jetson site's pre_start). It needs only python with PyYAML there; run it from REMOTE_DIR:
#   cd $REMOTE_DIR && python -m llmrollout -c llmrollout/configs/<exp>.yaml --site llmrollout/configs/sites/<site>.yaml server.gpu=N
# usage: REMOTE=<ssh host> [REMOTE_DIR=llmrollout_code] [SSH="ssh -p 22 ..."] tools/sync.sh   (REMOTE_DIR relative to ~)
# REMOTE is an ssh host (alias or user@host) and SSH the ssh command with its options; nothing about the machine is
# kept in this repository.
set -euo pipefail
LLM=$(cd "$(dirname "$0")/../.." && pwd)
REMOTE=${REMOTE:?set REMOTE to the ssh host}
REMOTE_DIR=${REMOTE_DIR:-llmrollout_code}
SSH=${SSH:-ssh}
$SSH "$REMOTE" "mkdir -p $REMOTE_DIR/llmrollout/clients"
# the copy is not a git checkout: record the commit (and whether the tree had changes) for meta.<label>.json
( cd "$LLM" && echo "$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- llmrollout || echo -dirty)" ) > "$LLM/llmrollout/GIT_COMMIT"
rsync -az -e "$SSH" --delete --exclude '__pycache__' --exclude 'clients/' "$LLM/llmrollout/" "$REMOTE:$REMOTE_DIR/llmrollout/"
rsync -az -e "$SSH" "$LLM/mac_inference/"{rollout_client.py,prefill_client.py,passk_eval.py,memory_balloon.py} \
  "$REMOTE:$REMOTE_DIR/llmrollout/clients/"
echo "synced to $REMOTE:$REMOTE_DIR"
