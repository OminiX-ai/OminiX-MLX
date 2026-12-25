#!/bin/bash
# Launch 4-Mac TP=4 OpenAI-compatible glm53-serve HTTP server on port 8053 over TB5 JACCL RDMA.
set -euo pipefail

B=/Users/Shared/glm53-bin
M=${MODEL_DIR:-/Users/Shared/models/GLM-5.3-FP8-TP4}
PORT=${PORT:-59454}
HTTP_PORT=${HTTP_PORT:-8053}
CTL_PORT=${CTL_PORT:-59553}
IBV_MODE=${IBV_MODE:-single}
IBV_FILE="$B/ibv_devices_${IBV_MODE}.json"
LOGDIR=${LOGDIR:-/tmp/glm53_serve_logs}
mkdir -p "$LOGDIR"

HOSTS=(ms001 ms002 ms003 ms004)
r=0
for h in "${HOSTS[@]}"; do
  ENV_STR="DYLD_LIBRARY_PATH=$B MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=10.145.201.210:$PORT MLX_RANK=$r MLX_METAL_FAST_SYNCH=1 GLM53_CTL=10.145.201.210:$CTL_PORT ${EXTRA:-}"
  if [ "$h" = "ms001" ]; then
    eval "$ENV_STR $B/glm53-serve --model-dir '$M' --bind ${BIND_HOST:-0.0.0.0} --port $HTTP_PORT --name ${MODEL_NAME:-glm-5.3} --spec-k ${SPEC_K:-2}" > "$LOGDIR/serve0.log" 2>&1 < /dev/null &
  else
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$h" "$ENV_STR $B/glm53-serve --model-dir '$M' --spec-k ${SPEC_K:-2}" > "$LOGDIR/serve$r.log" 2>&1 < /dev/null &
  fi
  r=$((r + 1))
done
echo "Started glm53-serve across ms001-ms004 (HTTP :$HTTP_PORT, logs: $LOGDIR/serve*.log)"
