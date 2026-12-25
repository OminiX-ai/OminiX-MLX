#!/bin/bash
# Launch 4-Mac TP=4 GLM-5.3 benchmark over Thunderbolt 5 JACCL RDMA.
# Usage: bench4.sh [extra glm53-bench args...]
# Env:
#   IBV_MODE=single|double (default: single)
#   PORT=59453
#   EXTRA="..." (extra env vars for all ranks)
set -euo pipefail

B=/Users/Shared/glm53-bin
M=${MODEL_DIR:-/Users/Shared/models/GLM-5.3-FP8-TP4}
PORT=${PORT:-59453}
IBV_MODE=${IBV_MODE:-single}
IBV_FILE="$B/ibv_devices_${IBV_MODE}.json"
LOGDIR=${LOGDIR:-/tmp/glm53_bench_logs}
mkdir -p "$LOGDIR"

HOSTS=(ms001 ms002 ms003 ms004)
ARGS=("$@")
QUOTED_ARGS=""
for a in "${ARGS[@]}"; do
  QUOTED_ARGS="$QUOTED_ARGS $(printf '%q' "$a")"
done

cleanup() {
  pkill -f '[g]lm53-bench' 2>/dev/null || true
  for h in ms002 ms003 ms004; do
    ssh -o ConnectTimeout=5 "$h" "pkill -f '[g]lm53-bench' 2>/dev/null || true" >/dev/null 2>&1 || true
  done
}
trap cleanup INT TERM

echo "Launching 4-Mac TP=4 glm53-bench (IBV=$IBV_MODE, port=$PORT)..."
pids=()
r=0
for h in "${HOSTS[@]}"; do
  ENV_STR="DYLD_LIBRARY_PATH=$B MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=10.145.201.210:$PORT MLX_RANK=$r MLX_METAL_FAST_SYNCH=1 ${EXTRA:-}"
  if [ "$h" = "ms001" ]; then
    ( eval "$ENV_STR $B/glm53-bench --model-dir '$M' $QUOTED_ARGS" ) 2>&1 | tee "$LOGDIR/rank0.log" &
    pids+=($!)
  else
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$h" "$ENV_STR $B/glm53-bench --model-dir '$M' $QUOTED_ARGS" > "$LOGDIR/rank$r.log" 2>&1 < /dev/null &
    pids+=($!)
  fi
  r=$((r + 1))
done

rc=0
for p in "${pids[@]}"; do
  wait "$p" || rc=$?
done
exit $rc
