#!/bin/bash
# Launch 4-Mac TP=4 Native OASP/1.0-draft + OpenAI mistral5-serve HTTP/WS server on port 8055 over TB5 JACCL RDMA.
# Dense quantization options via MISTRAL5_DENSE_QUANT (default: q8-all):
#   - q8-all    (default, lossless dense Q8 + BF16 gdp.wo; ~44.2 tok/s co-hosted FS=0)
#   - q4-all    (opt-in faster decode: ~48.2 tok/s (+9%) co-hosted FS=0, ~1.9 GiB less wired RAM)
#   - q4-hybrid (opt-in Q4 MLP + Q8 attn; ~42.1 tok/s co-hosted FS=0)
#   - off       (full BF16 dense projections)
# Co-hosting tip: set IBV_MODE=mesh2 MLX_METAL_FAST_SYNCH=0 MISTRAL5_MLX_CACHE_LIMIT_GB=2
set -euo pipefail

B=/Users/Shared/mistral5-bin
M=${MODEL_DIR:-/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4}
PORT=${PORT:-59456}
HTTP_PORT=${HTTP_PORT:-8055}
CTL_PORT=${CTL_PORT:-59555}
IBV_MODE=${IBV_MODE:-double}
IBV_FILE="$B/ibv_devices_${IBV_MODE}.json"
LOGDIR=${LOGDIR:-/tmp/mistral5_serve_logs}
mkdir -p "$LOGDIR"

HOSTS=(ms001 ms002 ms003 ms004)
r=0
for h in "${HOSTS[@]}"; do
  ENV_STR="DYLD_LIBRARY_PATH=$B MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=10.145.201.210:$PORT MLX_RANK=$r MLX_METAL_FAST_SYNCH=${MLX_METAL_FAST_SYNCH:-1} MISTRAL5_CTL=10.145.201.210:$CTL_PORT MISTRAL5_PREFILL_CHUNK=${MISTRAL5_PREFILL_CHUNK:-1024} MISTRAL5_CACHE_SLOTS=${MISTRAL5_CACHE_SLOTS:-16} MISTRAL5_CACHE_MAX_TOKENS=${MISTRAL5_CACHE_MAX_TOKENS:-524288} MISTRAL5_MAX_ACTIVE_SLOTS=${MISTRAL5_MAX_ACTIVE_SLOTS:-8} MISTRAL5_DRAFT_Q4_MTP=${MISTRAL5_DRAFT_Q4_MTP:-1} MISTRAL5_NGRAM_K=${MISTRAL5_NGRAM_K:-6} MISTRAL5_DENSE_QUANT=${MISTRAL5_DENSE_QUANT:-q8-all} MISTRAL5_QUANT_GDP_WO=${MISTRAL5_QUANT_GDP_WO:-bf16} MISTRAL5_PREFILL_EVAL_EVERY=${MISTRAL5_PREFILL_EVAL_EVERY:-8} ${MISTRAL5_MLX_CACHE_LIMIT_GB:+MISTRAL5_MLX_CACHE_LIMIT_GB=$MISTRAL5_MLX_CACHE_LIMIT_GB} ${EXTRA:-}"
  if [ "$h" = "ms001" ]; then
    nohup env $ENV_STR "$B/mistral5-serve" --model-dir "$M" --bind "${BIND_HOST:-0.0.0.0}" --port "$HTTP_PORT" --name "${MODEL_NAME:-mistral-5-flash}" --spec-k "${SPEC_K:-3}" \
      > "$LOGDIR/serve0.log" 2>&1 < /dev/null &
  else
    nohup ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$h" \
      "exec env $ENV_STR $B/mistral5-serve --model-dir '$M' --spec-k ${SPEC_K:-3}" \
      > "$LOGDIR/serve$r.log" 2>&1 < /dev/null &
  fi
  r=$((r + 1))
done
echo "Started mistral5-serve across ms001-ms004 (HTTP/WS :$HTTP_PORT, logs: $LOGDIR/serve*.log)"
