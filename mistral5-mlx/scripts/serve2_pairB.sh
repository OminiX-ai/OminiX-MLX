#!/bin/bash
# Launch Mistral 5 Flash TP=2 on Pair B (ms003 rank0 + ms004 rank1) over direct TB5 rdma_en3
# so Pair A (ms001 + ms002) can simultaneously run DeepSeek-V4.1-Flash TP=2 on :8013!
set -euo pipefail

B=/Users/Shared/mistral5-bin
M=${MODEL_DIR:-/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP2}
COORD_IP=${COORD_IP:-10.145.201.106}
PORT=${PORT:-59469}
CTL_PORT=${CTL_PORT:-59569}
HTTP_PORT=${HTTP_PORT:-8055}
IBV_FILE=${IBV_FILE:-/Users/Shared/dsv41-bench/ibv_devices_tp2_b.json}
LOGDIR=${LOGDIR:-/tmp/mistral5_tp2_pairB_logs}
mkdir -p "$LOGDIR"

SSH_LIVE="ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
CTL_R0="$COORD_IP:$CTL_PORT"
CTL_R1="$COORD_IP:$CTL_PORT"

COMMON="DYLD_LIBRARY_PATH=$B MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=$COORD_IP:$PORT MLX_METAL_FAST_SYNCH=1 MISTRAL5_PREFILL_CHUNK=${MISTRAL5_PREFILL_CHUNK:-1024} MISTRAL5_CACHE_SLOTS=${MISTRAL5_CACHE_SLOTS:-16} MISTRAL5_CACHE_MAX_TOKENS=${MISTRAL5_CACHE_MAX_TOKENS:-524288} MISTRAL5_MAX_ACTIVE_SLOTS=${MISTRAL5_MAX_ACTIVE_SLOTS:-8} MISTRAL5_QUANTUM_STEPS=${MISTRAL5_QUANTUM_STEPS:-4} MISTRAL5_DRAFT_Q4_MTP=${MISTRAL5_DRAFT_Q4_MTP:-1} MISTRAL5_NGRAM_K=${MISTRAL5_NGRAM_K:-6} MISTRAL5_DENSE_QUANT=${MISTRAL5_DENSE_QUANT:-q8-all} MISTRAL5_MOE_SORT_MIN_T=${MISTRAL5_MOE_SORT_MIN_T:-8} ${EXTRA:-}"

nohup $SSH_LIVE ms003 "exec env $COMMON MLX_RANK=0 MISTRAL5_CTL=$CTL_R0 $B/mistral5-serve --model-dir '$M' --bind 0.0.0.0 --port $HTTP_PORT --name '${MODEL_NAME:-mistral-5-flash}' --spec-k ${SPEC_K:-3}" \
  > "$LOGDIR/serve0.log" 2>&1 < /dev/null &
nohup $SSH_LIVE ms004 "exec env $COMMON MLX_RANK=1 MISTRAL5_CTL=$CTL_R1 $B/mistral5-serve --model-dir '$M' --spec-k ${SPEC_K:-3}" \
  > "$LOGDIR/serve1.log" 2>&1 < /dev/null &

echo "Started Mistral 5 TP=2 Pair B on ms003(rank0, :$HTTP_PORT) + ms004(rank1) via rdma_en3 (logs: $LOGDIR/serve*.log)"
