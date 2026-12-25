#!/bin/bash
# Sync & launch qwen-image21 across ms001..ms004 over dual-wire Thunderbolt 5 RDMA (jaccl-a2a).
# Only ms001 needs the model weights on SSD — Rank 0 broadcasts W8A8 DiT & VAE over TB5 RDMA!
set -euo pipefail

SYNC=1
IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"
PORT=$((61600 + ($$ % 300)))
COORD_IP="10.145.201.210"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-sync) SYNC=0; shift ;;
    --port) PORT="$2"; shift 2 ;;
    *) break ;;
  esac
done

SRC_DIR="/Users/Shared/src/OminiX-MLX-qwen4-opt/target/release"
REMOTE_DIR="/Users/Shared/qimg21-mlx/bin"
LOG_DIR="/Users/Shared/qimg21-mlx/logs"
mkdir -p "$REMOTE_DIR" "$LOG_DIR"

if [[ $SYNC -eq 1 ]]; then
  cp -f "$SRC_DIR/qwen-image21" "$REMOTE_DIR/qwen-image21"
  for lib in libmlx.dylib libjaccl.dylib mlx.metallib; do
    if [[ ! -f "$REMOTE_DIR/$lib" ]] || [[ "$SRC_DIR/$lib" -nt "$REMOTE_DIR/$lib" ]]; then
      cp -f "$SRC_DIR/$lib" "$REMOTE_DIR/$lib"
    fi
  done
  for h in ms002 ms003 ms004; do
    ssh -o BatchMode=yes "$h" "mkdir -p $REMOTE_DIR"
    rsync -a "$REMOTE_DIR/" "$h:$REMOTE_DIR/" &
  done
  wait
fi

PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
}
trap cleanup INT TERM

HOSTS=(ms001 ms002 ms003 ms004)
QUOTED_ARGS=""
for a in "$@"; do
  QUOTED_ARGS="$QUOTED_ARGS $(printf '%q' "$a")"
done

for r in 1 2 3; do
  h="${HOSTS[$r]}"
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$h" \
    "env DYLD_LIBRARY_PATH=$REMOTE_DIR MLX_RANK=$r MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=$COORD_IP:$PORT MLX_METAL_FAST_SYNCH=1 $REMOTE_DIR/qwen-image21 $QUOTED_ARGS" \
    > "$LOG_DIR/run_r${r}.log" 2>&1 &
  PIDS+=($!)
done

set +e
env DYLD_LIBRARY_PATH="$REMOTE_DIR" \
  MLX_RANK=0 \
  MLX_IBV_DEVICES="$IBV_FILE" \
  MLX_JACCL_COORDINATOR="$COORD_IP:$PORT" \
  MLX_METAL_FAST_SYNCH=1 \
  "$REMOTE_DIR/qwen-image21" "$@" 2>&1 | tee "$LOG_DIR/run_r0.log"
RC=${PIPESTATUS[0]}
set -e

for p in "${PIDS[@]}"; do
  wait "$p" || RC=$?
done

if [[ $RC -ne 0 ]]; then
  echo "=== Non-zero exit ($RC); remote rank logs ==="
  for r in 1 2 3; do
    echo "--- rank $r ---"
    tail -n 25 "$LOG_DIR/run_r${r}.log" || true
  done
fi
exit $RC
