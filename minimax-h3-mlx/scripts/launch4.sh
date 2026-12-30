#!/bin/bash
# Sync & launch an OminiX-MLX minimax-h3-mlx binary across ms001..ms004 over JACCL Thunderbolt 5 RDMA.
# Usage:
#   ./launch4.sh [--sync] [--single-wire|--double-wire] [--port 61420] <binary_name> [args...]
set -euo pipefail

SYNC=0
IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"
PORT=$((61400 + ($$ % 500)))
COORD_IP="10.145.201.210"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sync) SYNC=1; shift ;;
    --single-wire) IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices.json"; shift ;;
    --double-wire) IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    *) break ;;
  esac
done

BIN="$1"
shift
BIN_DIR="/Users/Shared/h3-agy/target/release"
REMOTE_DIR="/Users/Shared/h3-agy/bin"
LOG_DIR="/Users/Shared/h3-agy/logs"
mkdir -p "$REMOTE_DIR" "$LOG_DIR"

if [[ $SYNC -eq 1 ]]; then
  cp -f "$BIN_DIR/$BIN" "$REMOTE_DIR/$BIN"
  for lib in libmlx.dylib libjaccl.dylib mlx.metallib; do
    if [[ ! -f "$REMOTE_DIR/$lib" ]] || [[ "$BIN_DIR/$lib" -nt "$REMOTE_DIR/$lib" ]]; then
      cp -f "$BIN_DIR/$lib" "$REMOTE_DIR/$lib"
    fi
  done
  for h in ms002 ms003 ms004; do
    ssh -o BatchMode=yes "$h" "mkdir -p $REMOTE_DIR"
    rsync -a "$REMOTE_DIR/" "$h:$REMOTE_DIR/" &
  done
  wait
fi

# Ensure ibv_devices file exists on remote nodes too
for h in ms002 ms003 ms004; do
  ssh -o BatchMode=yes "$h" "[ -f $IBV_FILE ]" || {
    echo "Copying $IBV_FILE to $h..."
    scp -q "$IBV_FILE" "$h:$IBV_FILE"
  }
done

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
    "env DYLD_LIBRARY_PATH=$REMOTE_DIR MLX_RANK=$r MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=$COORD_IP:$PORT MLX_METAL_FAST_SYNCH=1 H3_FAST_A2A=${H3_FAST_A2A:-1} H3_YIELD_STATE_ADDR=${H3_YIELD_STATE_ADDR:-127.0.0.1:8013} H3_YIELD_MAX_S=${H3_YIELD_MAX_S:-300} $REMOTE_DIR/$BIN $QUOTED_ARGS" \
    > "$LOG_DIR/run_${BIN}_r${r}.log" 2>&1 &
  PIDS+=($!)
done

# Run rank 0 in foreground so output streams live
set +e
env DYLD_LIBRARY_PATH="$REMOTE_DIR" \
  MLX_RANK=0 \
  MLX_IBV_DEVICES="$IBV_FILE" \
  MLX_JACCL_COORDINATOR="$COORD_IP:$PORT" \
  MLX_METAL_FAST_SYNCH=1 \
  H3_FAST_A2A="${H3_FAST_A2A:-1}" \
  H3_YIELD_STATE_ADDR="${H3_YIELD_STATE_ADDR:-127.0.0.1:8013}" \
  H3_YIELD_MAX_S="${H3_YIELD_MAX_S:-300}" \
  "$REMOTE_DIR/$BIN" "$@" 2>&1 | tee "$LOG_DIR/run_${BIN}_r0.log"
RC=${PIPESTATUS[0]}
set -e

for p in "${PIDS[@]}"; do
  wait "$p" || RC=$?
done

if [[ $RC -ne 0 ]]; then
  echo "=== Non-zero exit ($RC); remote rank logs ==="
  for r in 1 2 3; do
    echo "--- rank $r ---"
    tail -n 20 "$LOG_DIR/run_${BIN}_r${r}.log" || true
  done
fi
exit $RC
