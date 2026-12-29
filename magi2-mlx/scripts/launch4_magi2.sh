#!/bin/bash
# Sync & launch `magi2-generate` across ms001..ms004 over JACCL TB5 RDMA or full-mesh TCP (--tcp).
# Usage:
#   ./launch4_magi2.sh [--sync] [--tcp|--jaccl] [--port 61490] [--dense-bits 16|8] [--stream-moe 0|1] [magi2-generate args...]
set -euo pipefail

SYNC=0
TRANSPORT="jaccl"
IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"
PORT=61490
COORD_IP="10.145.201.210"
TCP_PEERS="10.145.201.210:61500,10.145.201.128:61500,10.145.201.106:61500,10.145.201.138:61500"
DENSE_BITS="${MAGI2_DENSE_BITS:-16}"
STREAM_MOE="${MAGI2_STREAM_MOE:-0}"
CACHE_GB="${MAGI2_MLX_CACHE_LIMIT_GB:-}"
SAGE_ATTN="${MAGI2_SAGE_ATTN:-1}"
SOL_KEEP="${MAGI2_SOL_KEEP:-auto}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sync) SYNC=1; shift ;;
    --tcp) TRANSPORT="tcp"; shift ;;
    --jaccl) TRANSPORT="jaccl"; shift ;;
    --single-wire) IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices.json"; shift ;;
    --double-wire) IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --tcp-peers) TCP_PEERS="$2"; shift 2 ;;
    --dense-bits) DENSE_BITS="$2"; shift 2 ;;
    --stream-moe) STREAM_MOE="$2"; shift 2 ;;
    --cache-gb) CACHE_GB="$2"; shift 2 ;;
    --sage-attn) SAGE_ATTN="$2"; shift 2 ;;
    --sol-keep) SOL_KEEP="$2"; shift 2 ;;
    *) break ;;
  esac
done

if [[ -z "$CACHE_GB" ]]; then
  if [[ "$STREAM_MOE" == "1" ]]; then CACHE_GB=2; else CACHE_GB=32; fi
fi

SRC_BIN="/Users/Shared/src/OminiX-MLX-monorepo/target/release/magi2-generate"
# Prefer Metal 4 NAX-enabled MLX 0.32.5 runtime (Dec 16 build with is_nax_available=true, 4-5x faster SDPA & NVFP4 QMM!)
if [[ -f "/Users/Shared/h3-agy/venv/lib/python3.12/site-packages/mlx/lib/libmlx.dylib" ]]; then
  MLX_LIB="/Users/Shared/h3-agy/venv/lib/python3.12/site-packages/mlx/lib"
else
  MLX_LIB="/Users/Shared/src/mlx-prebuilt-0.32.5"
fi
REMOTE_DIR="/Users/Shared/models/MAGI-2-NVFP4/bin"
LOG_DIR="/Users/Shared/models/MAGI-2-NVFP4/logs"
mkdir -p "$REMOTE_DIR" "$LOG_DIR"

if [[ $SYNC -eq 1 ]] || [[ ! -f "$REMOTE_DIR/magi2-generate" ]]; then
  cp -f "$SRC_BIN" "$REMOTE_DIR/magi2-generate"
  for lib in libmlx.dylib libjaccl.dylib mlx.metallib; do
    if [[ -f "$MLX_LIB/$lib" ]] && { [[ ! -f "$REMOTE_DIR/$lib" ]] || ! cmp -s "$MLX_LIB/$lib" "$REMOTE_DIR/$lib"; }; then
      cp -f "$MLX_LIB/$lib" "$REMOTE_DIR/$lib"
    fi
  done
  for h in ms002 ms003 ms004; do
    ssh -o BatchMode=yes "$h" "mkdir -p $REMOTE_DIR"
    rsync -a -e "ssh -o BatchMode=yes -o Compression=no" "$REMOTE_DIR/" "$h:$REMOTE_DIR/" &
  done
  wait
fi

if [[ "$TRANSPORT" == "jaccl" ]]; then
  for h in ms002 ms003 ms004; do
    ssh -o BatchMode=yes "$h" "[ -f $IBV_FILE ]" || scp -q "$IBV_FILE" "$h:$IBV_FILE"
  done
  TRANS_ENV="MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=$COORD_IP:$PORT"
else
  TRANS_ENV="MAGI2_TCP_PEERS=$TCP_PEERS"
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
    "env DYLD_LIBRARY_PATH=$REMOTE_DIR MLX_RANK=$r $TRANS_ENV MLX_METAL_FAST_SYNCH=1 MAGI2_DENSE_BITS=$DENSE_BITS MAGI2_STREAM_MOE=$STREAM_MOE MAGI2_MLX_CACHE_LIMIT_GB=$CACHE_GB MAGI2_SAGE_ATTN=$SAGE_ATTN MAGI2_SOL_KEEP=$SOL_KEEP MAGI2_MOE_CHUNK=${MAGI2_MOE_CHUNK:-32768} MAGI2_PROFILE=${MAGI2_PROFILE:-0} $REMOTE_DIR/magi2-generate $QUOTED_ARGS" \
    > "$LOG_DIR/magi2_r${r}.log" 2>&1 &
  PIDS+=($!)
done

set +e
# shellcheck disable=SC2086
env DYLD_LIBRARY_PATH="$REMOTE_DIR" \
  MLX_RANK=0 \
  $TRANS_ENV \
  MLX_METAL_FAST_SYNCH=1 \
  MAGI2_DENSE_BITS="$DENSE_BITS" \
  MAGI2_STREAM_MOE="$STREAM_MOE" \
  MAGI2_MLX_CACHE_LIMIT_GB="$CACHE_GB" \
  MAGI2_SAGE_ATTN="$SAGE_ATTN" \
  MAGI2_SOL_KEEP="$SOL_KEEP" \
  MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-32768}" \
  MAGI2_PROFILE="${MAGI2_PROFILE:-0}" \
  "$REMOTE_DIR/magi2-generate" "$@" 2>&1 | tee "$LOG_DIR/magi2_r0.log"
RC=${PIPESTATUS[0]}
set -e

for p in "${PIDS[@]}"; do
  wait "$p" || RC=$?
done

if [[ $RC -ne 0 ]]; then
  echo "=== Non-zero exit ($RC); remote rank logs ==="
  for r in 1 2 3; do
    echo "--- rank $r ---"
    tail -n 25 "$LOG_DIR/magi2_r${r}.log" || true
  done
fi
exit $RC
