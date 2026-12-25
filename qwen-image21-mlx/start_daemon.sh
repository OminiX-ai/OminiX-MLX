#!/bin/bash
# Start resident 4-Mac Qwen-Image-2.1-Turbo HTTP daemon (:8023 on ms001) over dual-wire TB5 RDMA.
# Zero-CPU idle via blocking TCP control channel; strictly co-resident safe with live dsv41-serve.
set -euo pipefail

SYNC=1
IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"
COORD_IP="10.145.201.210"
COORD_PORT="${QIMG21_COORD_PORT:-61720}"
HTTP_HOST="${QIMG21_HOST:-127.0.0.1}"
HTTP_PORT="${QIMG21_PORT:-8025}"
VAE_HALO="${QIMG21_VAE_HALO:-4}"
MODEL_DIR="${QIMG21_MODEL_DIR:-/Users/Shared/models/Qwen-Image-2.1-Turbo}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-sync) SYNC=0; shift ;;
    --port) HTTP_PORT="$2"; shift 2 ;;
    --host) HTTP_HOST="$2"; shift 2 ;;
    --halo) VAE_HALO="$2"; shift 2 ;;
    *) break ;;
  esac
done

SRC_DIR="/Users/Shared/src/OminiX-MLX-qwen4-opt/target/release"
REMOTE_DIR="/Users/Shared/qimg21-mlx/bin"
LOG_DIR="/Users/Shared/qimg21-mlx/logs"
mkdir -p "$REMOTE_DIR" "$LOG_DIR"

# Stop any existing qwen-image21-daemon cleanly across all 4 Macs (bracketed pattern!)
for h in ms001 ms002 ms003 ms004; do
  if [[ "$h" == "ms001" ]]; then
    pkill -f "[q]wen-image21-daemon" 2>/dev/null || true
  else
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" 'pkill -f "[q]wen-image21-daemon" 2>/dev/null || true' || true
  fi
done
sleep 0.5

if [[ $SYNC -eq 1 ]]; then
  cp -f "$SRC_DIR/qwen-image21-daemon" "$REMOTE_DIR/qwen-image21-daemon"
  for lib in libmlx.dylib libjaccl.dylib mlx.metallib; do
    if [[ ! -f "$REMOTE_DIR/$lib" ]] || [[ "$SRC_DIR/$lib" -nt "$REMOTE_DIR/$lib" ]]; then
      cp -f "$SRC_DIR/$lib" "$REMOTE_DIR/$lib"
    fi
  done
  for h in ms002 ms003 ms004; do
    ssh -o BatchMode=yes "$h" "mkdir -p $REMOTE_DIR $LOG_DIR"
    rsync -a "$REMOTE_DIR/" "$h:$REMOTE_DIR/" &
  done
  wait
fi

HOSTS=(ms001 ms002 ms003 ms004)
# Launch Rank 0 FIRST so the TCP coordinator socket is listening before workers connect.
# Keep ssh sessions alive (matching dsv41-serve) so macOS sshd Local Network Privacy
# context is preserved on all worker Macs!
nohup env DYLD_LIBRARY_PATH="$REMOTE_DIR" \
  MLX_RANK=0 \
  MLX_IBV_DEVICES="$IBV_FILE" \
  MLX_JACCL_COORDINATOR="$COORD_IP:$COORD_PORT" \
  MLX_METAL_FAST_SYNCH=1 \
  "$REMOTE_DIR/qwen-image21-daemon" \
  --model-dir "$MODEL_DIR" \
  --host "$HTTP_HOST" \
  --port "$HTTP_PORT" \
  --vae-halo "$VAE_HALO" \
  > "$LOG_DIR/daemon_r0.log" 2>&1 < /dev/null &
RANK0_PID=$!
sleep 0.5

for r in 1 2 3; do
  h="${HOSTS[$r]}"
  nohup ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$h" \
    "env DYLD_LIBRARY_PATH=$REMOTE_DIR MLX_RANK=$r MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=$COORD_IP:$COORD_PORT MLX_METAL_FAST_SYNCH=1 $REMOTE_DIR/qwen-image21-daemon --model-dir $MODEL_DIR --vae-halo $VAE_HALO" \
    > "$LOG_DIR/daemon_r${r}.log" 2>&1 < /dev/null &
done

echo "Launched 4-Mac qwen-image21-daemon (rank0 PID=$RANK0_PID) on http://$HTTP_HOST:$HTTP_PORT"
echo "Logs: $LOG_DIR/daemon_r{0..3}.log"
