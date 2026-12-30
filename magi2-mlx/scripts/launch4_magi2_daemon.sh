#!/bin/bash
# Sync & launch persistent 4-Mac resident `magi2-daemon` (default HTTP :8026 on ms001).
# Keeps the 40-layer 482B NVFP4 DiT + TurboVAED + EAR_VAE + Wan22VaeEncoder hot in RAM (0s reload!).
#
# Usage:
#   ./launch4_magi2_daemon.sh [--sync] [--jaccl|--tcp] [--http-port 8026] [--coord-port 61492] [--dense-bits 16|8] [--teacache 0.15] [extra args...]
set -euo pipefail

SYNC=0
TRANSPORT="jaccl"
IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"
COORD_PORT=61492
HTTP_PORT=8026
COORD_IP="10.145.201.210"
TCP_PEERS="10.145.201.210:61510,10.145.201.128:61510,10.145.201.106:61510,10.145.201.138:61510"
DENSE_BITS="${MAGI2_DENSE_BITS:-16}"
STREAM_MOE="${MAGI2_STREAM_MOE:-0}"
CACHE_GB="${MAGI2_MLX_CACHE_LIMIT_GB:-}"
SAGE_ATTN="${MAGI2_SAGE_ATTN:-1}"
SOL_KEEP="${MAGI2_SOL_KEEP:-auto}"
TEACACHE="${MAGI2_TEACACHE:-0.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sync) SYNC=1; shift ;;
    --tcp) TRANSPORT="tcp"; shift ;;
    --jaccl) TRANSPORT="jaccl"; shift ;;
    --single-wire) IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices.json"; shift ;;
    --double-wire) IBV_FILE="/Users/Shared/dsv41-bench/ibv_devices_double.json"; shift ;;
    --coord-port) COORD_PORT="$2"; shift 2 ;;
    --http-port) HTTP_PORT="$2"; shift 2 ;;
    --tcp-peers) TCP_PEERS="$2"; shift 2 ;;
    --dense-bits) DENSE_BITS="$2"; shift 2 ;;
    --stream-moe) STREAM_MOE="$2"; shift 2 ;;
    --cache-gb) CACHE_GB="$2"; shift 2 ;;
    --sage-attn) SAGE_ATTN="$2"; shift 2 ;;
    --sol-keep) SOL_KEEP="$2"; shift 2 ;;
    --teacache) TEACACHE="$2"; shift 2 ;;
    *) break ;;
  esac
done

if [[ -z "$CACHE_GB" ]]; then
  if [[ "$STREAM_MOE" == "1" ]]; then CACHE_GB=2; else CACHE_GB=32; fi
fi

SRC_BIN="/Users/Shared/src/OminiX-MLX-monorepo/target/release/magi2-daemon"
if [[ -f "/Users/Shared/h3-agy/venv/lib/python3.12/site-packages/mlx/lib/libmlx.dylib" ]]; then
  MLX_LIB="/Users/Shared/h3-agy/venv/lib/python3.12/site-packages/mlx/lib"
else
  MLX_LIB="/Users/Shared/src/mlx-prebuilt-0.32.5"
fi
REMOTE_DIR="/Users/Shared/models/MAGI-2-NVFP4/bin"
LOG_DIR="/Users/Shared/models/MAGI-2-NVFP4/logs"
mkdir -p "$REMOTE_DIR" "$LOG_DIR"

if [[ $SYNC -eq 1 ]] || [[ ! -f "$REMOTE_DIR/magi2-daemon" ]]; then
  cp -f "$SRC_BIN" "$REMOTE_DIR/magi2-daemon"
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
  TRANS_ENV_REMOTE="MLX_IBV_DEVICES=$IBV_FILE MLX_JACCL_COORDINATOR=$COORD_IP:$COORD_PORT"
  TRANS_ENV_LOCAL=(MLX_IBV_DEVICES="$IBV_FILE" MLX_JACCL_COORDINATOR="$COORD_IP:$COORD_PORT")
else
  # Auto-discover live 80Gbps direct TB5 link-local IPs from $IBV_FILE (0 RDMA QPs, ~32 GB/s bidir full-mesh!).
  # Falls back to 10GbE MAGI2_TCP_PEERS if any TB5 link is unavailable or MAGI2_TCP_FORCE_LAN=1.
  TB5_MESH_JSON=""
  if [[ "${MAGI2_TCP_FORCE_LAN:-0}" != "1" && -f "$IBV_FILE" ]]; then
    TB5_MESH_JSON=$(python3 - "$IBV_FILE" "$COORD_PORT" <<'PY' || true
import json, subprocess, sys, threading

topo_path, base_port = sys.argv[1], int(sys.argv[2])
with open(topo_path) as f:
    topo = json.load(f)
hosts = ["ms001", "ms002", "ms003", "ms004"]
ips = [{} for _ in range(4)]

def fetch(r, h):
    cmd = "for i in en2 en3 en4 en5 en6 en13 en14; do ip=$(ifconfig $i 2>/dev/null | awk '/inet /{print $2}'); [ -n \"$ip\" ] && echo \"$i=$ip\"; done"
    try:
        out = subprocess.check_output(
            ["bash", "-lc", cmd] if r == 0 else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", h, cmd],
            text=True, timeout=6
        )
        ips[r] = dict(line.split("=") for line in out.strip().splitlines() if "=" in line)
    except Exception:
        ips[r] = {}

ts = [threading.Thread(target=fetch, args=(r, h)) for r, h in enumerate(hosts)]
for t in ts: t.start()
for t in ts: t.join()

links = []
for a in range(4):
    for b in range(a + 1, 4):
        ent_a = topo[a][b]
        ent_b = topo[b][a]
        devs_a = [ent_a] if isinstance(ent_a, str) else list(ent_a)
        devs_b = [ent_b] if isinstance(ent_b, str) else list(ent_b)
        pair_links = 0
        for w, (da_raw, db_raw) in enumerate(zip(devs_a, devs_b)):
            da, db = da_raw.replace("rdma_", ""), db_raw.replace("rdma_", "")
            ipa, ipb = ips[a].get(da), ips[b].get(db)
            if ipa and ipb:
                links.append({"a": a, "b": b, "if_a": da, "ip_a": ipa, "if_b": db, "ip_b": ipb, "wire": pair_links})
                pair_links += 1
        if pair_links == 0:
            sys.exit(1)

print(json.dumps({"world": 4, "base_port": base_port, "links": links}, separators=(",", ":")))
PY
)
  fi
  if [[ -n "$TB5_MESH_JSON" ]]; then
    TRANS_ENV_REMOTE="MAGI2_TB5_MESH=$(printf '%q' "$TB5_MESH_JSON")"
    TRANS_ENV_LOCAL=(MAGI2_TB5_MESH="$TB5_MESH_JSON")
  else
    TRANS_ENV_REMOTE="MAGI2_TCP_PEERS=$(printf '%q' "$TCP_PEERS")"
    TRANS_ENV_LOCAL=(MAGI2_TCP_PEERS="$TCP_PEERS")
  fi
fi

PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
}
trap cleanup INT TERM

HOSTS=(ms001 ms002 ms003 ms004)
COMMON_ARGS=(--port "$HTTP_PORT" --teacache "$TEACACHE" --sage-attn "$SAGE_ATTN" --sol-keep "$SOL_KEEP" "$@")
QUOTED_ARGS=""
for a in "${COMMON_ARGS[@]}"; do
  QUOTED_ARGS="$QUOTED_ARGS $(printf '%q' "$a")"
done

for r in 1 2 3; do
  h="${HOSTS[$r]}"
  ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o TCPKeepAlive=yes "$h" \
    "env DYLD_LIBRARY_PATH=$REMOTE_DIR MLX_RANK=$r $TRANS_ENV_REMOTE MLX_METAL_FAST_SYNCH=1 MAGI2_DENSE_BITS=$DENSE_BITS MAGI2_STREAM_MOE=$STREAM_MOE MAGI2_MLX_CACHE_LIMIT_GB=$CACHE_GB MAGI2_SAGE_ATTN=$SAGE_ATTN MAGI2_SOL_KEEP=$SOL_KEEP MAGI2_MOE_CHUNK=${MAGI2_MOE_CHUNK:-4096} MAGI2_PROFILE=${MAGI2_PROFILE:-0} $REMOTE_DIR/magi2-daemon $QUOTED_ARGS" \
    > "$LOG_DIR/magi2_daemon_r${r}.log" 2>&1 &
  PIDS+=($!)
done

set +e
env DYLD_LIBRARY_PATH="$REMOTE_DIR" \
  MLX_RANK=0 \
  "${TRANS_ENV_LOCAL[@]}" \
  MLX_METAL_FAST_SYNCH=1 \
  MAGI2_DENSE_BITS="$DENSE_BITS" \
  MAGI2_STREAM_MOE="$STREAM_MOE" \
  MAGI2_MLX_CACHE_LIMIT_GB="$CACHE_GB" \
  MAGI2_SAGE_ATTN="$SAGE_ATTN" \
  MAGI2_SOL_KEEP="$SOL_KEEP" \
  MAGI2_MOE_CHUNK="${MAGI2_MOE_CHUNK:-4096}" \
  MAGI2_PROFILE="${MAGI2_PROFILE:-0}" \
  "$REMOTE_DIR/magi2-daemon" "${COMMON_ARGS[@]}" 2>&1 | tee "$LOG_DIR/magi2_daemon_r0.log"
RC=${PIPESTATUS[0]}
set -e

for p in "${PIDS[@]}"; do
  wait "$p" || RC=$?
done
exit $RC
