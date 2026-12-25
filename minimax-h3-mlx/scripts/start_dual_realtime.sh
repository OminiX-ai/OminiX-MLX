#!/bin/bash
# Launch BOTH 4-Mac real-time video engines (Track 1 MiniMax-H3 + Track 2 LongLive-1.3B)
# AND the unified DeepSeek-V4.1-Flash router (:8020) alongside live dsv41-serve (:8013).
#
# Memory footprint across ms001..ms004 (total ~24 GB/Mac on ms002-004, ~36 GB on ms001):
#   - Track 1 (h3-daemon :8021):       ~22 GB/Mac (Qwen3-VL TP=4 + Pruned pi-H3 W8A8 NAX + DWD-8L)
#   - Track 2 (longlive-daemon :8022): ~1.4 GB/Mac on ms002-004 (SP=4 W8A8 NAX, +11 GB umT5 on ms001)
#   - Router (realtime_router.py :8020): ~30 MB on ms001 -> calls live dsv41-serve :8013
set -euo pipefail

LOG_DIR="/Users/Shared/h3-agy/logs"
mkdir -p "$LOG_DIR"

echo "Starting Track 1: 4-Mac h3-daemon on :8021 (JACCL port 61481)..."
/Users/Shared/h3-agy/launch4.sh --port 61481 h3-daemon --port 8021 --nax-group 0 \
  > "$LOG_DIR/dual_h3_daemon.log" 2>&1 &
H3_PID=$!

echo "Starting Track 2: 4-Mac longlive-daemon on :8022 (JACCL port 61482, SP=4 W8A8 NAX)..."
/Users/Shared/h3-agy/launch4.sh --port 61482 longlive-daemon --port 8022 --nax-group 0 \
  > "$LOG_DIR/dual_longlive_daemon.log" 2>&1 &
LL_PID=$!

for i in $(seq 1 60); do
  OK1=$(curl -s http://127.0.0.1:8021/health | grep -c '"status":"ok"' || true)
  OK2=$(curl -s http://127.0.0.1:8022/health | grep -c '"status":"ok"' || true)
  if [[ "$OK1" -ge 1 && "$OK2" -ge 1 ]]; then
    echo "BOTH Track 1 (:8021) and Track 2 (:8022) READY after ${i}s!"
    break
  fi
  sleep 1
done

echo "Starting Unified DeepSeek-V4.1-Flash Video Router on http://127.0.0.1:8020..."
/Users/Shared/h3-agy/venv/bin/python /Users/Shared/h3-agy/realtime_router.py \
  > "$LOG_DIR/dual_router.log" 2>&1 &
RT_PID=$!
sleep 1
curl -s http://127.0.0.1:8020/health
echo "PIDs: h3=$H3_PID longlive=$LL_PID router=$RT_PID"
