#!/bin/bash
# Cleanly stop mistral5-serve and mistral5-bench across ms001-ms004.
set -euo pipefail
pkill -f '[m]istral5-serve' 2>/dev/null || true
pkill -f '[m]istral5-bench' 2>/dev/null || true
for h in ms002 ms003 ms004; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" "pkill -f '[m]istral5-serve' 2>/dev/null || true; pkill -f '[m]istral5-bench' 2>/dev/null || true" || true
done
sleep 1
for h in ms001 ms002 ms003 ms004; do
  if [ "$h" = "ms001" ]; then
    cnt=$( (pgrep -f '[m]istral5-(serve|bench)' || true) | wc -l | tr -d ' ')
  else
    cnt=$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" "(pgrep -f '[m]istral5-(serve|bench)' || true) | wc -l | tr -d ' '")
  fi
  echo "$h: mistral5_procs=$cnt"
done
