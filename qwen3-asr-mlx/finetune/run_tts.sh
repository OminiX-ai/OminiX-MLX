#!/bin/bash
# Synthesize the term-training manifest with Qwen3-TTS on the Mac, N shards in parallel (resumable: re-run to
# finish; items with an existing wav are skipped). Aggregate throughput ≈ 5-6x realtime on an M-series Mac.
#   SHARDS=3 ./run_tts.sh            # start
#   tail -f ~/.OminiX/data/termsynth/logs/shard0.log
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${DATA:-$HOME/.OminiX/data/termsynth}
MODEL=${MODEL:-$HOME/.OminiX/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit}
SHARDS=${SHARDS:-3}
BIN=$ROOT/target/release/examples/batch_synthesize
[ -x "$BIN" ] || (cd "$ROOT" && cargo build --release --example batch_synthesize -p qwen3-tts-mlx)
mkdir -p "$DATA/wav24k" "$DATA/logs"
for ((s = 0; s < SHARDS; s++)); do
  nohup "$BIN" -m "$MODEL" --manifest "$DATA/manifest.jsonl" -o "$DATA/wav24k" \
    --log "$DATA/tts_log.$s.jsonl" --shard "$s" --shards "$SHARDS" > "$DATA/logs/shard$s.log" 2>&1 &
  echo "shard $s pid $!"
done
echo "progress: ls $DATA/wav24k | wc -l   (of $(wc -l < "$DATA/manifest.jsonl"))"
