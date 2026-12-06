#!/bin/bash
# Mac side, final step: pull the fine-tuned HF checkpoint from the box, export it to the crate's
# 8-bit MLX layout, and score base vs fine-tuned (both quantized, on Apple Silicon) on the held-out split.
#
# usage: pull_and_export.sh [checkpoint-name]   (default: latest checkpoint in ~/runs/${RUN:-mixA2} on the box)
set -euo pipefail
BOX=${BOX:?set BOX=user@host of the training box}
KEY=${KEY:?set KEY=path to the SSH key for the training box}
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=${1:-$(ssh -i "$KEY" "$BOX" 'ls -d ~/runs/${RUN:-mixA2}/checkpoint-* | sort -t- -k2 -n | tail -1 | xargs basename' 2>/dev/null)}
BF16=$HOME/.OminiX/models/qwen3-asr-1.7b-gosim-bf16
MLX=$HOME/.OminiX/models/qwen3-asr-1.7b-gosim-8bit
TEST=$HOME/.OminiX/data/gosim_test

echo "== pulling $CKPT from the box -> $BF16"
mkdir -p "$BF16"
rsync -a --info=progress2 -e "ssh -i $KEY" \
  --exclude 'optimizer.pt' --exclude 'scheduler.pt' --exclude 'rng_state*' --exclude 'trainer_state.json' \
  "$BOX:~/runs/${RUN:-mixA2}/$CKPT/" "$BF16/"
du -sh "$BF16"

echo "== export to 8-bit MLX"
"$HERE/export_mlx.sh" "$BF16" "$MLX" ${SNIPPET:+"$SNIPPET"} 2>&1 | grep -vE "Fetching|it/s\]|Compiling|^warning"

echo "== held-out test split on the Mac (quantized models), first ${LIMIT:-400} segments"
python "$HERE/eval_mac.py" --test "$TEST/test.jsonl" --audio_root "$TEST/segments" \
  --models "$HOME/.OminiX/models/qwen3-asr-1.7b" "$MLX" --limit "${LIMIT:-400}"
echo PULL_EXPORT_DONE
