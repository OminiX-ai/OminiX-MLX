#!/bin/bash
# Full fine-tune of Qwen3-ASR-1.7B with Qwen's official script (fits one 80 GB+ GPU).
# usage: run_sft.sh <sft_dir with train.jsonl/dev.jsonl> <output_dir> [epochs] [lr]
set -euo pipefail
SFT_DIR=${1:?sft dir}; OUT=${2:?output dir}; EPOCHS=${3:-2}; LR=${4:-2e-5}
MODEL=${MODEL:-$HOME/models/Qwen3-ASR-1.7B}
REPO=${QWEN3_ASR_REPO:-$HOME/work/Qwen3-ASR}
[ -d "$REPO" ] || git clone -q https://github.com/QwenLM/Qwen3-ASR "$REPO"
source "$HOME/venv/bin/activate"
mkdir -p "$OUT"
# Upstream collator assumes right padding, but the Qwen3-ASR processor left-pads batches, so the
# prefix mask lands on the padding and audio/prefix tokens become targets. Patch the mask (verified).
SCRIPT="$(dirname "$0")/qwen3_asr_sft_patched.py"
python "$(dirname "$0")/patch_sft.py" "$REPO/finetuning/qwen3_asr_sft.py" "$SCRIPT"
# Qwen's script needs fields audio,text and optional prompt; the extra keys we carry are ignored.
# batch 16 x accum 8 = same effective 128 as upstream defaults, but fits 143 GB with 30-s clips.
export FREEZE_AUDIO=${FREEZE_AUDIO:-1}   # decoder-only by default after run 3 (full FT hurt acoustics)
python "$SCRIPT" \
  --model_path "$MODEL" \
  --train_file "$SFT_DIR/train.jsonl" \
  --eval_file "$SFT_DIR/dev.jsonl" \
  --output_dir "$OUT" \
  --batch_size "${BATCH:-16}" --grad_acc "${ACCUM:-8}" --lr "$LR" --epochs "$EPOCHS" \
  --warmup_ratio 0.03 --save_steps "${SAVE_STEPS:-100}" --save_total_limit "${SAVE_LIMIT:-3}" --log_steps 10 \
  2>&1 | tee "$OUT/train.log"
