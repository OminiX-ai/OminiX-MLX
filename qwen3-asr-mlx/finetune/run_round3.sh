#!/bin/bash
# Round 3 (box): context-distilled labels on the real GOSIM train talks, then mixC training + the usual evals.
#   bash run_round3.sh            (expects ~/data/gosim_audio/*.m4a uploaded; everything else is on the box)
set -uo pipefail
cd "$HOME/work/finetune"; source "$HOME/venv/bin/activate"
L=$HOME/logs; D=$HOME/data; MODEL=$HOME/models/Qwen3-ASR-1.7B
step() { echo; echo "===== $(date '+%F %T') $1 ====="; }

step "14a cut segments from full-talk audio"
python 14a_cut_segments.py --raw $D/gosim/full/labels_raw.jsonl --audio_dir $D/gosim_audio --workers 24 || exit 1
echo "segment wavs now: $(find $D/gosim/full/segments -name '*.wav' | wc -l)"

step "14 distil labels (base + per-talk keywords, consistency-filtered)"
python 14_distill_labels.py --raw $D/gosim/full/labels_raw.jsonl --fixed $D/gosim/full/labels_fixed.jsonl \
  --splits $D/gosim_labels/sft --terms termdata/terms_judged.tsv --model $MODEL --out $D/gosim_distill \
  2>&1 | grep -vE "tokenizer|repo_utils|INFO|WARNING|Processed" | tee $L/distill.log || exit 1

step "15 build mixC"
python 15_build_mixC.py --distill $D/gosim_distill/train.jsonl --mixA $D/termmix/mixA --out $D/termmix/mixC || exit 1

step "train mixC + evals"
MIXES=mixC EPOCHS=${EPOCHS:-2} LR=${LR:-1e-5} SKIP_VERIFY=1 bash run_termtrain.sh
echo ROUND3_DONE
