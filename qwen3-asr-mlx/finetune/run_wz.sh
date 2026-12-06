#!/bin/bash
# Wenzhou dialect (box): proofread the subtitle labels, build mixW (Wenzhou + mixA replay), train with the audio
# encoder UNFROZEN, evaluate zero-shot base vs checkpoints on the Wenzhou test split, KeSpeech, AISHELL-1 and the
# GOSIM term test (hyps for the subtitle benchmark on the Mac).
#   expects ~/data/wz_sft/{train,dev,test}.jsonl + wav/ uploaded from the Mac (20_cues_to_segments.py output)
#   EPOCHS=2 LR=1e-5 WZ_REPEAT=1 REPLAY_HOURS=0 bash run_wz.sh
set -uo pipefail
cd "$HOME/work/finetune"; source "$HOME/venv/bin/activate"
export MODEL=${MODEL:-$HOME/models/Qwen3-ASR-1.7B}
EPOCHS=${EPOCHS:-2}; LR=${LR:-1e-5}; RUN=${RUN:-mixW}; D=$HOME/data; L=$HOME/logs; mkdir -p "$L"
WZ=${WZ:-$D/wz_sft}            # Wenzhou split dir (wz_sft, or wz_sft_c = train without single-cue clips < 5 s)
step() { echo; echo "===== $(date '+%F %T') $1 ====="; }

# the jsonl files were written on the Mac: point the audio paths at the box copy (idempotent)
sed -i -E "s#/Users/[^/]+/\.OminiX/data/#$HOME/data/#g" $WZ/train.jsonl $WZ/dev.jsonl $WZ/test.jsonl
n_missing=$(python - <<EOF
import json, os
rows = [json.loads(l) for l in open("$WZ/test.jsonl")]
print(sum(not os.path.exists(r["audio"]) for r in rows))
EOF
)
[ "$n_missing" = "0" ] || { echo "ABORT: $n_missing test wavs missing under $D/wz_sft/wav (upload incomplete?)"; exit 1; }

if [ "${SKIP_CLEAN:-0}" != "1" ] && ! grep -q ref_ocr "$WZ/train.jsonl"; then
  step "20b proofread OCR labels with Qwen3.8-27B"
  "$HOME/venv_llm/bin/python" 20b_clean_labels.py --files $WZ/train.jsonl $WZ/dev.jsonl $WZ/test.jsonl \
    --llm "$HOME/models/Qwen3.8-27B" --log "$L/wz_clean_changes.jsonl" 2>&1 | grep -vE "INFO|WARNING|it/s" | tail -40
fi

step "21 build $RUN"
python 21_build_mixW.py --wz $WZ --mixA $D/termmix/mixA --out $D/termmix/$RUN \
  --wz_repeat "${WZ_REPEAT:-1}" --replay_hours "${REPLAY_HOURS:-0}" || exit 1

if [ "${SKIP_BASE:-0}" != "1" ]; then
  step "zero-shot: base on the Wenzhou test split"
  python eval_cer.py --test $WZ/test.jsonl --models "$MODEL" 2>&1 | grep -vE "INFO|WARNING" | tee "$L/wz_eval_base.txt"
fi

N=$(wc -l < "$D/termmix/$RUN/train.jsonl"); STEPS=$(( (N + 127) / 128 ))
step "SFT $RUN ($N rows, $STEPS steps/epoch, $EPOCHS epochs, lr $LR, FREEZE_AUDIO=${FREEZE_AUDIO:-0}, AUDIO_LR_SCALE=${AUDIO_LR_SCALE:-1})"
rm -rf "$HOME/runs/$RUN"
FREEZE_AUDIO=${FREEZE_AUDIO:-0} AUDIO_LR_SCALE=${AUDIO_LR_SCALE:-1} SAVE_STEPS=$STEPS SAVE_LIMIT=$((EPOCHS + 1)) \
  bash run_sft.sh "$D/termmix/$RUN" "$HOME/runs/$RUN" "$EPOCHS" "$LR" > "$L/sft_$RUN.log" 2>&1 \
  || { echo "SFT_FAILED $RUN"; tail -30 "$L/sft_$RUN.log"; exit 1; }
grep -E "'loss'|eval_loss" "$L/sft_$RUN.log" | tail -4
CKPTS=($(ls -d "$HOME"/runs/$RUN/checkpoint-* | sort -t- -k2 -n))
echo "checkpoints: ${CKPTS[*]}"

step "eval: Wenzhou test split (CER vs subtitles)"
python eval_cer.py --test $WZ/test.jsonl --models "${CKPTS[@]}" --dump "$L/wz_dump_$RUN.jsonl" 2>&1 | grep -vE "INFO|WARNING" | tee "$L/wz_eval_$RUN.txt"
step "eval: KeSpeech + AISHELL-1 (Mandarin regression)"
python eval_bench.py --bench kespeech --data $D/bench/KeSpeech/data --models "${CKPTS[@]}" 2>&1 | grep -vE "INFO|WARNING" | tee "$L/wz_kespeech_$RUN.txt"
python eval_bench.py --bench aishell1 --data $D/bench/aishell1_test/data --models "${CKPTS[@]}" 2>&1 | grep -vE "INFO|WARNING" | tee "$L/wz_aishell_$RUN.txt"
step "eval: GOSIM term test (hyps for the subtitle benchmark)"
python eval_terms.py --test $D/gosim_test/test.jsonl --terms termdata/terms_judged.tsv --models "${CKPTS[@]}" \
  --out_dir "$L/terms" 2>&1 | grep -vE "INFO|WARNING" | tail -8
echo WZ_DONE
