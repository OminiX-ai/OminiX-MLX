#!/bin/bash
# Term training (steps 12-13): train mixA (with GOSIM replay) and mixB (without), then evaluate
# base (eval_terms only; benchmarks from base_eval.sh) vs both mixes (each pass's checkpoint) on term recall, ASCEND, KeSpeech and AISHELL-1.
#   EPOCHS=2 LR=1e-5 bash run_termtrain.sh
set -uo pipefail
cd "$HOME/work/finetune"; source "$HOME/venv/bin/activate"
export MODEL=${MODEL:-$HOME/models/Qwen3-ASR-1.7B} FREEZE_AUDIO=1
EPOCHS=${EPOCHS:-2}; LR=${LR:-1e-5}; D=$HOME/data/termmix; L=$HOME/logs
step() { echo; echo "===== $(date '+%F %T') $1 ====="; }
if [ "${SKIP_VERIFY:-0}" != "1" ]; then
  step "10b verify TTS clips with base ASR (drop truncated/garbled)"
  python 10b_verify_tts.py --mixes $D/mixA/train.jsonl $D/mixA/dev.jsonl $D/mixB/train.jsonl $D/mixB/dev.jsonl \
    --terms_from $HOME/data/termsynth/sft/train.jsonl,$HOME/data/termsynth/sft/dev.jsonl \
    --clean_dir $HOME/data/termsynth/sft/wav_clean --model "$MODEL" --out_dir "$L/tts_verify" || { echo VERIFY_FAILED; exit 1; }
fi
CKPTS=()
for MIX in ${MIXES:-mixA mixB}; do
  N=$(wc -l < "$D/$MIX/train.jsonl"); STEPS_PER_EPOCH=$(( (N + 127) / 128 ))
  step "SFT $MIX ($N rows, $STEPS_PER_EPOCH steps/epoch, $EPOCHS epochs, lr $LR)"
  rm -rf "$HOME/runs/$MIX"
  SAVE_STEPS=$STEPS_PER_EPOCH SAVE_LIMIT=$((EPOCHS + 1)) bash run_sft.sh "$D/$MIX" "$HOME/runs/$MIX" "$EPOCHS" "$LR" > "$L/sft_$MIX.log" 2>&1 \
    || { echo "SFT_FAILED $MIX"; tail -30 "$L/sft_$MIX.log"; continue; }
  grep -E "'loss'|eval_loss" "$L/sft_$MIX.log" | tail -4
  CKPTS+=($(ls -d "$HOME"/runs/$MIX/checkpoint-* | sort -t- -k2 -n))
done
echo "checkpoints: ${CKPTS[*]}"
step "eval: term recall + CER on held-out GOSIM talks"
python eval_terms.py --test "$HOME/data/gosim_test/test.jsonl" --terms termdata/terms_judged.tsv \
  --models "$MODEL" "${CKPTS[@]}" --out_dir "$L/terms" | tee "$L/eval_terms.txt"
step "eval: ASCEND test (code-switching, MER)"
python eval_bench.py --bench ascend --data "$HOME/data/bench/ASCEND/main" --split_glob 'test-*.parquet' --metric mer \
  --models "${CKPTS[@]}" --out_dir "$L/bench_out" | tee "$L/eval_ascend.txt"
step "eval: KeSpeech test (accented Mandarin)"
python eval_bench.py --bench kespeech --data "$HOME/data/bench/KeSpeech/data" \
  --models "${CKPTS[@]}" --out_dir "$L/bench_out" | tee "$L/eval_kespeech.txt"
step "eval: AISHELL-1 test"
python eval_bench.py --bench aishell1 --data "$HOME/data/bench/aishell1_test/data" \
  --models "${CKPTS[@]}" --out_dir "$L/bench_out" | tee "$L/eval_aishell1.txt"
echo TERMTRAIN_DONE
