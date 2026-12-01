#!/bin/bash
# After the ASR labeling run (labels_raw.jsonl): local LLM merge -> filter/split -> fine-tune -> eval.
# usage: run_full_post.sh [epochs]   (env: D=data dir, LLM=merge model, MODEL=base ASR model)
set -uo pipefail
EPOCHS=${1:-2}
D=${D:-$HOME/data/gosim}
LLM=${LLM:-$HOME/models/Qwen3.8-27B}
LLM_PY=${LLM_PY:-$HOME/venv_llm/bin/python}   # vLLM 0.32 venv (Qwen3.5-family archs); ASR steps use ~/venv
export MODEL=${MODEL:-$HOME/models/Qwen3-ASR-1.7B}
source "$HOME/venv/bin/activate"; cd "$HOME/work/finetune"
step() { echo; echo "===== $(date '+%F %T') $1 ====="; }

if [ "${SKIP_MERGE:-0}" != "1" ]; then
  step "05 local merge ($LLM)"
  "$LLM_PY" 05_merge_local.py --inp "$D/full/labels_raw.jsonl" --out "$D/full/labels.jsonl" --yt_dir "$D/yt" \
      --llm "$LLM" --gpu_mem 0.85 || { echo MERGE_FAILED; exit 1; }
fi

if [ "${SKIP_FILTER:-0}" != "1" ]; then
  step "06 post-review label fixes"
  python 06_fix_labels.py --inp "$D/full/labels.jsonl" --out "$D/full/labels_fixed.jsonl" --yt_dir "$D/yt" || { echo FIX_FAILED; exit 1; }

  step "03 filter + split (baseline CER)"
  rm -rf "$D/full/sft"
  python 03_filter_split.py --segments "$D/full/labels_fixed.jsonl" --out_dir "$D/full/sft" --model "$MODEL" \
      --yt_dir "$D/yt" --gpu_mem 0.6 --context_mix "${CONTEXT_MIX:-none:1.0}" || { echo FILTER_FAILED; exit 1; }
fi
cp "$D/full/sft/baseline_report.json" "$HOME/logs/baseline_report_full.json"

RUN=${RUN:-sft2}
step "SFT ($EPOCHS epochs, lr ${LR:-5e-6}, FREEZE_AUDIO=${FREEZE_AUDIO:-1}) -> ~/runs/$RUN"
rm -rf "$HOME/runs/$RUN"
bash run_sft.sh "$D/full/sft" "$HOME/runs/$RUN" "$EPOCHS" "${LR:-5e-6}" || { echo SFT_FAILED; exit 1; }
LAST=$(ls -d "$HOME"/runs/"$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
echo "evaluating $LAST"

step "eval: base vs fine-tuned on held-out talks"
python eval_cer.py --test "$D/full/sft/test.jsonl" --models "$MODEL" "$LAST" --gpu_mem 0.6 | tee "$HOME/logs/eval_full.txt"

step "eval: public benchmarks (human labels)"
python eval_bench.py --bench kespeech --data "$HOME/data/bench/KeSpeech/data" --models "$MODEL" "$LAST" --gpu_mem 0.6 \
    --out_dir "$HOME/logs/bench_out" | tee "$HOME/logs/eval_kespeech.txt"
python eval_bench.py --bench aishell1 --data "$HOME/data/bench/aishell1_test/data" --models "$MODEL" "$LAST" --gpu_mem 0.6 \
    --out_dir "$HOME/logs/bench_out" | tee "$HOME/logs/eval_aishell1.txt"
echo POST_DONE
