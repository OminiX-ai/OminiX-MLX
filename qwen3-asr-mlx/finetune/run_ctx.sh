#!/bin/bash
# Prompt-variant sweep on the base model (GOSIM held-out talks).
cd "$HOME/work/finetune"; source "$HOME/venv/bin/activate"; L=$HOME/logs
for cfg in "none zh" "talk bilingual" "talk bare" "meta zh" "meta bilingual" "meta bare"; do
  set -- $cfg
  echo "===== $(date '+%T') context=$1 style=$2 ====="
  python eval_terms.py --test "$HOME/data/gosim_test/test.jsonl" --terms termdata/terms_judged.tsv --context $1 --style $2 \
    --meta_dir "$HOME/data/gosim_meta" --models "$HOME/models/Qwen3-ASR-1.7B" --out_dir "$L/ctx_${1}_$2" 2>&1 \
    | grep -E "pooled CER|echo guard|meta list|Error|Traceback" | cut -c1-500
done
echo CTX_DONE
