#!/bin/bash
# Round 2: base + keyword prompt (per-talk oracle list, global list), then mixA2 (English-heavy GOSIM
# replay upsampled 3x) at LR 5e-6 for 1 epoch, evaluated like round 1.
set -uo pipefail
cd "$HOME/work/finetune"; source "$HOME/venv/bin/activate"
L=$HOME/logs; D=$HOME/data/termmix; MODEL=$HOME/models/Qwen3-ASR-1.7B
for C in talk global; do
  echo "===== $(date '+%F %T') base + context $C ====="
  python eval_terms.py --test "$HOME/data/gosim_test/test.jsonl" --terms termdata/terms_judged.tsv --context $C \
    --models "$MODEL" --out_dir "$L/terms_ctx_$C" 2>&1 | grep -vE "tokenizer|ERROR|INFO|WARN|Processed" | tee "$L/eval_terms_ctx_$C.txt"
done
mkdir -p $D/mixA2 && cp $D/mixA/dev.jsonl $D/mixA2/ && python3 - <<PY
import json, re, random
LAT = re.compile(r"[A-Za-z][A-Za-z0-9.+#_-]*")
rows = [json.loads(l) for l in open("$D/mixA/train.jsonl")]
eng = [r for r in rows if r["source"] == "gosim" and len(LAT.findall(r["text"].split("<asr_text>")[-1])) >= 12]
out = rows + eng * 2
random.Random(0).shuffle(out)
with open("$D/mixA2/train.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"mixA2: {len(rows)} + {2*len(eng)} upsampled English-heavy GOSIM rows ({len(eng)} unique, {sum(r['duration'] for r in eng)/3600:.2f} h)")
PY
MIXES=mixA2 EPOCHS=1 LR=5e-6 SKIP_VERIFY=1 bash run_termtrain.sh
