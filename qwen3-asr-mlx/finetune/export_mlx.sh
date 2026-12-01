#!/bin/bash
# Mac side: convert a Qwen3-ASR HF checkpoint (base or fine-tuned) to the 8-bit MLX layout the
# qwen3-asr-mlx crate loads (audio_tower.* unquantized, model.* affine 8-bit group 64 — mlx-audio's
# Qwen3-ASR class excludes audio_tower from quantization by itself), then sanity-check it.
#
# usage: export_mlx.sh <hf_checkpoint_dir> <mlx_out_dir> [snippet.wav ...]
set -euo pipefail
HF=${1:?hf checkpoint dir}; OUT=${2:?mlx output dir}; shift 2
REF=${REF:-$HOME/.OminiX/models/qwen3-asr-1.7b}   # mlx-community/Qwen3-ASR-1.7B-8bit, the crate's current model
CRATE=${CRATE:-$(cd "$(dirname "$0")/.." && pwd)}

echo "== convert $HF -> $OUT (8-bit, group 64)"
rm -rf "$OUT"
python -m mlx_audio.convert --hf-path "$HF" --mlx-path "$OUT" -q --q-bits 8 --q-group-size 64 --q-mode affine --model-domain stt
# the crate rebuilds tokenizer.json from vocab.json + merges.txt if absent; copy them if convert didn't
for f in tokenizer.json vocab.json merges.txt tokenizer_config.json preprocessor_config.json; do
  [ -f "$OUT/$f" ] || { [ -f "$HF/$f" ] && cp "$HF/$f" "$OUT/"; }
done
du -sh "$OUT"; python - "$OUT" <<'PY'
import json, sys, glob
from safetensors import safe_open
out = sys.argv[1]; cfg = json.load(open(f"{out}/config.json"))
print("quantization:", cfg.get("quantization"), "| arch:", cfg.get("architectures"))
q = fp = 0
for f in glob.glob(f"{out}/*.safetensors"):
    with safe_open(f, "np") as s:
        for k in s.keys():
            if k.endswith(".scales"): q += 1
            if k.startswith("audio_tower") and k.endswith(".weight"): fp += 1
print(f"quantized tensors (scales): {q}; audio_tower weights (unquantized): {fp}")
PY

if [ $# -gt 0 ]; then
  echo "== parity vs reference MLX model on $# snippet(s) (mlx-audio runtime)"
  python - "$OUT" "$REF" "$@" <<'PY'
import sys
from mlx_audio.stt import load
new, ref, files = sys.argv[1], sys.argv[2], sys.argv[3:]
a, b = load(new), load(ref)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)) if "__file__" in globals() else ".")
try:
    from common import cer
except ImportError:
    cer = None
for f in files:
    ta, tb = a.generate(f, language="Chinese", max_tokens=256).text, b.generate(f, language="Chinese", max_tokens=256).text
    d = f" (char diff {cer(tb, ta):.1%})" if cer else ""
    print(f"-- {f.split('/')[-1]}{d}\n   new: {ta[:100]}\n   ref: {tb[:100]}")
PY
  echo "== crate load test (Rust example)"
  (cd "$CRATE" && cargo run --release --example transcribe -- "$OUT" "$1" --language Chinese 2>&1 | tail -3)
fi
echo EXPORT_DONE
