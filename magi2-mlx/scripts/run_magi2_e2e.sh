#!/bin/bash
# End-to-end 4-Mac MAGI-2 NVFP4 text-to-video+audio pipeline:
#   1. Qwen3.5-27B-8bit prompt encoding (layer 61 / hidden_states[-3]) -> cond.safetensors
#   2. 4-Mac JACCL TB5 RDMA 482B NVFP4 denoising (magi2-generate)    -> latents.safetensors
#   3. Pure Rust MLX TurboVAED + EAR_VAE 44.1 kHz decoding           -> output.mp4 (+ .wav)
#
# Usage:
#   ./run_magi2_e2e.sh --prompt "..." --out /tmp/magi2.mp4 [--seconds 5] [--resolution 540p] [--fps 12.5] [--steps 16] [--dense-bits 16|8] [--sync]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="/Users/Shared/models/MAGI-2-NVFP4"
QWEN_DIR="/Users/Shared/models/Qwen3.5-27B-8bit"
DECODE_BIN="/Users/Shared/src/OminiX-MLX-monorepo/target/release/magi2-decode"
MLX_LIB="/Users/Shared/models/MAGI-2-NVFP4/bin"

PROMPT=""
OUT_MP4="/Users/Shared/models/MAGI-2-NVFP4/out_magi2.mp4"
SECONDS_DUR="5.0"
RESOLUTION="540p"
ASPECT="16:9"
FPS="12.5"
STEPS="16"
SEED="42"
DENSE_BITS="${MAGI2_DENSE_BITS:-16}"
STREAM_MOE="${MAGI2_STREAM_MOE:-0}"
TEACACHE="${MAGI2_TEACACHE:-0.0}"
SAGE_ATTN="${MAGI2_SAGE_ATTN:-1}"
SOL_KEEP="${MAGI2_SOL_KEEP:-auto}"
UPSCALE_ANE="0"
INTERP_FPS="1"
IMAGE_PATH=""
REF_GROUPS=""
TRANSPORT_FLAG="--jaccl"
SYNC_FLAG=""
PORT="61490"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prompt) PROMPT="$2"; shift 2 ;;
    --out) OUT_MP4="$2"; shift 2 ;;
    --seconds) SECONDS_DUR="$2"; shift 2 ;;
    --resolution) RESOLUTION="$2"; shift 2 ;;
    --aspect-ratio) ASPECT="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --dense-bits) DENSE_BITS="$2"; shift 2 ;;
    --stream-moe) STREAM_MOE="$2"; shift 2 ;;
    --teacache) TEACACHE="$2"; shift 2 ;;
    --sage-attn) SAGE_ATTN="$2"; shift 2 ;;
    --sol-keep) SOL_KEEP="$2"; shift 2 ;;
    --upscale-ane) UPSCALE_ANE="$2"; shift 2 ;;
    --interp-fps) INTERP_FPS="$2"; shift 2 ;;
    --image) IMAGE_PATH="$2"; shift 2 ;;
    --ref-groups) REF_GROUPS="$2"; shift 2 ;;
    --tcp) TRANSPORT_FLAG="--tcp"; shift ;;
    --jaccl) TRANSPORT_FLAG="--jaccl"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --sync) SYNC_FLAG="--sync"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$PROMPT" ]]; then
  echo "Usage: $0 --prompt \"...\" --out /path/to/out.mp4" >&2
  exit 2
fi

WORK_DIR="$(dirname "$OUT_MP4")"
STEM="$(basename "$OUT_MP4" .mp4)"
COND_PATH="$WORK_DIR/${STEM}_cond.safetensors"
LATENTS_PATH="$WORK_DIR/${STEM}_latents.safetensors"
WAV_PATH="$WORK_DIR/${STEM}.wav"
mkdir -p "$WORK_DIR"

ENCODE_EXTRA=()
if [[ -n "$REF_GROUPS" ]]; then
  ENCODE_EXTRA+=(--ref-groups "$REF_GROUPS")
fi

echo "=== [1/3] Qwen3.5-27B-8bit Prompt Encoding ==="
env -u DYLD_LIBRARY_PATH /Users/Shared/h3-agy/venv/bin/python \
  "$SCRIPT_DIR/encode_qwen35_prompt.py" \
  --model-path "$QWEN_DIR" \
  --prompt "$PROMPT" \
  "${ENCODE_EXTRA[@]}" \
  --out "$COND_PATH"

GEN_EXTRA=(--teacache "$TEACACHE" --sage-attn "$SAGE_ATTN" --sol-keep "$SOL_KEEP")
if [[ -n "$IMAGE_PATH" ]]; then
  GEN_EXTRA+=(--image "$IMAGE_PATH")
fi
if [[ -n "$REF_GROUPS" ]]; then
  GEN_EXTRA+=(--ref-groups "$REF_GROUPS")
fi

echo "=== [2/3] 4-Mac MAGI-2 (482B NVFP4, $TRANSPORT_FLAG, dense_bits=$DENSE_BITS, stream_moe=$STREAM_MOE, teacache=$TEACACHE, sage_attn=$SAGE_ATTN, sol_keep=$SOL_KEEP) Denoising ==="
"$SCRIPT_DIR/launch4_magi2.sh" $SYNC_FLAG "$TRANSPORT_FLAG" --port "$PORT" --dense-bits "$DENSE_BITS" --stream-moe "$STREAM_MOE" --sage-attn "$SAGE_ATTN" --sol-keep "$SOL_KEEP" \
  --model-dir "$MODEL_DIR" \
  --cond "$COND_PATH" \
  --out "$LATENTS_PATH" \
  --seconds "$SECONDS_DUR" \
  --resolution "$RESOLUTION" \
  --aspect-ratio "$ASPECT" \
  --fps "$FPS" \
  --steps "$STEPS" \
  --seed "$SEED" \
  "${GEN_EXTRA[@]}"

echo "=== [3/3] Pure Rust MLX TurboVAED + EAR_VAE (44.1 kHz Stereo) Decoding (upscale_ane=$UPSCALE_ANE, interp_fps=${INTERP_FPS}x) ==="
env DYLD_LIBRARY_PATH="$MLX_LIB" "$DECODE_BIN" \
  --model-dir "$MODEL_DIR" \
  --latents "$LATENTS_PATH" \
  --out "$OUT_MP4" \
  --wav "$WAV_PATH" \
  --fps "$FPS" \
  --upscale-ane "$UPSCALE_ANE" \
  --interp-fps "$INTERP_FPS"

echo "=== DONE: $OUT_MP4 (audio: $WAV_PATH) ==="
