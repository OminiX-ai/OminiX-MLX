#!/usr/bin/env python3
"""Encode MAGI-2 prompt (+ optional reference images) using local MLX Qwen3.5-27B-8bit.

Matches `/Users/Shared/src/MAGI-2-ref/inference/model/text_encoder.py` verbatim:
  - Same Chinese RULES prefix + "User Prompt:\n" + prompt chat message
  - Rebuilds the token tail after "User Prompt:" so "\n" and <prompt> are tokenized
    separately (matching MAGI-2's BPE boundary convention)
  - Extracts hidden states after decoder layer 61 (0-indexed, two layers below the top
    of the 64 decoder layers = `result.hidden_states[-3]` in HF transformers, BEFORE
    the final RMSNorm) for `[prompt_start:]` -> `[L, 5120]` BF16
  - Writes `cond.safetensors` with `text` ([L, 5120] bfloat16) for `magi2-generate`.
"""

import argparse
import os
import time
from typing import List

import mlx.core as mx
import numpy as np
from mlx_vlm import load as vlm_load
from PIL import Image

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # 0-indexed layer 61 of 64 layers (layers 0..63 -> 2 below top = hidden_states[-3])
FEATURE_DIM = 5120


def _find(ids: List[int], needle: List[int], after: int = 0) -> int:
    for idx in range(after, len(ids) - len(needle) + 1):
        if ids[idx : idx + len(needle)] == needle:
            return idx
    raise ValueError(f"missing Qwen marker {needle}")


def build_inputs(processor, prompt: str, ref_images: List[str]):
    content = [{"type": "text", "text": RULES}]
    for ordinal, img_path in enumerate(ref_images, 1):
        img = Image.open(img_path).convert("RGB")
        content.append({"type": "text", "text": f"ref_{ordinal} / figure_{ordinal}: "})
        content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": "\n"})
    content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})

    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="np",
    )

    tokenizer = processor.tokenizer
    ids = inputs["input_ids"][0].tolist()
    label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
    separator = _find(ids, label) + len(label)
    end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
    delimiter = tokenizer.encode("\n", add_special_tokens=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")

    tail = delimiter + prompt_ids
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in inputs:
            val = inputs[key]
            old = val[0].tolist()
            fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
            rebuilt = [old[:separator] + fill + old[prompt_end:]]
            if isinstance(val, mx.array):
                inputs[key] = mx.array(rebuilt, dtype=val.dtype)
            else:
                inputs[key] = np.asarray(rebuilt, dtype=val.dtype)

    prompt_start = separator + len(delimiter)
    return inputs, prompt_start


def _to_mx(val):
    if val is None:
        return None
    return val if isinstance(val, mx.array) else mx.array(val)


def encode_prompt(model_path: str, prompt: str, ref_images: List[str], out_path: str):
    t0 = time.time()
    print(f"[encode_qwen35] Loading {model_path}...", flush=True)
    model, processor = vlm_load(model_path)
    lm = model.language_model.model
    n_layers = len(lm.layers)
    hidden_size = model.config.text_config.hidden_size
    assert n_layers == 64 and hidden_size == FEATURE_DIM, (
        f"Expected Qwen3.5-27B (64 layers, dim=5120), got ({n_layers}, {hidden_size})"
    )
    print(f"[encode_qwen35] Loaded Qwen3.5-27B in {time.time() - t0:.2f}s", flush=True)

    t1 = time.time()
    inputs, prompt_start = build_inputs(processor, prompt, ref_images)
    input_ids = _to_mx(inputs["input_ids"])
    mask = _to_mx(inputs.get("attention_mask"))
    pixel_values = _to_mx(inputs.get("pixel_values"))
    image_grid_thw = _to_mx(inputs.get("image_grid_thw"))

    emb = model.get_input_embeddings(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mask=mask,
    )

    hidden_sink: List[mx.array] = []
    # Run layers 0..=61 via mlx_vlm's native capture_layer_ids hook (exact hidden_states[-3] before final norm!)
    _ = lm(
        inputs=None,
        inputs_embeds=emb.inputs_embeds,
        position_ids=emb.position_ids,
        capture_layer_ids=[FEATURE_LAYER],
        hidden_sink=hidden_sink,
    )
    assert len(hidden_sink) == 1, f"expected 1 captured layer, got {len(hidden_sink)}"
    feat = hidden_sink[0][0, prompt_start:, :].astype(mx.bfloat16)
    mx.eval(feat)

    # Verify finite
    feat_f32 = feat.astype(mx.float32)
    mx.eval(feat_f32)
    arr_np = np.array(feat_f32)
    assert np.isfinite(arr_np).all(), "Non-finite text features produced!"
    rms = float(np.sqrt(np.mean(arr_np ** 2)))
    print(
        f"[encode_qwen35] Encoded total_tokens={input_ids.shape[1]}, prompt_start={prompt_start}, "
        f"text_feat={tuple(feat.shape)} bf16, rms={rms:.4f} in {time.time() - t1:.2f}s",
        flush=True,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mx.save_safetensors(out_path, {"text": feat})
    print(f"[encode_qwen35] WROTE {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Encode MAGI-2 prompt features with MLX Qwen3.5-27B-8bit")
    ap.add_argument("--model-path", default="/Users/Shared/models/Qwen3.5-27B-8bit")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--ref-image", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    encode_prompt(args.model_path, args.prompt, args.ref_image, args.out)


if __name__ == "__main__":
    main()
