#!/usr/bin/env python3
"""Encode MAGI-2 prompt (+ optional R2V reference images/videos/audios) using local MLX Qwen3.5-27B-8bit.

Matches `/Users/Shared/src/MAGI-2-ref/inference/model/text_encoder.py` verbatim:
  - Same Chinese RULES prefix + per-slot `ref_N / {figure|video|audio}_M: <media>\n` + `"User Prompt:\n" + prompt`
  - Rebuilds the token tail after `"User Prompt:"` so `"\n"` and `<prompt>` are tokenized
    separately (matching MAGI-2's BPE boundary convention)
  - Extracts hidden states after decoder layer 61 (0-indexed, two layers below the top
    of the 64 decoder layers = `result.hidden_states[-3]` in HF transformers, BEFORE
    the final RMSNorm) for `[prompt_start:]` -> `[L, 5120]` BF16
  - Writes `cond.safetensors` with `text` ([L, 5120] bfloat16) for `magi2-generate` / `magi2-daemon`.
"""

import argparse
import json
import math
import os
import subprocess
import time
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np
from mlx_vlm import load as vlm_load
from PIL import Image, ImageOps

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
MAX_REFERENCE_SECONDS = 30.0
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # 0-indexed layer 61 of 64 layers (layers 0..63 -> 2 below top = hidden_states[-3])
FEATURE_DIM = 5120


def _find(ids: List[int], needle: List[int], after: int = 0) -> int:
    for idx in range(after, len(ids) - len(needle) + 1):
        if ids[idx : idx + len(needle)] == needle:
            return idx
    raise ValueError(f"missing Qwen marker {needle}")


def _load_image_rgb(path: str) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def _extract_video_frames(path: str) -> List[Image.Image]:
    """Decode up to 30s at 2 fps using ffmpeg (falls back to single frame if unavailable)."""
    ffmpeg = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "ffmpeg"
    ffprobe = "/opt/homebrew/bin/ffprobe" if os.path.exists("/opt/homebrew/bin/ffprobe") else "ffprobe"
    probe = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json", path,
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    stream = info["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])
    dur = min(float(info.get("format", {}).get("duration", 5.0)), MAX_REFERENCE_SECONDS)
    fps = min(QWEN_VIDEO_FPS, (QWEN_MAX_VIDEO_FRAMES - 1) / max(dur, 0.1))
    # Snap dimensions to multiple of 32 around max 512px short side for Qwen3.5-VL
    scale = min(1.0, 512.0 / max(min(w, h), 1))
    rw = max(32, int(round(w * scale / 32.0)) * 32)
    rh = max(32, int(round(h * scale / 32.0)) * 32)
    out = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", path,
            "-map", "0:V:0", "-an", "-sn",
            "-vf", f"fps={fps:.6f},scale={rw}:{rh}:flags=lanczos",
            "-frames:v", str(QWEN_MAX_VIDEO_FRAMES),
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ],
        capture_output=True, check=True,
    ).stdout
    fbytes = rw * rh * 3
    frames = [Image.frombytes("RGB", (rw, rh), out[i : i + fbytes]) for i in range(0, len(out) - (len(out) % fbytes), fbytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames


def parse_ref_groups(ref_groups_arg: str, ref_images: List[str]) -> List[Dict[str, str]]:
    groups: List[Dict[str, str]] = []
    if ref_groups_arg:
        raw = open(ref_groups_arg, "r", encoding="utf-8").read() if os.path.isfile(ref_groups_arg) else ref_groups_arg
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("--ref-groups must be a JSON list of objects")
        for g in parsed:
            if isinstance(g, dict) and any(k in g for k in ("image_path", "video_path", "audio_path")):
                groups.append(g)
    for img_path in ref_images:
        groups.append({"image_path": img_path})
    return groups


def build_inputs(processor, prompt: str, groups: List[Dict[str, str]]):
    content: List[Dict[str, Any]] = [{"type": "text", "text": RULES}]
    counts = {"image": 0, "video": 0, "audio": 0}
    for ordinal, group in enumerate(groups, 1):
        kind = next(k for k in ("image", "video", "audio") if (k + "_path") in group)
        counts[kind] += 1
        label_name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
        content.append({"type": "text", "text": f"ref_{ordinal} / {label_name}_{counts[kind]}: "})
        path = group[kind + "_path"]
        if kind == "image":
            content.append({"type": "image", "image": _load_image_rgb(path)})
        elif kind == "video":
            frames = _extract_video_frames(path)
            content.append({"type": "video", "video": frames})
        else:
            content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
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


def encode_prompt(model_path: str, prompt: str, groups: List[Dict[str, str]], out_path: str):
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
    inputs, prompt_start = build_inputs(processor, prompt, groups)
    input_ids = _to_mx(inputs["input_ids"])
    mask = _to_mx(inputs.get("attention_mask"))
    pixel_values = _to_mx(inputs.get("pixel_values"))
    image_grid_thw = _to_mx(inputs.get("image_grid_thw"))
    pixel_values_videos = _to_mx(inputs.get("pixel_values_videos"))
    video_grid_thw = _to_mx(inputs.get("video_grid_thw"))

    kwargs: Dict[str, Any] = dict(
        input_ids=input_ids,
        pixel_values=pixel_values if pixel_values is not None else pixel_values_videos,
        image_grid_thw=image_grid_thw,
        mask=mask,
    )
    if video_grid_thw is not None:
        kwargs["video_grid_thw"] = video_grid_thw
    emb = model.get_input_embeddings(**kwargs)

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
        f"groups={len(groups)}, text_feat={tuple(feat.shape)} bf16, rms={rms:.4f} in {time.time() - t1:.2f}s",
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
    ap.add_argument("--ref-groups", default="", help="JSON string or path to reference_groups list")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    groups = parse_ref_groups(args.ref_groups, args.ref_image)
    encode_prompt(args.model_path, args.prompt, groups, args.out)


if __name__ == "__main__":
    main()
