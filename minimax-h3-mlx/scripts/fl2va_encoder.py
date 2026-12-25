#!/usr/bin/env python3
"""Lightweight resident MiniMax-H3 FL2VA Keyframe Pre-Encoder (~1.5 GB RAM on ms001).

Loads ONLY:
  1. VideoVAE 3D CNN spatial encoder (`encoder.*` + `quant_conv.*` only, ~250 MB; skips 9.5 GB 36-layer ViT decoder)
  2. Qwen3-VL VisionModel (`model.visual.*` only from shard 14/14, ~1.2 GB; skips 50-layer LLM already resident in h3-daemon!)

Produces a single compact `cond.safetensors` (~8-15 MB) with 100% bit-exact FL2VA conditioning tensors:
  - `cond_video_rows`  [N_cond, 96]       float32  (VideoVAE spatial posterior, seed=42, fp16 roundtrip, normalized, patchified)
  - `input_ids`        [seq]              int32
  - `token_tags`       [seq]              int32    (TAG_VIDEO=0 for vision blocks, TAG_TEXT=1 for text)
  - `visual_mask`      [seq]              int32    (1 at <|image_pad|> tokens, 0 elsewhere)
  - `vision_scattered` [seq, 5120]        bfloat16 (Qwen3-VL vision embeddings placed at visual_mask rows)
  - `deepstack_0..2`   [seq, 5120]        bfloat16 (DeepStack visual residuals for LLM layers 0, 1, 2)
  - `mrope_cos`        [1, 1, seq, 128]   float32  (exact interleaved 3D M-RoPE cos)
  - `mrope_sin`        [1, 1, seq, 128]   float32  (exact interleaved 3D M-RoPE sin)
"""
from __future__ import annotations

import base64
from concurrent.futures import Future
import io
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

BASELINE_DIR = "/Users/Shared/h3-agy/baselines/PipeNetwork_minimax-h3-mlx"
if BASELINE_DIR not in sys.path:
    sys.path.insert(0, BASELINE_DIR)

from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.qwen3_vl.config import ModelConfig, TextConfig, VisionConfig
from mlx_vlm.models.qwen3_vl.language import LanguageModel, Qwen3VLRotaryEmbedding
from mlx_vlm.models.qwen3_vl.vision import VisionModel
from transformers import AutoImageProcessor, AutoTokenizer

from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO
from minimax_h3_mlx.packing import (
    KEYFRAME_ENCODE_SEED,
    PIXEL_MEAN,
    PIXEL_STD,
    patchify_video_latents,
    prepare_keyframe_image,
)
from minimax_h3_mlx.video_vae import CausalConv3d, Encoder3d, VideoVAEConfig


def decode_image_input(data_or_path: str) -> Image.Image:
    """Accept a base64 string, data URI (`data:image/...;base64,...`), or existing file path."""
    s = data_or_path.strip()
    if s.startswith("data:"):
        _, b64 = s.split(",", 1)
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw))
    elif len(s) < 512 and os.path.isfile(s):
        img = Image.open(s)
    else:
        raw = base64.b64decode(s)
        img = Image.open(io.BytesIO(raw))
    return ImageOps.exif_transpose(img).convert("RGB")


class _RopeHelper:
    """Thin shim exposing `.config` for `LanguageModel.get_rope_index`."""
    def __init__(self, model_config: ModelConfig):
        self.config = model_config


class FL2VAKeyframeEncoder:
    """Resident ~1.5 GB MLX keyframe encoder (VideoVAE Encoder3d + Qwen3-VL VisionModel).

    All MLX Metal GPU execution (model loading + encoding) runs on a single dedicated worker thread
    so multi-threaded HTTP servers (`ThreadingHTTPServer`) never hit MLX stream thread-affinity errors.
    """

    def __init__(self, model_root: str = "/Users/Shared/models/MiniMax-H3/FL2VA"):
        self.root = Path(model_root)
        self._queue: "queue.Queue[Tuple[Any, Future]]" = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, name="fl2va-mlx-gpu", daemon=True)
        self._worker.start()
        self._run_on_worker(self._load_models)

    def _worker_loop(self) -> None:
        while True:
            fn, fut = self._queue.get()
            try:
                res = fn()
                fut.set_result(res)
            except BaseException as exc:
                fut.set_exception(exc)

    def _run_on_worker(self, fn):
        fut: Future = Future()
        self._queue.put((fn, fut))
        return fut.result()

    def _load_models(self) -> None:
        t0 = time.perf_counter()

        # 1. Load VideoVAE spatial encoder ONLY (`encoder.*` + `quant_conv.*`)
        vae_dir = self.root / "video_vae"
        wrap_cfg = json.loads((vae_dir / "config.json").read_text())
        src_cfg = json.loads((vae_dir / "source" / "config.json").read_text())
        self.vae_cfg = VideoVAEConfig(
            in_channels=int(src_cfg.get("in_channels", 3)),
            out_channels=int(src_cfg.get("out_ch", 3)),
            latent_channels=int(src_cfg.get("z_channels", 24)),
            block_out_channels=tuple(int(c) * int(src_cfg.get("ch", 128)) for c in src_cfg.get("ch_mult", [1, 2, 2, 4, 4, 8])),
            layers_per_block=int(src_cfg.get("num_res_blocks", 2)),
            spatial_downsample_factors=tuple(int(x) for x in src_cfg.get("s_ds", [2, 2, 2, 2, 1, 1])),
            temporal_downsample_factors=tuple(int(x) for x in src_cfg.get("t_ds", [1, 2, 2, 1, 1, 1])),
            latents_mean=tuple(float(x) for x in wrap_cfg["latents_mean"]),
            latents_std=tuple(float(x) for x in wrap_cfg["latents_std"]),
        )
        self.vae_encoder = Encoder3d(self.vae_cfg)
        self.quant_conv = CausalConv3d(2 * self.vae_cfg.latent_channels, 2 * self.vae_cfg.latent_channels, 1)

        vae_weights = mx.load(str(vae_dir / "source" / "model.safetensors"))
        enc_map = {}
        qconv_map = {}
        for k, v in vae_weights.items():
            if k.startswith("encoder."):
                arr = v.transpose(0, 2, 3, 4, 1) if v.ndim == 5 else v
                enc_map[k[len("encoder."):]] = arr.astype(mx.float32)
            elif k.startswith("quant_conv."):
                arr = v.transpose(0, 2, 3, 4, 1) if v.ndim == 5 else v
                qconv_map[k[len("quant_conv."):]] = arr.astype(mx.float32)
        del vae_weights

        self.vae_encoder.update(tree_unflatten(list(enc_map.items())))
        self.quant_conv.update(tree_unflatten(list(qconv_map.items())))
        mx.eval(self.vae_encoder.parameters(), self.quant_conv.parameters())
        t_vae = time.perf_counter() - t0

        # 2. Load Qwen3-VL VisionModel ONLY (`model.visual.*` from shard 14/14)
        t1 = time.perf_counter()
        te_dir = self.root / "text_encoder"
        raw_cfg = json.loads((te_dir / "config.json").read_text())
        text_raw = dict(raw_cfg["text_config"])
        text_raw["num_hidden_layers"] = 50
        self.text_cfg = TextConfig.from_dict(text_raw)
        self.vis_cfg = VisionConfig.from_dict(raw_cfg["vision_config"])
        self.model_cfg = ModelConfig.from_dict({
            **raw_cfg,
            "text_config": text_raw,
            "vision_config": raw_cfg["vision_config"],
            "model_type": raw_cfg.get("model_type", "qwen3_vl"),
        })
        self.model_cfg.text_config = self.text_cfg
        self.model_cfg.vision_config = self.vis_cfg

        self.vision = VisionModel(self.vis_cfg)
        idx = json.loads((te_dir / "model.safetensors.index.json").read_text())
        vis_shards = sorted({v for k, v in idx["weight_map"].items() if k.startswith("model.visual.")})
        expected_vis = {k for k, _ in tree_flatten(self.vision.parameters())}
        vis_map = {}
        for sh in vis_shards:
            for k, v in mx.load(str(te_dir / sh)).items():
                if k.startswith("model.visual."):
                    sub = k[len("model.visual."):]
                    if sub in expected_vis:
                        vis_map[sub] = v.astype(mx.bfloat16)
        missing = sorted(expected_vis - vis_map.keys())
        if missing:
            raise KeyError(f"Qwen3-VL vision missing {len(missing)} tensors: {missing[:4]}")
        self.vision.update(tree_unflatten(list(vis_map.items())))
        mx.eval(self.vision.parameters())

        self.image_token_id = int(raw_cfg["image_token_id"])
        self.vision_start_token_id = int(raw_cfg["vision_start_token_id"])
        self.vision_end_token_id = int(raw_cfg["vision_end_token_id"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.root / "tokenizer"))
        self.image_processor = AutoImageProcessor.from_pretrained(str(self.root / "processor"), use_fast=False)
        self.rotary_emb = Qwen3VLRotaryEmbedding(
            dim=self.text_cfg.head_dim,
            max_position_embeddings=self.text_cfg.max_position_embeddings,
            base=self.text_cfg.rope_theta,
            rope_scaling=self.text_cfg.rope_scaling,
        )
        self._rope_helper = _RopeHelper(self.model_cfg)
        self._latents_mean = mx.array(np.array(self.vae_cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        self._latents_std = mx.array(np.array(self.vae_cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        self._pixel_mean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        self._pixel_std = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
        t_vis = time.perf_counter() - t1
        print(
            f"[fl2va-encoder] Loaded VideoVAE.encoder ({t_vae:.2f}s) + Qwen3-VL Vision ({t_vis:.2f}s) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def _encode_keyframes_vae(
        self, prepared_images: List[Image.Image], height: int, width: int
    ) -> mx.array:
        """Exact MiniMax-H3 FL2VA spatial VideoVAE encode: seed=42 posterior sample + fp16 roundtrip."""
        mx.random.seed(KEYFRAME_ENCODE_SEED)
        rows = []
        channels = self.vae_cfg.latent_channels
        for prepared in prepared_images:
            if prepared.size != (width, height):
                prepared = prepare_keyframe_image(prepared, height, width, stretch=False)
            pixels = np.asarray(prepared, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
            pixels = (pixels / 255.0 - self._pixel_mean) / self._pixel_std
            # (1, 1, H, W, 3) channels-last
            x = mx.array(pixels).transpose(0, 2, 3, 4, 1)
            moments = self.quant_conv(self.vae_encoder(x))
            mean, logvar = moments[..., :channels], moments[..., channels:]
            logvar = mx.clip(logvar, -30.0, 20.0)
            std = mx.exp(0.5 * logvar)
            latent = mean + std * mx.random.normal(mean.shape)
            # (1, C, 1, H', W') + mandatory fp16 roundtrip matching upstream reference
            latent = latent.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
            normalized = (latent - self._latents_mean) / self._latents_std
            rows.append(patchify_video_latents(normalized, (1, 2, 2)))
        out = mx.concatenate(rows, axis=0)
        mx.eval(out)
        return out  # [N_cond, 96] float32

    def _encode_vision_and_mrope(self, prompt: str, images: List[Image.Image]):
        """Build exact Qwen3-VL request tokens, Vision+DeepStack scattered embeddings, and interleaved M-RoPE."""
        vision = self.image_processor(images=images, return_tensors="np")
        pixel_values = np.asarray(vision["pixel_values"])
        grid_np = np.asarray(vision["image_grid_thw"])
        merge = self.image_processor.merge_size ** 2
        start = self.vision_start_token_id
        pad = self.image_token_id
        end = self.vision_end_token_id

        token_ids: List[int] = []
        token_tags: List[int] = []
        for idx in range(len(images)):
            num_img_toks = int(grid_np[idx].prod()) // merge
            label_ids = self.tokenizer(f"<Picture {idx + 1}>: ", add_special_tokens=False)["input_ids"]
            vis_ids = [start] + [pad] * num_img_toks + [end]
            token_ids += label_ids + vis_ids
            token_tags += [TAG_TEXT] * len(label_ids) + [TAG_VIDEO] * len(vis_ids)

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids += prompt_ids
        token_tags += [TAG_TEXT] * len(prompt_ids)

        seq_len = len(token_ids)
        ids_mx = mx.array(np.array([token_ids], dtype=np.int32))
        grid_thw = mx.array(grid_np.astype(np.int32))

        hidden, deepstack_list = self.vision(
            mx.array(pixel_values).astype(mx.bfloat16), grid_thw, output_hidden_states=True
        )
        # Position IDs via exact mlx_vlm Qwen3-VL 3D M-RoPE index
        position_ids, _ = LanguageModel.get_rope_index(
            self._rope_helper, ids_mx, image_grid_thw=grid_thw, video_grid_thw=None, attention_mask=None
        )
        dummy_f32 = mx.zeros((1, seq_len, 1), dtype=mx.float32)
        mrope_cos, mrope_sin = self.rotary_emb(dummy_f32, position_ids)
        # Reshape to [1, 1, seq, head_dim] float32 so Rust applies straight to [1, H, seq, head_dim]!
        mrope_cos = mrope_cos.astype(mx.float32).reshape(1, 1, seq_len, -1)
        mrope_sin = mrope_sin.astype(mx.float32).reshape(1, 1, seq_len, -1)

        # Scatter vision_hidden and deepstack[0..3] into [seq, 5120] bfloat16 tensors for 1-op Rust fusion
        ids_np = np.array(token_ids, dtype=np.int32)
        vis_pos = np.where(ids_np == self.image_token_id)[0]
        vis_mask = (ids_np == self.image_token_id).astype(np.int32)
        assert len(vis_pos) == hidden.shape[0], f"vis_pos={len(vis_pos)} vs hidden={hidden.shape}"

        vis_idx = mx.array(vis_pos, dtype=mx.uint32)
        hidden_dim = hidden.shape[-1]

        vis_scat = mx.zeros((seq_len, hidden_dim), dtype=mx.bfloat16)
        vis_scat = vis_scat.at[vis_idx].add(hidden.astype(mx.bfloat16))

        ds_scats = []
        for ds in deepstack_list:
            buf = mx.zeros((seq_len, hidden_dim), dtype=mx.bfloat16)
            buf = buf.at[vis_idx].add(ds.astype(mx.bfloat16))
            ds_scats.append(buf)

        mx.eval(vis_scat, *ds_scats, mrope_cos, mrope_sin)
        return {
            "input_ids": mx.array(ids_np, dtype=mx.int32),
            "token_tags": mx.array(np.array(token_tags, dtype=np.int32), dtype=mx.int32),
            "visual_mask": mx.array(vis_mask, dtype=mx.int32),
            "vision_scattered": vis_scat,
            "deepstack_0": ds_scats[0],
            "deepstack_1": ds_scats[1],
            "deepstack_2": ds_scats[2],
            "mrope_cos": mrope_cos,
            "mrope_sin": mrope_sin,
        }

    def encode_to_safetensors(
        self,
        prompt: str,
        first_frame: Image.Image,
        work_width: int,
        work_height: int,
        out_path: str,
        last_frame: Optional[Image.Image] = None,
        fit_mode: str = "cover",
    ) -> Tuple[str, List[str], float, Image.Image]:
        """Encode keyframe(s) + multimodal vision conditioning to `out_path` safetensors.

        Returns `(out_path, anchors, elapsed_s, prepared_first_frame)`.
        """
        t0 = time.perf_counter()
        images = [first_frame]
        anchors = ["first"]
        if last_frame is not None:
            images.append(last_frame)
            anchors.append("last")

        stretch_first = (fit_mode == "stretch")
        prepared_images = [
            prepare_keyframe_image(img, work_height, work_width, stretch=(stretch_first and idx == 0))
            for idx, img in enumerate(images)
        ]

        def _gpu_encode() -> None:
            cond_video_rows = self._encode_keyframes_vae(prepared_images, work_height, work_width)
            tensors = self._encode_vision_and_mrope(prompt, prepared_images)
            tensors["cond_video_rows"] = cond_video_rows
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            mx.save_safetensors(out_path, tensors)
            mx.clear_cache()

        self._run_on_worker(_gpu_encode)
        elapsed = time.perf_counter() - t0
        return out_path, anchors, elapsed, prepared_images[0]


if __name__ == "__main__":
    # Self-test: verify loading, M-RoPE rotate_half parity, and encoding latency
    enc = FL2VAKeyframeEncoder()
    test_img = Image.new("RGB", (1280, 720), (40, 90, 160))
    # Verify rotate_half parity against mlx_vlm apply_rotary
    from mlx_vlm.models.qwen3_vl.language import LanguageModel as LM
    ids_np = np.array([[enc.vision_start_token_id, enc.image_token_id, enc.image_token_id, enc.vision_end_token_id, 100, 200]], dtype=np.int32)
    grid = mx.array(np.array([[1, 2, 4]], dtype=np.int32))
    pos_ids, _ = LM.get_rope_index(enc._rope_helper, mx.array(ids_np), image_grid_thw=grid, video_grid_thw=None, attention_mask=None)
    mx.random.seed(0)
    q = mx.random.normal((1, 8, 6, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, 6, 128)).astype(mx.bfloat16)
    q_ref, k_ref = enc.rotary_emb.apply_rotary(q, k, pos_ids)
    cos_t, sin_t = enc.rotary_emb(mx.zeros((1, 6, 1), dtype=mx.float32), pos_ids)
    cos_t = cos_t.astype(mx.float32).reshape(1, 1, 6, 128)
    sin_t = sin_t.astype(mx.float32).reshape(1, 1, 6, 128)
    def rot_half(x):
        h = x.shape[-1] // 2
        return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)
    q_ours = (q.astype(mx.float32) * cos_t + rot_half(q.astype(mx.float32)) * sin_t).astype(mx.bfloat16)
    k_ours = (k.astype(mx.float32) * cos_t + rot_half(k.astype(mx.float32)) * sin_t).astype(mx.bfloat16)
    mx.eval(q_ref, k_ref, q_ours, k_ours)
    q_err = float(mx.max(mx.abs(q_ref.astype(mx.float32) - q_ours.astype(mx.float32))))
    k_err = float(mx.max(mx.abs(k_ref.astype(mx.float32) - k_ours.astype(mx.float32))))
    print(f"M-RoPE parity: q_max_abs={q_err:.6f} k_max_abs={k_err:.6f}")
    assert q_err < 1e-2 and k_err < 1e-2, f"M-RoPE mismatch: {q_err}, {k_err}"

    out_p, anchors, dt, _ = enc.encode_to_safetensors(
        "A fighter jet taking off with bright afterburner",
        test_img,
        896,
        512,
        "/tmp/test_fl2va_cond.safetensors",
    )
    loaded = mx.load(out_p)
    print(f"Encoded in {dt:.3f}s | anchors={anchors} | size={os.path.getsize(out_p)/1e6:.2f} MB")
    for k, v in sorted(loaded.items()):
        print(f"  {k:18s}: shape={tuple(v.shape)} dtype={v.dtype}")
    os.remove(out_p)
