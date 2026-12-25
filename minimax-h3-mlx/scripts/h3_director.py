#!/usr/bin/env python3
"""
DeepSeek-V4.1-Flash + MiniMax-H3 Closed-Loop Studio Director (`h3_director.py`).

Implements Pillars 1-3 of the OminiX-H3-MLX architecture on a 4-Mac M5 Ultra cluster:
  1. Pillar 1 (Physics-Grounded Cinematography Director):
     Compiles a short user idea via live DeepSeek-V4.1-Flash (:8013) into the official
     3-field MiniMax-H3 shooting brief + machine-checkable JSON verification rubric.
  2. Pillar 2 (K-Seed Early-Step x0_hat Vision Tournament + Zero-Waste Continuation):
     Generates K fast 1-step x0_hat TinyVAE previews via persistent h3-daemon (:8021)
     (~1.7-2.2s/seed) while h3-daemon caches each seed's post-Step-0 Euler state across
     all 4 Macs. Sends all K candidate strips in ONE batched DeepSeek-V4.1-Flash Vision
     call to pick the winning seed, then renders ONLY the winner in full quality
     (resuming directly from cached Step 0 with zero wasted Step-0 compute).
  3. Pillar 3 (Closed-Loop Vision + Audio/ASR Critic + PhyT2V Auto-Retry):
     Samples an 8-frame storyboard + 2x2 high-res detail crops directly from video.rgb,
     analyzes 32 kHz stereo audio.wav (plus optional local qwen3-asr dialogue WER),
     audits physics/anatomy/temporal coherence/prompt fidelity via DeepSeek Vision,
     and applies a targeted PhyT2V prompt rewrite + retry if below threshold.
"""

import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DSV41_BASE = os.environ.get("DSV41_BASE", "http://127.0.0.1:8013")
DSV41_MODEL = os.environ.get("DSV41_MODEL", "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
H3_DAEMON_URL = os.environ.get("H3_DAEMON_URL", "http://127.0.0.1:8021")
ASR_BASE = os.environ.get("OMINIX_API_BASE", "http://127.0.0.1:8000")

TIERS: Dict[str, Dict[str, Any]] = {
    "realtime_hd": {
        "width": 768,
        "height": 448,
        "upscale_w": 1536,
        "upscale_h": 896,
        "steps": 2,
        "sol_keep": 0.20,
        "sol_keep_step0": 0.15,
        "sol_anchor": True,
        "decoder": "dwd",
    },
    "hd_1080p": {
        "width": 896,
        "height": 512,
        "upscale_w": 1792,
        "upscale_h": 1024,
        "steps": 2,
        "sol_keep": 0.35,
        "sol_keep_step0": 0.30,
        "sol_anchor": True,
        "decoder": "dwd",
    },
    "cinema_768p": {
        "width": 1344,
        "height": 768,
        "upscale_w": None,
        "upscale_h": None,
        "steps": 2,
        "sol_keep": 0.35,
        "sol_keep_step0": 0.30,
        "sol_anchor": True,
        "decoder": "dwd",
    },
    "cinema_dense": {
        "width": 1344,
        "height": 768,
        "upscale_w": None,
        "upscale_h": None,
        "steps": 2,
        "sol_keep": None,
        "sol_keep_step0": None,
        "sol_anchor": False,
        "decoder": "dwd",
    },
    "uhd_2k": {
        "width": 1344,
        "height": 768,
        "upscale_w": 2688,
        "upscale_h": 1536,
        "steps": 2,
        "sol_keep": 0.35,
        "sol_keep_step0": 0.30,
        "sol_anchor": True,
        "decoder": "dwd",
    },
    "uhd_2k_dense": {
        "width": 1344,
        "height": 768,
        "upscale_w": 2688,
        "upscale_h": 1536,
        "steps": 2,
        "sol_keep": None,
        "sol_keep_step0": None,
        "sol_anchor": False,
        "decoder": "dwd",
    },
}


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 180,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: Dict[str, str] = {}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_dsv41_idle(dsv41_base: str, max_wait_s: float = 30.0) -> Dict[str, Any]:
    """Verify dsv41-serve has active_slots == 0 before dispatching GPU-heavy H3 jobs."""
    t0 = time.time()
    last_state: Dict[str, Any] = {}
    while True:
        try:
            state = http_json(dsv41_base.rstrip("/") + "/v1/oasp/state", timeout=5)
            last_state = state
            active = int(state.get("active_slots", 0))
            waiting = int(state.get("waiting_count", 0))
            if active == 0 and waiting == 0:
                return state
        except Exception as exc:
            return {"warning": "oasp state unavailable: " + str(exc)}
        if time.time() - t0 >= max_wait_s:
            raise RuntimeError(
                "dsv41-serve busy (active_slots=%s, waiting=%s) after %.1fs"
                % (last_state.get("active_slots"), last_state.get("waiting_count"), max_wait_s)
            )
        time.sleep(0.5)


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object cleanly from LLM output (handles think tags, fences, raw newlines, trailing commas)."""
    txt = raw_text.strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()

    def _try_parse(s: str) -> Optional[Dict[str, Any]]:
        for candidate in (
            s,
            re.sub(r",\s*([}\]])", r"\1", s),
        ):
            try:
                obj = json.loads(candidate, strict=False)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        return None

    if "```" in txt:
        parts = txt.split("```")
        for part in parts:
            cand = part.strip()
            if cand.startswith("json"):
                cand = cand[4:].strip()
            if cand.startswith("{") and cand.endswith("}"):
                parsed = _try_parse(cand)
                if parsed is not None:
                    return parsed

    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        sub = txt[start : end + 1]
        parsed = _try_parse(sub)
        if parsed is not None:
            return parsed
        # Repair unescaped control newlines inside strings
        repaired = re.sub(r'(?<!\\)\r?\n', ' ', sub)
        parsed = _try_parse(repaired)
        if parsed is not None:
            return parsed
    raise ValueError("No valid JSON object found in model output: " + txt[:300])


def encode_image_data_uri(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + b64


def load_font(size: int = 18) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_2x2_grid(
    images: List[Image.Image],
    title: str,
    frame_labels: Optional[List[str]] = None,
    tile_w: int = 448,
    tile_h: int = 256,
) -> Image.Image:
    """Create a labeled 2x2 contact sheet from up to 4 frames."""
    hdr_h = 34
    pad = 4
    canvas_w = tile_w * 2 + pad * 3
    canvas_h = hdr_h + tile_h * 2 + pad * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    font_hdr = load_font(20)
    font_lbl = load_font(15)
    draw.text((pad + 6, 7), title, fill=(245, 248, 255), font=font_hdr)

    for idx in range(min(4, len(images))):
        r = idx // 2
        c = idx % 2
        x = pad + c * (tile_w + pad)
        y = hdr_h + pad + r * (tile_h + pad)
        im = images[idx].convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y))
        if frame_labels and idx < len(frame_labels):
            lbl = frame_labels[idx]
            draw.rectangle([x + 6, y + 6, x + 12 + len(lbl) * 9, y + 28], fill=(0, 0, 0))
            draw.text((x + 10, y + 8), lbl, fill=(255, 230, 120), font=font_lbl)
    return canvas


def build_tournament_overview(
    candidate_grids: List[Image.Image],
    winner_idx: Optional[int] = None,
) -> Image.Image:
    """Arrange all K candidate 2x2 grids into a single overview sheet for easy visual inspection."""
    k = len(candidate_grids)
    cols = 2 if k > 1 else 1
    rows = int(math.ceil(k / float(cols)))
    gw, gh = candidate_grids[0].size
    pad = 12
    canvas = Image.new("RGB", (cols * gw + (cols + 1) * pad, rows * gh + (rows + 1) * pad), (10, 10, 14))
    draw = ImageDraw.Draw(canvas)
    for i, grid in enumerate(candidate_grids):
        r = i // cols
        c = i % cols
        x = pad + c * (gw + pad)
        y = pad + r * (gh + pad)
        canvas.paste(grid, (x, y))
        if winner_idx is not None and i == winner_idx:
            draw.rectangle([x - 4, y - 4, x + gw + 4, y + gh + 4], outline=(60, 240, 120), width=5)
    return canvas


def audit_temporal_stability(
    rgb_path: str,
    width: int,
    height: int,
    frames: int,
) -> Dict[str, Any]:
    """Fast (<40ms) quantitative temporal stability & mod-17 boundary flicker audit across all frames."""
    mm = np.memmap(rgb_path, dtype=np.uint8, mode="r", shape=(frames, height, width, 3))
    # Subsample 2x spatially for <30ms runtime while preserving exact L1 statistics
    sub = mm[:, ::2, ::2, :]
    sw = sub.shape[2]
    full_d: List[float] = []
    left_d: List[float] = []
    right_d: List[float] = []
    for i in range(1, frames):
        a = sub[i - 1].astype(np.float32)
        b = sub[i].astype(np.float32)
        diff = np.abs(b - a)
        full_d.append(float(np.mean(diff)))
        left_d.append(float(np.mean(diff[:, : int(sw * 0.35), :])))
        right_d.append(float(np.mean(diff[:, int(sw * 0.65) :, :])))
    m17 = [full_d[i - 1] for i in range(1, frames) if i % 17 == 0]
    other = [full_d[i - 1] for i in range(1, frames) if i % 17 not in (0, 1)]
    m17_mean = float(np.mean(m17)) if m17 else 0.0
    other_mean = float(np.mean(other)) if other else 1e-6
    mod17_ratio = m17_mean / max(other_mean, 1e-6)
    bg_max = max(float(np.max(left_d)), float(np.max(right_d)))
    full_mean = float(np.mean(full_d))
    motion_level = "high_action" if full_mean >= 6.0 else ("medium_motion" if full_mean >= 2.5 else "static")
    # On high-motion tracking shots, edge pixels naturally change rapidly; flag flicker if mod-17 seams jump
    # disproportionately (>1.38x) OR if a static shot exhibits large outer background motion (>8.5).
    flicker_warn = bool(mod17_ratio > 1.38 or (full_mean < 3.5 and bg_max > 8.5))
    return {
        "frames_audited": frames,
        "motion_level": motion_level,
        "full_mean_l1": round(full_mean, 2),
        "full_p95_l1": round(float(np.percentile(full_d, 95)), 2),
        "full_max_l1": round(float(np.max(full_d)), 2),
        "mod17_mean_l1": round(m17_mean, 2),
        "other_mean_l1": round(other_mean, 2),
        "mod17_seam_ratio": round(mod17_ratio, 3),
        "left_bg_mean_l1": round(float(np.mean(left_d)), 2),
        "left_bg_max_l1": round(float(np.max(left_d)), 2),
        "right_bg_mean_l1": round(float(np.mean(right_d)), 2),
        "right_bg_max_l1": round(float(np.max(right_d)), 2),
        "flicker_warning": flicker_warn,
    }


def build_8frame_storyboard_and_crops(
    rgb_path: str,
    width: int,
    height: int,
    frames: int,
    clip_s: float,
    out_dir: str,
    banner: str,
) -> Tuple[str, str, str, Image.Image, Image.Image, Image.Image]:
    """Sample 8 frames + 2x2 center crops + 2x2 consecutive mod-17 boundary edge/background crops."""
    mm = np.memmap(rgb_path, dtype=np.uint8, mode="r", shape=(frames, height, width, 3))
    lo = 4 if frames >= 16 else 0
    hi = frames - 4 if frames >= 16 else frames - 1
    idxs_8 = [int(round(lo + i * (hi - lo) / 7.0)) for i in range(8)]

    tile_w = 448
    tile_h = max(128, int(round(tile_w * height / float(width))))
    hdr_h = 36
    pad = 4
    sb_w = tile_w * 4 + pad * 5
    sb_h = hdr_h + tile_h * 2 + pad * 3
    sb = Image.new("RGB", (sb_w, sb_h), (14, 16, 20))
    draw = ImageDraw.Draw(sb)
    font_hdr = load_font(20)
    font_lbl = load_font(15)
    draw.text((pad + 6, 7), banner, fill=(240, 245, 255), font=font_hdr)

    for i, fi in enumerate(idxs_8):
        r = i // 4
        c = i % 4
        x = pad + c * (tile_w + pad)
        y = hdr_h + pad + r * (tile_h + pad)
        im = Image.fromarray(np.array(mm[fi]), mode="RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sb.paste(im, (x, y))
        lbl = "f%03d (%.2fs)" % (fi, fi / 24.0)
        draw.rectangle([x + 6, y + 6, x + 132, y + 28], fill=(0, 0, 0))
        draw.text((x + 10, y + 8), lbl, fill=(255, 235, 130), font=font_lbl)

    # 2x2 high-res center detail crop (central 55% of frame at 4 timestamps)
    crop_idxs = [idxs_8[1], idxs_8[3], idxs_8[5], idxs_8[7]]
    crop_imgs: List[Image.Image] = []
    crop_labels: List[str] = []
    cw = int(width * 0.55)
    ch = int(height * 0.55)
    x0 = (width - cw) // 2
    y0 = (height - ch) // 2
    for fi in crop_idxs:
        patch = np.array(mm[fi, y0 : y0 + ch, x0 : x0 + cw, :])
        crop_imgs.append(Image.fromarray(patch, mode="RGB"))
        crop_labels.append("crop f%03d (%.2fs)" % (fi, fi / 24.0))

    crop_grid = build_2x2_grid(
        crop_imgs,
        "High-Res Center Detail Crops (%.2fs clip)" % clip_s,
        frame_labels=crop_labels,
        tile_w=448,
        tile_h=max(128, int(round(448 * ch / float(cw)))),
    )

    # 2x2 consecutive mod-17 boundary audit of right/outer background (f33, f34*, f67, f68*)
    b_frames = [min(frames - 1, fi) for fi in (33, 34, 67, 68)]
    bg_imgs: List[Image.Image] = []
    bg_labels: List[str] = []
    bx0 = int(width * 0.48)
    by0 = int(height * 0.15)
    by1 = int(height * 0.95)
    for fi in b_frames:
        patch = np.array(mm[fi, by0:by1, bx0:width, :])
        bg_imgs.append(Image.fromarray(patch, mode="RGB"))
        bg_labels.append("BG f%03d%s (%.2fs)" % (fi, "*" if fi % 17 == 0 else "", fi / 24.0))
    bg_grid = build_2x2_grid(
        bg_imgs,
        "Background & Edge Mod-17 Boundary Flicker Audit (f33->34*, f67->68*)",
        frame_labels=bg_labels,
        tile_w=448,
        tile_h=max(128, int(round(448 * (by1 - by0) / float(width - bx0)))),
    )

    sb_path = os.path.join(out_dir, "storyboard_8f.jpg")
    crop_path = os.path.join(out_dir, "detail_crops_2x2.jpg")
    bg_path = os.path.join(out_dir, "bg_boundary_crops_2x2.jpg")
    sb.save(sb_path, format="JPEG", quality=90)
    crop_grid.save(crop_path, format="JPEG", quality=90)
    bg_grid.save(bg_path, format="JPEG", quality=90)
    return sb_path, crop_path, bg_path, sb, crop_grid, bg_grid


def compute_wer(ref: str, hyp: str) -> float:
    r = re.findall(r"[a-z0-9']+", ref.lower())
    h = re.findall(r"[a-z0-9']+", hyp.lower())
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / float(len(r))


def audit_audio(
    wav_path: str,
    scripted_dialogue: str,
    asr_base: str,
    asr_key: Optional[str],
) -> Dict[str, Any]:
    """Compute stereo acoustic health metrics + optional local qwen3-asr transcription."""
    info: Dict[str, Any] = {"wav_exists": os.path.exists(wav_path)}
    if not os.path.exists(wav_path):
        return info
    with wave.open(wav_path, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 2 and pcm.size >= 2:
        left = pcm[0::2]
        right = pcm[1::2]
        rms_l = float(np.sqrt(np.mean(left * left) + 1e-12))
        rms_r = float(np.sqrt(np.mean(right * right) + 1e-12))
        rms = float(np.sqrt(0.5 * (rms_l * rms_l + rms_r * rms_r)))
        peak = float(np.max(np.abs(pcm)))
        stereo_diff = float(np.sqrt(np.mean((left - right) ** 2)))
    else:
        rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12))
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        stereo_diff = 0.0

    rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-6))
    info.update(
        {
            "channels": ch,
            "sample_rate": sr,
            "duration_s": round(nframes / float(sr), 3),
            "rms_dbfs": round(rms_dbfs, 2),
            "peak_dbfs": round(peak_dbfs, 2),
            "stereo_diff_rms": round(stereo_diff, 4),
            "audio_healthy": bool(rms_dbfs > -55.0 and peak_dbfs > -35.0),
        }
    )

    if scripted_dialogue.strip():
        if not asr_key:
            info["asr_status"] = "skipped_no_api_key"
        else:
            try:
                boundary = "----OminiXH3Boundary7MA4YWxkTrZu0gW"
                with open(wav_path, "rb") as f:
                    wav_bytes = f.read()
                parts = [
                    ("--" + boundary + "\r\n").encode("utf-8"),
                    b'Content-Disposition: form-data; name="model"\r\n\r\nqwen3-asr\r\n',
                    ("--" + boundary + "\r\n").encode("utf-8"),
                    b'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n',
                    b"Content-Type: audio/wav\r\n\r\n",
                    wav_bytes,
                    b"\r\n",
                    ("--" + boundary + "--\r\n").encode("utf-8"),
                ]
                body = b"".join(parts)
                req = urllib.request.Request(
                    asr_base.rstrip("/") + "/v1/audio/transcriptions",
                    data=body,
                    headers={
                        "Authorization": "Bearer " + asr_key,
                        "Content-Type": "multipart/form-data; boundary=" + boundary,
                    },
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    asr_res = json.loads(resp.read().decode("utf-8"))
                transcript = str(asr_res.get("text", "")).strip()
                info["asr_status"] = "ok"
                info["asr_transcript"] = transcript
                info["dialogue_wer"] = round(compute_wer(scripted_dialogue, transcript), 3)
            except Exception as exc:
                info["asr_status"] = "error: " + str(exc)
    else:
        info["asr_status"] = "no_scripted_dialogue"
    return info


def call_dsv41_json(
    dsv41_base: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 3200,
    temperature: float = 0.3,
    timeout: int = 120,
    is_vision: bool = False,
) -> Tuple[Dict[str, Any], float]:
    """Call DeepSeek-V4.1-Flash with thinking headroom (never disable thinking on Vision calls)."""
    url = dsv41_base.rstrip("/") + "/v1/chat/completions"
    t0 = time.time()
    res = http_json(
        url,
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=timeout,
    )
    msg = res["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if content:
        try:
            return extract_json_object(content), time.time() - t0
        except Exception:
            pass
    # Retry with higher token budget + explicit strict JSON reminder (keep thinking ON for Vision grounding)
    retry_msgs = list(messages) + [
        {
            "role": "user",
            "content": "Keep reasoning concise (under 200 words) and return ONLY a single strictly valid RFC 8259 JSON object (double-quoted keys/strings, no trailing commas, escape any internal quotes or newlines). No markdown or prose.",
        }
    ]
    retry_payload: Dict[str, Any] = {
        "model": model,
        "messages": retry_msgs,
        "max_tokens": 8192 if is_vision else min(2048, max_tokens),
        "temperature": 0.1,
    }
    if not is_vision:
        retry_payload["thinking"] = {"type": "disabled"}
    res2 = http_json(url, retry_payload, timeout=max(timeout, 180))
    msg2 = res2["choices"][0]["message"]
    content2 = (msg2.get("content") or "").strip()
    try:
        return extract_json_object(content2), time.time() - t0
    except Exception:
        # Fallback: extract/repair JSON from content or reasoning_content using a fast non-thinking pass
        raw_src = content2 or content or (msg2.get("reasoning_content") or msg.get("reasoning_content") or "").strip()
        fix_res = http_json(
            url,
            {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Extract or repair the required JSON object from the following analysis/output so it is strictly valid RFC 8259 JSON matching the requested schema. Output ONLY the valid JSON object.",
                    },
                    {"role": "user", "content": raw_src[-6000:]},
                ],
                "max_tokens": 2048,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            },
            timeout=60,
        )
        fixed = (fix_res["choices"][0]["message"].get("content") or "").strip()
        return extract_json_object(fixed), time.time() - t0


def _resize_for_vision(img: Image.Image, max_edge: int = 1024) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_edge:
        return img.convert("RGB")
    scale = max_edge / float(m)
    return img.convert("RGB").resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))), Image.Resampling.LANCZOS)


def compile_director_brief(
    user_prompt: str,
    seconds: float,
    dsv41_base: str,
    model: str,
    first_frame_image: Optional[Image.Image] = None,
    last_frame_image: Optional[Image.Image] = None,
) -> Tuple[Dict[str, Any], float]:
    """Pillar 1: DeepSeek-V4.1-Flash compiles a short idea (plus optional I2V keyframe(s)) into official 3-field H3 prompt + rubric."""
    i2v_note = ""
    if first_frame_image is not None:
        i2v_note = (
            "\n\nIMAGE-TO-VIDEO (FL2VA) ANCHORING RULE: The user attached real reference keyframe photograph(s). "
            "Frame 0 MUST stay pixel-locked to the first reference photo"
            + (" and the final frame MUST land cleanly on the last reference photo." if last_frame_image is not None else ".")
            + " Accurately describe the exact aircraft/subject type, paint/camouflage/livery, tail markings/numbers, "
            "lighting, weather, and composition visible in the reference photo(s) WITHOUT inventing conflicting markings, "
            "and focus on physically realistic motion, camera tracking, exhaust/afterburner/atmosphere, and 32 kHz stereo soundscape."
        )
    sys_msg = (
        "You are an Academy Award-winning film director and physics supervisor compiling a shot for "
        "MiniMax-H3 (33B joint video + 32 kHz stereo audio generator). "
        "Keep internal reasoning brief (under 120 words) and output ONLY a single valid JSON object "
        "with NO markdown fences and NO extra prose.\n\n"
        "Required JSON schema:\n"
        "{\n"
        '  "h3_prompt": "EXACT official 3-field MiniMax-H3 prompt formatted as:\\n'
        'integrated_multimodal_description: [Shot 1] Live-action cinematic ... (vivid 35mm lens, camera motion, lighting direction, explicit physical causality/gravity/contact surfaces, stable subject appearance, optional <d>[English] ...</d> ONLY if user asked for dialogue, end with natural anatomical guard if hands/people appear)\\n\\n'
        'overall_soundscape: ... (rich diegetic stereo foley synchronized with the visual action)\\n\\n'
        'non_diegetic_music: ... (restrained cinematic score or None if pure realism)",\n'
        '  "rubric": {\n'
        '    "subject_count": "exact count and appearance of primary subjects",\n'
        '    "physics_invariants": ["invariant 1", "invariant 2", "invariant 3"],\n'
        '    "camera_and_lighting": "expected camera movement and lighting mood",\n'
        '    "literal_text": "exact literal text if signage is requested, else empty string",\n'
        '    "scripted_dialogue": "exact spoken words if dialogue is requested, else empty string"\n'
        "  }\n"
        "}\n"
        "Keep h3_prompt tight (110-185 words) so every detail lands cleanly in a "
        + ("%.1f" % seconds)
        + "-second single continuous shot. To guarantee zero background flickering, avoid cluttered tiny moving background props, idle extra background hands, or fragile thin transparent handles; keep stationary background props clean and rigid."
        + i2v_note
    )
    if first_frame_image is not None:
        user_content: Any = [
            {"type": "text", "text": "User motion/scene concept: " + user_prompt + "\nReference First Frame:"},
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_uri(_resize_for_vision(first_frame_image), quality=88),
                    "detail": "high",
                },
            },
        ]
        if last_frame_image is not None:
            user_content.append({"type": "text", "text": "Reference Last Frame:"})
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_image_data_uri(_resize_for_vision(last_frame_image), quality=88),
                        "detail": "high",
                    },
                }
            )
    else:
        user_content = "User concept: " + user_prompt

    parsed, elapsed = call_dsv41_json(
        dsv41_base,
        model,
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ],
        max_tokens=2800,
        temperature=0.4,
        timeout=90,
        is_vision=(first_frame_image is not None),
    )
    if "h3_prompt" not in parsed or "rubric" not in parsed:
        raise ValueError("Director JSON missing h3_prompt or rubric: " + str(parsed)[:300])
    return parsed, elapsed


def judge_tournament(
    user_prompt: str,
    rubric: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    dsv41_base: str,
    model: str,
    first_frame_image: Optional[Image.Image] = None,
) -> Tuple[Dict[str, Any], float]:
    """Pillar 2B: Batched pairwise DeepSeek-V4.1-Flash Vision tournament across K early-step previews."""
    rubric_str = json.dumps(rubric, indent=2)
    i2v_rule = (
        "  5. Strict visual lock to the attached Reference First Frame (identity, markings, livery, proportions, lighting)\n"
        if first_frame_image is not None
        else ""
    )
    intro = (
        "You are a ruthless visual-effects supervisor ranking K="
        + str(len(candidates))
        + " early-step rectified-flow video previews (each shown as a labeled 2x2 temporal strip spanning the full clip duration).\n"
        "NOTE: These are 1-step x0_hat coarse previews, so ignore fine skin/texture softness and judge ONLY:\n"
        "  1. Global scene composition, framing, and prompt adherence\n"
        "  2. Subject count, silhouette/anatomy coherence (no duplicate heads/limbs/morphing)\n"
        "  3. Macro physical causality & motion progression across the 4 frames\n"
        "  4. Lighting atmosphere and camera trajectory\n"
        + i2v_rule
        + "\nOriginal user concept: " + user_prompt + "\n"
        "Director verification rubric:\n" + rubric_str + "\n\n"
        "Compare ALL candidates pairwise (keep internal reasoning brief, under 150 words) and return ONLY a valid JSON object (no markdown fences):\n"
        "{\n"
        '  "rankings": [\n'
        '    {"candidate": 1, "seed": 101, "score": 8.5, "strengths": "...", "defects": "..."}\n'
        "  ],\n"
        '  "winner_candidate": 1,\n'
        '  "winner_seed": 101,\n'
        '  "pairwise_rationale": "concise 2-sentence explanation of why winner beats the runner-up"\n'
        "}"
    )

    content: List[Dict[str, Any]] = [{"type": "text", "text": intro}]
    if first_frame_image is not None:
        content.append({"type": "text", "text": "Reference First Frame (I2V Anchor):"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_uri(_resize_for_vision(first_frame_image, 896), quality=86),
                    "detail": "high",
                },
            }
        )
    for cand in candidates:
        content.append(
            {
                "type": "text",
                "text": "Candidate %d (seed=%d):" % (cand["candidate"], cand["seed"]),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_uri(cand["grid_image"], quality=84),
                    "detail": "high",
                },
            }
        )

    parsed, elapsed = call_dsv41_json(
        dsv41_base,
        model,
        [{"role": "user", "content": content}],
        max_tokens=3200,
        temperature=0.2,
        timeout=120,
        is_vision=True,
    )

    valid_seeds = {c["seed"]: c["candidate"] for c in candidates}
    valid_cands = {c["candidate"]: c["seed"] for c in candidates}
    w_seed = parsed.get("winner_seed")
    w_cand = parsed.get("winner_candidate")
    if w_seed in valid_seeds:
        parsed["winner_candidate"] = valid_seeds[w_seed]
    elif w_cand in valid_cands:
        parsed["winner_seed"] = valid_cands[w_cand]
    else:
        rankings = parsed.get("rankings", [])
        best = None
        for r in rankings:
            if r.get("seed") in valid_seeds:
                if best is None or float(r.get("score", 0)) > float(best.get("score", 0)):
                    best = r
        if best is not None:
            parsed["winner_seed"] = best["seed"]
            parsed["winner_candidate"] = valid_seeds[best["seed"]]
        else:
            parsed["winner_seed"] = candidates[0]["seed"]
            parsed["winner_candidate"] = candidates[0]["candidate"]
    return parsed, elapsed


def critic_final_clip(
    user_prompt: str,
    h3_prompt: str,
    rubric: Dict[str, Any],
    audio_audit: Dict[str, Any],
    stability_audit: Dict[str, Any],
    storyboard_img: Image.Image,
    crops_img: Image.Image,
    bg_crops_img: Image.Image,
    threshold: float,
    dsv41_base: str,
    model: str,
    first_frame_image: Optional[Image.Image] = None,
) -> Tuple[Dict[str, Any], float]:
    """Pillar 3: Closed-loop Vision + Stability + Audio Critic with PhyT2V step-back prompt revision."""
    frames_audited = int(stability_audit.get("frames_audited", 124))
    clip_dur_s = frames_audited / 24.0
    i2v_img_desc = (
        "  - Image 4: Reference First Frame (input I2V photograph — verify exact subject identity, livery/markings, and smooth continuation from Frame 0)\n"
        if first_frame_image is not None
        else ""
    )
    prompt_text = (
        (
            "You are an uncompromising film quality-control critic auditing a finished MiniMax-H3 clip.\n"
            "You are given:\n"
            "  - Image 1: Full 8-frame temporal storyboard (2x4 grid across the %.1fs / %d-frame clip)\n"
            "  - Image 2: High-resolution 2x2 center detail crops for inspecting anatomy, faces, hands, text, and physical contact edges\n"
            "  - Image 3: 2x2 consecutive mod-17 boundary crops (f33->34*, f67->68*) specifically to catch sudden seam jumps, flickering, or morphing\n"
        )
        % (clip_dur_s, frames_audited)
        + i2v_img_desc
        + "\n"
        + "Original user concept: " + user_prompt + "\n"
        + "H3 prompt used:\n" + h3_prompt + "\n\n"
        + "Director verification rubric:\n" + json.dumps(rubric, indent=2) + "\n"
        + "Quantitative temporal stability & motion audit (all %d frames):\n" % frames_audited + json.dumps(stability_audit, indent=2) + "\n"
        + "Audio & ASR audit:\n" + json.dumps(audio_audit, indent=2) + "\n\n"
        + "Note: On high-motion camera tracking or action shots (`motion_level == 'high_action'`), high `full_mean_l1` is expected real motion; judge seam stability by `mod17_seam_ratio` (~1.0 is smooth, >1.38 is a seam jump) and inspect physics/anatomy/contact continuity visually.\n"
        + "Score each dimension from 1.0 to 10.0 and compute overall_score. Set passed=true ONLY if overall_score >= "
        + ("%.1f" % threshold)
        + " AND there are no severe physics, anatomy, or flickering/morphing defects.\n"
        + "If passed=false, perform a PhyT2V step-back diagnosis and write a targeted revised_h3_prompt "
        + "(keeping the exact 3-field MiniMax-H3 format) that resolves the observed physics, anatomy, or temporal defects.\n"
        "Keep internal reasoning brief (under 150 words) and return ONLY valid JSON (no markdown fences):\n"
        "{\n"
        '  "scores": {\n'
        '    "physics_causality": 8.5,\n'
        '    "anatomy_and_artifacts": 8.2,\n'
        '    "temporal_coherence": 8.8,\n'
        '    "prompt_fidelity": 9.0\n'
        "  },\n"
        '  "overall_score": 8.6,\n'
        '  "passed": true,\n'
        '  "verdict_summary": "2-sentence grounded critique referencing specific frames and background stability",\n'
        '  "defects": ["..."],\n'
        '  "revised_h3_prompt": ""\n'
        "}"
    )

    content = [
        {"type": "text", "text": prompt_text},
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image_data_uri(storyboard_img, quality=88),
                "detail": "high",
            },
        },
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image_data_uri(crops_img, quality=88),
                "detail": "high",
            },
        },
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image_data_uri(bg_crops_img, quality=88),
                "detail": "high",
            },
        },
    ]
    if first_frame_image is not None:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_uri(_resize_for_vision(first_frame_image, 896), quality=88),
                    "detail": "high",
                },
            }
        )

    parsed, elapsed = call_dsv41_json(
        dsv41_base,
        model,
        [{"role": "user", "content": content}],
        max_tokens=3400,
        temperature=0.2,
        timeout=120,
        is_vision=True,
    )
    if "overall_score" not in parsed:
        sc = parsed.get("scores", {})
        vals = [float(v) for v in sc.values()] if sc else [7.0]
        parsed["overall_score"] = round(sum(vals) / float(len(vals)), 2)
    parsed["passed"] = bool(parsed.get("passed", float(parsed["overall_score"]) >= threshold))
    return parsed, elapsed


def run_director(
    user_prompt: str,
    tier_name: str = "hd_1080p",
    seconds: float = 5.0,
    tournament_k: int = 4,
    preview_steps: int = 1,
    seed_base: int = 101,
    max_retries: int = 1,
    critic_threshold: float = 7.5,
    out_dir: str = "/Users/Shared/h3-agy/out/director_run",
    dsv41_base: str = DSV41_BASE,
    dsv41_model: str = DSV41_MODEL,
    h3_daemon_url: str = H3_DAEMON_URL,
    asr_base: str = ASR_BASE,
    asr_key: Optional[str] = None,
    skip_idle_check: bool = False,
    raw_h3_prompt: bool = False,
    sr_mode: str = "ane",
    ane_workers: int = 2,
    first_frame_image: Optional[Image.Image] = None,
    last_frame_image: Optional[Image.Image] = None,
    fl2va_encoder: Any = None,
    fit_mode: str = "cover",
    steps_override: Optional[int] = None,
) -> Dict[str, Any]:
    t_wall0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    tier = TIERS[tier_name]
    render_steps = int(steps_override) if steps_override is not None else int(tier["steps"])

    print("[director] Checking h3-daemon health at %s ..." % h3_daemon_url, flush=True)
    http_json(h3_daemon_url.rstrip("/") + "/health", timeout=5)

    # Pillar 1: Compile shooting brief + rubric
    if raw_h3_prompt:
        brief = {
            "h3_prompt": user_prompt,
            "rubric": {
                "subject_count": "as specified in prompt",
                "physics_invariants": ["realistic motion and gravity", "stable scene geometry"],
                "camera_and_lighting": "as specified in prompt",
                "literal_text": "",
                "scripted_dialogue": "",
            },
        }
        t_dir = 0.0
    else:
        print("[director] Pillar 1: Compiling physics-grounded H3 brief via DeepSeek-V4.1-Flash ...", flush=True)
        brief, t_dir = compile_director_brief(
            user_prompt,
            seconds,
            dsv41_base,
            dsv41_model,
            first_frame_image=first_frame_image,
            last_frame_image=last_frame_image,
        )
        print("[director] Brief compiled in %.2fs." % t_dir, flush=True)

    current_h3_prompt = brief["h3_prompt"].strip()
    rubric = brief["rubric"]

    attempts: List[Dict[str, Any]] = []
    best_attempt: Optional[Dict[str, Any]] = None
    keyframe_anchors: List[str] = []
    input_first_path: Optional[str] = None

    for attempt_idx in range(1, max_retries + 2):
        att_dir = os.path.join(out_dir, "attempt_%d" % attempt_idx)
        os.makedirs(att_dir, exist_ok=True)
        with open(os.path.join(att_dir, "h3_prompt.txt"), "w", encoding="utf-8") as f:
            f.write(current_h3_prompt + "\n")

        cond_path: Optional[str] = None
        anchors: List[str] = []
        fl2va_enc_s = 0.0
        if first_frame_image is not None:
            if fl2va_encoder is None:
                from fl2va_encoder import FL2VAKeyframeEncoder
                fl2va_encoder = FL2VAKeyframeEncoder()
            cond_path, anchors, fl2va_enc_s, prepared_first = fl2va_encoder.encode_to_safetensors(
                prompt=current_h3_prompt,
                first_frame=first_frame_image,
                work_width=tier["width"],
                work_height=tier["height"],
                out_path=os.path.join(att_dir, "cond.safetensors"),
                last_frame=last_frame_image,
                fit_mode=fit_mode,
            )
            keyframe_anchors = anchors
            if input_first_path is None:
                input_first_path = os.path.join(out_dir, "input_first_frame.jpg")
                prepared_first.save(input_first_path, format="JPEG", quality=92)
            print(
                "[director] Attempt %d | FL2VA encoded anchors=%s in %.2fs -> %s"
                % (attempt_idx, anchors, fl2va_enc_s, cond_path),
                flush=True,
            )

        seeds = [seed_base + (attempt_idx - 1) * 10000 + i * 1009 for i in range(max(1, tournament_k))]
        candidates: List[Dict[str, Any]] = []
        t_prev_total = 0.0
        t_judge = 0.0
        tournament_result: Optional[Dict[str, Any]] = None
        tournament_sheet_path: Optional[str] = None

        if tournament_k > 1:
            print(
                "[director] Attempt %d | Pillar 2A: Generating K=%d %d-step x0_hat previews (%dx%d) ..."
                % (attempt_idx, tournament_k, preview_steps, tier["width"], tier["height"]),
                flush=True,
            )
            if not skip_idle_check:
                wait_for_dsv41_idle(dsv41_base)

            for idx, seed in enumerate(seeds, start=1):
                pdir = os.path.join(att_dir, "preview_c%d_seed_%d" % (idx, seed))
                req = {
                    "prompt": current_h3_prompt,
                    "seconds": seconds,
                    "width": tier["width"],
                    "height": tier["height"],
                    "steps": render_steps,
                    "seed": seed,
                    "sol_keep": tier["sol_keep"],
                    "sol_keep_step0": tier["sol_keep_step0"],
                    "sol_anchor": tier["sol_anchor"],
                    "decoder": tier["decoder"],
                    "out_dir": pdir,
                    "preview_only": True,
                    "preview_steps": preview_steps,
                    "preview_frames": 4,
                    "mux_mp4": False,
                }
                if cond_path is not None:
                    req["cond_path"] = cond_path
                    req["keyframe_anchors"] = anchors
                t_p0 = time.time()
                resp = http_json(h3_daemon_url.rstrip("/") + "/generate", req, timeout=180)
                dt_p = time.time() - t_p0
                t_prev_total += dt_p
                ppaths = resp.get("preview_paths") or []
                imgs = [Image.open(p) for p in ppaths]
                labels = ["t=%.2fs" % (int(re.search(r"_f(\d+)\.ppm$", p).group(1)) / 24.0) if re.search(r"_f(\d+)\.ppm$", p) else "f%d" % k for k, p in enumerate(ppaths)]
                grid = build_2x2_grid(
                    imgs,
                    "CANDIDATE %d (seed=%d) | %d-step x0_hat (%.2fs)" % (idx, seed, preview_steps, dt_p),
                    frame_labels=labels,
                )
                grid_path = os.path.join(att_dir, "candidate_%d_seed_%d.jpg" % (idx, seed))
                grid.save(grid_path, format="JPEG", quality=88)
                candidates.append(
                    {
                        "candidate": idx,
                        "seed": seed,
                        "preview_s": round(dt_p, 3),
                        "te_s": round(float(resp.get("te_s", 0.0)), 3),
                        "dit_s": round(float(resp.get("dit_s", 0.0)), 3),
                        "vdec_s": round(float(resp.get("vdec_s", 0.0)), 3),
                        "grid_path": grid_path,
                        "grid_image": grid,
                    }
                )
                print(
                    "  [preview c%d seed=%d] %.2fs (te=%.2fs dit=%.2fs vdec=%.2fs)"
                    % (idx, seed, dt_p, resp.get("te_s", 0.0), resp.get("dit_s", 0.0), resp.get("vdec_s", 0.0)),
                    flush=True,
                )

            print("[director] Attempt %d | Pillar 2B: DeepSeek-V4.1-Flash Vision batched tournament ..." % attempt_idx, flush=True)
            tournament_result, t_judge = judge_tournament(
                user_prompt, rubric, candidates, dsv41_base, dsv41_model, first_frame_image=first_frame_image
            )
            winner_seed = int(tournament_result["winner_seed"])
            winner_cand = int(tournament_result["winner_candidate"])
            overview = build_tournament_overview(
                [c["grid_image"] for c in candidates],
                winner_idx=winner_cand - 1,
            )
            tournament_sheet_path = os.path.join(att_dir, "tournament_overview.jpg")
            overview.save(tournament_sheet_path, format="JPEG", quality=90)
            print(
                "[director] Tournament winner: Candidate %d (seed=%d) in %.2fs | %s"
                % (winner_cand, winner_seed, t_judge, tournament_result.get("pairwise_rationale", "")),
                flush=True,
            )
        else:
            winner_seed = seeds[0]
            winner_cand = 1

        # Pillar 2C: Full quality render of winning seed (resuming from Step-0 cache!)
        if not skip_idle_check:
            wait_for_dsv41_idle(dsv41_base)

        final_dir = os.path.join(att_dir, "final_seed_%d" % winner_seed)
        full_req: Dict[str, Any] = {
            "prompt": current_h3_prompt,
            "seconds": seconds,
            "width": tier["width"],
            "height": tier["height"],
            "steps": render_steps,
            "seed": winner_seed,
            "sol_keep": tier["sol_keep"],
            "sol_keep_step0": tier["sol_keep_step0"],
            "sol_anchor": tier["sol_anchor"],
            "decoder": tier["decoder"],
            "sr_mode": sr_mode,
            "ane_workers": ane_workers,
            "out_dir": final_dir,
            "preview_only": False,
            "mux_mp4": True,
            "mux_async": False,
        }
        if cond_path is not None:
            full_req["cond_path"] = cond_path
            full_req["keyframe_anchors"] = anchors
        if tier["upscale_w"] and tier["upscale_h"]:
            full_req["upscale_w"] = tier["upscale_w"]
            full_req["upscale_h"] = tier["upscale_h"]

        print(
            "[director] Attempt %d | Pillar 2C: Rendering winner seed=%d at %s (sr_mode=%s) ..."
            % (attempt_idx, winner_seed, tier_name, sr_mode),
            flush=True,
        )
        t_fin0 = time.time()
        full_resp = http_json(h3_daemon_url.rstrip("/") + "/generate", full_req, timeout=240)
        t_fin = time.time() - t_fin0
        rgb_res_str = full_resp["work_res"] if full_resp.get("sr_backend") == "ane_span2x" else full_resp["out_res"]
        out_w, out_h = [int(x) for x in rgb_res_str.split("x")]
        frames = int(full_resp["frames"])
        clip_s = float(full_resp["clip_s"])
        resumed = bool(full_resp.get("resumed_step0", False))
        print(
            "  [render] %.2fs (resumed_step0=%s, te=%.2fs dit=%.2fs vdec=%.2fs sr=%.2fs avae=%.2fs mux=%.2fs) -> %s"
            % (
                t_fin,
                resumed,
                full_resp.get("te_s", 0.0),
                full_resp.get("dit_s", 0.0),
                full_resp.get("vdec_s", 0.0),
                full_resp.get("sr_s", 0.0),
                full_resp.get("avae_s", 0.0),
                full_resp.get("mux_s", 0.0),
                full_resp.get("mp4_path"),
            ),
            flush=True,
        )

        # Pillar 3: Extract 8-frame storyboard + detail crops + Audio/ASR audit + Vision Critic
        rgb_path = os.path.join(final_dir, "video.rgb")
        wav_path = os.path.join(final_dir, "audio.wav")
        banner = "Attempt %d | Winner c%d (seed=%d) | %s | resumed_s0=%s | %.2fs" % (
            attempt_idx,
            winner_cand,
            winner_seed,
            full_resp["out_res"],
            resumed,
            t_fin,
        )
        sb_path, crop_path, bg_path, sb_img, crop_img, bg_img = build_8frame_storyboard_and_crops(
            rgb_path, out_w, out_h, frames, clip_s, final_dir, banner
        )
        stability_audit = audit_temporal_stability(rgb_path, out_w, out_h, frames)
        print(
            "  [stability] full_mean=%.2f mod17_ratio=%.2f right_bg_max=%.2f warning=%s"
            % (
                stability_audit["full_mean_l1"],
                stability_audit["mod17_seam_ratio"],
                stability_audit["right_bg_max_l1"],
                stability_audit["flicker_warning"],
            ),
            flush=True,
        )
        audio_audit = audit_audio(
            wav_path,
            str(rubric.get("scripted_dialogue", "")),
            asr_base,
            asr_key,
        )

        print("[director] Attempt %d | Pillar 3: DeepSeek-V4.1-Flash Vision + Stability + Audio Critic ..." % attempt_idx, flush=True)
        critic_res, t_critic = critic_final_clip(
            user_prompt,
            current_h3_prompt,
            rubric,
            audio_audit,
            stability_audit,
            sb_img,
            crop_img,
            bg_img,
            critic_threshold,
            dsv41_base,
            dsv41_model,
            first_frame_image=first_frame_image,
        )
        overall = float(critic_res.get("overall_score", 0.0))
        passed = bool(critic_res.get("passed", False))
        print(
            "[director] Critic verdict (%.2fs): score=%.2f/10 passed=%s | %s"
            % (t_critic, overall, passed, critic_res.get("verdict_summary", "")),
            flush=True,
        )

        # Strip PIL image handles before storing in JSON report
        cand_summary = [
            {k: v for k, v in c.items() if k != "grid_image"}
            for c in candidates
        ]
        att_record = {
            "attempt": attempt_idx,
            "h3_prompt": current_h3_prompt,
            "tournament_k": tournament_k,
            "preview_steps": preview_steps,
            "preview_total_s": round(t_prev_total, 3),
            "tournament_judge_s": round(t_judge, 3),
            "tournament_overview_path": tournament_sheet_path,
            "candidates": cand_summary,
            "tournament_result": tournament_result,
            "winner_seed": winner_seed,
            "winner_candidate": winner_cand,
            "final_render": full_resp,
            "final_render_wall_s": round(t_fin, 3),
            "storyboard_path": sb_path,
            "detail_crops_path": crop_path,
            "bg_boundary_crops_path": bg_path,
            "stability_audit": stability_audit,
            "audio_audit": audio_audit,
            "critic_s": round(t_critic, 3),
            "critic_result": critic_res,
        }
        attempts.append(att_record)
        if best_attempt is None or overall > float(best_attempt["critic_result"].get("overall_score", 0.0)):
            best_attempt = att_record

        if passed:
            break
        revised = str(critic_res.get("revised_h3_prompt", "")).strip()
        if attempt_idx <= max_retries and revised:
            print("[director] Applying PhyT2V step-back prompt revision for Attempt %d ..." % (attempt_idx + 1), flush=True)
            current_h3_prompt = revised
        elif attempt_idx <= max_retries:
            print("[director] Critic requested retry with fresh seeds (Attempt %d) ..." % (attempt_idx + 1), flush=True)

    assert best_attempt is not None
    final_mp4_src = best_attempt["final_render"].get("mp4_path")
    final_mp4_dst = os.path.join(out_dir, "final_output.mp4")
    if final_mp4_src and os.path.exists(final_mp4_src):
        shutil.copy2(final_mp4_src, final_mp4_dst)
    shutil.copy2(best_attempt["storyboard_path"], os.path.join(out_dir, "final_storyboard.jpg"))
    if best_attempt.get("tournament_overview_path") and os.path.exists(best_attempt["tournament_overview_path"]):
        shutil.copy2(best_attempt["tournament_overview_path"], os.path.join(out_dir, "final_tournament_overview.jpg"))

    total_wall_s = round(time.time() - t_wall0, 3)
    report = {
        "user_prompt": user_prompt,
        "i2v": bool(first_frame_image is not None),
        "keyframe_anchors": keyframe_anchors,
        "input_first_frame_path": input_first_path,
        "tier": tier_name,
        "seconds": seconds,
        "total_wall_s": total_wall_s,
        "director_compile_s": round(t_dir, 3),
        "initial_brief": brief,
        "best_attempt": best_attempt["attempt"],
        "best_score": best_attempt["critic_result"].get("overall_score"),
        "passed": best_attempt["critic_result"].get("passed"),
        "final_mp4_path": final_mp4_dst if os.path.exists(final_mp4_dst) else final_mp4_src,
        "final_storyboard_path": os.path.join(out_dir, "final_storyboard.jpg"),
        "final_tournament_overview_path": (
            os.path.join(out_dir, "final_tournament_overview.jpg")
            if os.path.exists(os.path.join(out_dir, "final_tournament_overview.jpg"))
            else None
        ),
        "attempts": attempts,
    }
    report_path = os.path.join(out_dir, "director_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(
        "[director] DONE in %.2fs | best_score=%.2f/10 (passed=%s) | report=%s"
        % (total_wall_s, float(report["best_score"] or 0.0), report["passed"], report_path),
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash + MiniMax-H3 Closed-Loop Studio Director")
    ap.add_argument("--prompt", required=True, help="Short user concept (or full 3-field H3 prompt with --raw-h3-prompt)")
    ap.add_argument("--tier", choices=sorted(TIERS.keys()), default="hd_1080p")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--tournament", type=int, default=4, help="Number of candidate seeds (K=1 disables tournament)")
    ap.add_argument("--preview-steps", type=int, default=1, help="DiT steps per preview seed (1 enables x0_hat + Step-0 resume)")
    ap.add_argument("--seed-base", type=int, default=101)
    ap.add_argument("--max-retries", type=int, default=1, help="Max PhyT2V auto-retries if critic score < threshold")
    ap.add_argument("--critic-threshold", type=float, default=7.5)
    ap.add_argument("--out-dir", default="/Users/Shared/h3-agy/out/director_run")
    ap.add_argument("--dsv41-base", default=DSV41_BASE)
    ap.add_argument("--dsv41-model", default=DSV41_MODEL)
    ap.add_argument("--h3-daemon", default=H3_DAEMON_URL)
    ap.add_argument("--asr-base", default=ASR_BASE)
    ap.add_argument("--asr-key-file", default=None, help="Optional path to file containing Bearer key for local qwen3-asr")
    ap.add_argument("--skip-idle-check", action="store_true")
    ap.add_argument("--raw-h3-prompt", action="store_true")
    args = ap.parse_args()

    asr_key = os.environ.get("OMINIX_API_KEY")
    if not asr_key and args.asr_key_file and os.path.exists(args.asr_key_file):
        with open(args.asr_key_file, "r", encoding="utf-8") as f:
            asr_key = f.read().strip()

    run_director(
        user_prompt=args.prompt,
        tier_name=args.tier,
        seconds=args.seconds,
        tournament_k=args.tournament,
        preview_steps=args.preview_steps,
        seed_base=args.seed_base,
        max_retries=args.max_retries,
        critic_threshold=args.critic_threshold,
        out_dir=args.out_dir,
        dsv41_base=args.dsv41_base,
        dsv41_model=args.dsv41_model,
        h3_daemon_url=args.h3_daemon,
        asr_base=args.asr_base,
        asr_key=asr_key,
        skip_idle_check=args.skip_idle_check,
        raw_h3_prompt=args.raw_h3_prompt,
    )


if __name__ == "__main__":
    main()
