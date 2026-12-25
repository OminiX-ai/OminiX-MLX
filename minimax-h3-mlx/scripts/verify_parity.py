#!/usr/bin/env python3
"""Numerical & perceptual parity verifier comparing OminiX-MLX 4-Mac outputs against single-Mac MLX SOTA."""

import argparse
import math
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np


def stats(name: str, a: np.ndarray, b: np.ndarray):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    diff = np.abs(a - b)
    mae = float(diff.mean())
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    max_abs = float(diff.max())
    rms_a = float(np.sqrt(np.mean(a**2))) + 1e-12
    rel_rmse = rmse / rms_a
    cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(
        f"  {name:16s}: cos={cos:.6f}  rel_rmse={rel_rmse:.5f}  mae={mae:.6f}  max_abs={max_abs:.5f}  ref_rms={rms_a:.5f}"
    )


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir", help="Single-Mac MLX SOTA reference output dir")
    ap.add_argument("cand_dir", help="4-Mac OminiX-MLX candidate output dir")
    ap.add_argument("--frames", type=int, default=125)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=1344)
    args = ap.parse_args()

    ref = Path(args.ref_dir)
    cand = Path(args.cand_dir)
    print(f"=== Parity Report: {cand.name} vs {ref.name} ===")

    rl = mx.load(str(ref / "latents.safetensors"))
    cl = mx.load(str(cand / "latents.safetensors"))
    for k in ("text_embeds", "video_latents", "audio_latents"):
        if k in rl and k in cl:
            stats(k, np.array(rl[k].astype(mx.float32)), np.array(cl[k].astype(mx.float32)))

    rv = np.frombuffer((ref / "video.rgb").read_bytes(), dtype=np.uint8).astype(np.float64)
    cv = np.frombuffer((cand / "video.rgb").read_bytes(), dtype=np.uint8).astype(np.float64)
    n = min(rv.size, cv.size)
    rv, cv = rv[:n], cv[:n]
    mse = float(np.mean((rv - cv) ** 2))
    psnr = 99.0 if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)
    mae_px = float(np.mean(np.abs(rv - cv)))
    max_px = float(np.max(np.abs(rv - cv)))
    print(f"  {'video.rgb':16s}: PSNR={psnr:.2f} dB  MAE={mae_px:.3f}/255  max_diff={max_px:.0f}/255  (bytes={n})")

    ra = read_wav(ref / "audio.wav")
    ca = read_wav(cand / "audio.wav")
    na = min(ra.size, ca.size)
    ra, ca = ra[:na], ca[:na]
    amse = float(np.mean((ra - ca) ** 2))
    asnr = 99.0 if amse == 0.0 else 10.0 * math.log10((float(np.mean(ra**2)) + 1e-12) / amse)
    acos = float(np.sum(ra * ca) / (np.linalg.norm(ra) * np.linalg.norm(ca) + 1e-12))
    print(f"  {'audio.wav':16s}: SNR={asnr:.2f} dB  cos={acos:.6f}  MAE={float(np.mean(np.abs(ra - ca))):.5f}  (samples={na})")


if __name__ == "__main__":
    main()
