#!/usr/bin/env python3
"""Step 10 (term training): turn the 24 kHz Qwen3-TTS outputs into 16 kHz SFT rows with acoustic augmentation.

Per item (deterministic per id): trim long leading/trailing silence, resample 24k->16k, then
  - speed perturbation by resampling (Kaldi style; 0.9 / 1.0 / 1.1, never slower for items already generated slow),
  - synthetic room reverb (exponentially decaying noise RIR, RT60 0.15-0.6 s) with p=0.4,
  - coloured noise (white / pink / brown) at 8-30 dB SNR with p=0.6,
  - band-limiting (far mic / telephone: low-pass 3.4-5 kHz) with p=0.15,
  - random level (peak 0.3-0.95).
A small clean slice (--dev_frac) is kept un-augmented as a synthetic dev set. Rows use the same schema as
08_prepare_ascend.py (`language Chinese<asr_text>{text}` labels).

  python 10_augment_tts.py --manifest ~/.OminiX/data/termsynth/manifest.jsonl --wav_dir ~/.OminiX/data/termsynth/wav24k \
      --log ~/.OminiX/data/termsynth/tts_log.jsonl --out ~/.OminiX/data/termsynth/sft
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).parent))
from common import SR, read_jsonl, write_jsonl, write_wav  # noqa: E402


def trim_silence(a, sr, thresh_db=-40.0, keep=0.25):
    frame = int(0.02 * sr)
    if len(a) < 2 * frame:
        return a
    n = len(a) // frame
    e = 20 * np.log10(np.sqrt((a[: n * frame].reshape(n, frame) ** 2).mean(1)) + 1e-9)
    loud = np.where(e > e.max() + thresh_db)[0]
    if len(loud) == 0:
        return a
    s = max(0, loud[0] * frame - int(keep * sr))
    t = min(len(a), (loud[-1] + 1) * frame + int(keep * sr))
    return a[s:t]


def resample(a, src, dst):
    if src == dst:
        return a
    from math import gcd
    g = gcd(src, dst)
    return signal.resample_poly(a, dst // g, src // g).astype(np.float32)


def speed_perturb(a, factor, sr):
    # resample so that playback at `sr` is `factor` times faster (pitch shifts with it, as in Kaldi)
    n = int(round(len(a) / factor))
    return signal.resample(a, n).astype(np.float32)


def coloured_noise(n, kind, rng):
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white":
        return w
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    spec = spec / (f ** (0.5 if kind == "pink" else 1.0))
    return np.fft.irfft(spec, n).astype(np.float32)


def add_noise(a, snr_db, kind, rng):
    nz = coloured_noise(len(a), kind, rng)
    p_sig = (a ** 2).mean() + 1e-9
    p_nz = (nz ** 2).mean() + 1e-9
    return a + nz * np.sqrt(p_sig / (p_nz * 10 ** (snr_db / 10)))


def reverb(a, sr, rt60, rng):
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    rir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * t / rt60)  # -60 dB at rt60
    rir[: int(0.002 * sr)] = 0.0                                              # pre-delay, then direct path
    rir[0] = 1.0
    rir *= 0.6 / (np.abs(rir).sum() + 1e-9) * len(rir) ** 0.5 / 10
    rir[0] = 1.0
    y = signal.fftconvolve(a, rir)[: len(a)]
    return (y / (np.abs(y).max() + 1e-9) * np.abs(a).max()).astype(np.float32)


def lowpass(a, sr, fc):
    sos = signal.butter(6, fc / (sr / 2), btype="low", output="sos")
    return signal.sosfiltfilt(sos, a).astype(np.float32)


def augment(a, sr, seed, slow_item):
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    aug = {}
    sp = r.choices([0.9, 1.0, 1.1], [0.0 if slow_item else 0.2, 0.6, 0.2])[0]
    if sp != 1.0:
        a = speed_perturb(a, sp, sr)
    aug["speed"] = sp
    if r.random() < 0.4:
        rt = r.uniform(0.15, 0.6)
        a = reverb(a, sr, rt, rng)
        aug["rt60"] = round(rt, 2)
    if r.random() < 0.6:
        snr, kind = r.uniform(8, 30), r.choice(["white", "pink", "pink", "brown"])
        a = add_noise(a, snr, kind, rng)
        aug["snr"], aug["noise"] = round(snr, 1), kind
    if r.random() < 0.15:
        fc = r.uniform(3400, 5000)
        a = lowpass(a, sr, fc)
        aug["lowpass"] = int(fc)
    peak = r.uniform(0.3, 0.95)
    a = a / (np.abs(a).max() + 1e-9) * peak
    aug["peak"] = round(peak, 2)
    return np.clip(a, -1, 1).astype(np.float32), aug


def label_text(t):
    # Qwen3-ASR style: single spaces, no space between CJK and punctuation
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r" ?([，。！？、：；）])", r"\1", t)
    t = re.sub(r"([（]) ?", r"\1", t)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--log", required=True, nargs="+", help="tts_log.*.jsonl from batch_synthesize (only status=ok items are used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev_frac", type=float, default=0.03)
    ap.add_argument("--min_sec", type=float, default=0.8)
    ap.add_argument("--max_sec", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ok = {}
    for r in (x for f in args.log for x in read_jsonl(f)):
        if r["status"] == "ok":
            ok[r["id"]] = r
    out = Path(args.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    (out / "wav_clean").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    train, dev, skipped, augs = [], [], Counter(), Counter()
    for m in read_jsonl(args.manifest):
        if m["id"] not in ok:
            skipped["not_synthesized"] += 1
            continue
        src = Path(args.wav_dir) / f"{m['id']}.wav"
        a, sr = sf.read(src, dtype="float32", always_2d=False)
        if a.ndim > 1:
            a = a.mean(1)
        a = trim_silence(a, sr)
        a = resample(a, sr, SR)
        is_dev = rng.random() < args.dev_frac
        clean_p = out / "wav_clean" / f"{m['id']}.wav"
        write_wav(clean_p, a)               # un-augmented copy for the ASR round-trip check (10b)
        aug = {}
        if not is_dev:
            a, aug = augment(a, SR, seed=int(m["id"][2:]) * 7919 + args.seed, slow_item=m.get("speed", 1.0) < 1.0)
        dur = len(a) / SR
        if dur < args.min_sec or dur > args.max_sec:
            skipped["duration"] += 1
            continue
        for k in aug:
            augs[k] += 1
        p = out / "wav" / f"{m['id']}.wav"
        write_wav(p, a)
        text = label_text(m.get("label") or m["text"])   # `label` = written form when TTS was fed a spoken form
        row = {"audio": str(p), "text": f"language Chinese<asr_text>{text}", "prompt": "", "talk": f"tts_{m['speaker']}",
               "duration": round(dur, 3), "ref": text, "language": "mixed" if re.search(r"[A-Za-z]", text) else "zh",
               "source": "tts", "term": m["term"], "cooccur": m.get("cooccur", []), "speaker": m["speaker"],
               "tts_speed": m.get("speed", 1.0), "aug": aug, "clean_audio": str(clean_p)}
        (dev if is_dev else train).append(row)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "dev.jsonl", dev)
    h = sum(r["duration"] for r in train) / 3600
    print(f"train {len(train)} rows / {h:.2f} h, dev {len(dev)} rows; skipped {dict(skipped)}; aug counts {dict(augs)} -> {out}")


if __name__ == "__main__":
    main()
