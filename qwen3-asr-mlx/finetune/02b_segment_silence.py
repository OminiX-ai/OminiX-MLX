#!/usr/bin/env python3
"""Step 2b: cut talks into 15–30 s segments at pauses — for the pseudo-label route, where no
reference transcript exists yet (so no aligner). Energy-based, no model needed.

  python 02b_segment_silence.py --audio_dir ~/data/gosim/yt --out_dir ~/data/gosim/segments_auto [--ids a,b,c]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import SR, load_wav, write_jsonl, write_wav  # noqa: E402

FRAME = int(0.02 * SR)  # 20 ms


def pauses(a, min_pause=0.3):
    """[(start_s, end_s)] of low-energy runs >= min_pause, threshold adapted per talk."""
    n = len(a) // FRAME
    e = np.log10((a[: n * FRAME].reshape(n, FRAME) ** 2).mean(axis=1) + 1e-10)
    thr = np.percentile(e, 20) + 0.25 * (np.percentile(e, 80) - np.percentile(e, 20))
    quiet = e < thr
    out, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * FRAME / SR >= min_pause:
                out.append((i * FRAME / SR, j * FRAME / SR))
            i = j
        else:
            i += 1
    return out


def segment(a, min_sec=15.0, max_sec=30.0):
    dur = len(a) / SR
    ps = pauses(a)
    cuts, start = [], 0.0
    while dur - start > max_sec:
        window = [p for p in ps if start + min_sec <= (p[0] + p[1]) / 2 <= start + max_sec]
        cut = (max(window, key=lambda p: p[1] - p[0])[0] + max(window, key=lambda p: p[1] - p[0])[1]) / 2 \
            if window else start + max_sec
        cuts.append((start, cut))
        start = cut
    if dur - start >= 2.0:
        cuts.append((start, dur))
    return cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ids", default="", help="comma-separated talk ids (default: all wavs)")
    ap.add_argument("--ids_file", default="", help="file with talk ids, comma/newline separated")
    ap.add_argument("--min_sec", type=float, default=15.0)
    ap.add_argument("--max_sec", type=float, default=30.0)
    args = ap.parse_args()

    wavs = sorted(Path(args.audio_dir).glob("*.wav"))
    ids = args.ids
    if args.ids_file:
        ids = Path(args.ids_file).read_text().replace("\n", ",")
    if ids:
        keep = {i.strip() for i in ids.split(",") if i.strip()}
        wavs = [w for w in wavs if w.stem in keep]
        print(f"{len(wavs)} of {len(keep)} requested talks found in {args.audio_dir}")
    rows = []
    for w in wavs:
        a = load_wav(w)
        for k, (s, e) in enumerate(segment(a, args.min_sec, args.max_sec)):
            p = Path(args.out_dir) / w.stem / f"{w.stem}_{k:04d}.wav"
            write_wav(p, a[int(s * SR): int(e * SR)])
            rows.append({"talk": w.stem, "seg": k, "audio": str(p), "start": round(s, 3), "end": round(e, 3),
                         "duration": round(e - s, 3), "text": "", "source": "silence"})
        print(f"{w.stem}: {len(a)/SR/60:.0f} min -> {sum(1 for r in rows if r['talk']==w.stem)} segments", flush=True)
    write_jsonl(Path(args.out_dir) / "segments.jsonl", rows)
    print(f"{len(rows)} segments, {sum(r['duration'] for r in rows)/3600:.1f} h")


if __name__ == "__main__":
    main()
