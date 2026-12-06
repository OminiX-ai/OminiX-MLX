#!/usr/bin/env python3
"""Step 14a (box): re-create the GOSIM segment wavs from full-talk audio using the timings in labels_raw.jsonl.

The first training box (which held all 23k segments) is gone; the Mac kept only a quarter. The segments were cut
from the YouTube audio, so re-downloading the talks and cutting at the same [start, end] reproduces them.
Only missing wavs are written; existing ones are left alone.

  python 14a_cut_segments.py --raw ~/data/gosim/full/labels_raw.jsonl --audio_dir ~/data/gosim_audio --workers 32
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl  # noqa: E402


def cut(src, start, end, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(src),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000, r.stderr.strip()[-200:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--talks", default="", help="comma list to restrict (default: every talk with audio present)")
    args = ap.parse_args()
    audio = {}
    for p in Path(args.audio_dir).iterdir():
        if p.suffix in (".m4a", ".webm", ".opus", ".mp3", ".wav"):
            audio[p.stem] = p
    only = set(args.talks.split(",")) if args.talks else None
    jobs = []
    for r in read_jsonl(args.raw):
        dst = Path(r["audio"])
        if only and r["talk"] not in only:
            continue
        if dst.exists() or r["talk"] not in audio:
            continue
        jobs.append((audio[r["talk"]], r["start"], r["end"], dst))
    print(f"{len(audio)} talks with audio; {len(jobs)} segments to cut", flush=True)
    ok = bad = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(cut, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs)):
            good, err = f.result()
            if good:
                ok += 1
            else:
                bad += 1
                if bad <= 5:
                    print("FAILED", futs[f][3], err, flush=True)
            if i % 2000 == 0 and i:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"cut {ok} segments, {bad} failed")


if __name__ == "__main__":
    main()
