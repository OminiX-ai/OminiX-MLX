#!/usr/bin/env python3
"""Step 2: turn (talk audio, correct transcript) into 6–28 s training segments.

Transcripts are matched to audio by file stem: <audio_dir>/<id>.wav ↔ <transcripts_dir>/<id>.{srt,vtt,txt},
or via --map CSV with columns id,transcript_path.

  .srt/.vtt  → merge cues into segments, then tighten each boundary with Qwen3-ForcedAligner.
  .txt       → anchor the text to the step-1 rough transcript with difflib, cut ≤4-min windows,
               run the ForcedAligner per window, then split at sentence punctuation.

  python 02_align_segment.py --audio_dir ~/data/gosim/yt --transcripts_dir ~/data/gosim/transcripts \
      --rough_dir ~/data/gosim/rough --out_dir ~/data/gosim/segments --aligner ~/models/Qwen3-ForcedAligner-0.6B
"""
import argparse
import csv
import difflib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (SENT_END, SR, load_wav, merge_cues, norm_zh, read_transcript,  # noqa: E402
                    write_jsonl, write_wav)

PAD = 0.15          # seconds of padding around aligned boundaries
WINDOW_SEC = 240.0  # ForcedAligner handles ≤ 5 min; stay well under
MIN_ANCHOR = 6      # matching block length (normalized chars) to trust as a time anchor


class Aligner:
    def __init__(self, path, language):
        from qwen_asr import Qwen3ForcedAligner
        self.m = Qwen3ForcedAligner.from_pretrained(path)
        self.language = language

    def align(self, audio, text):
        """-> [(unit_text, start, end)] in seconds relative to `audio`."""
        res = self.m.align((audio, SR), text, self.language)[0]
        items = [(it.text, float(it.start_time), float(it.end_time)) for it in res.items]
        if items and max(e for _, _, e in items) > 10 * len(audio) / SR:  # ms → s guard
            items = [(t, s / 1000, e / 1000) for t, s, e in items]
        return items


def map_units_to_text(items, text):
    """Locate each aligned unit in `text`; returns [(pos_start, pos_end, t_start, t_end)]."""
    spans, cur = [], 0
    for unit, s, e in items:
        u = unit.strip()
        if not u:
            continue
        j = text.find(u, cur)
        if j < 0 or j - cur > 40:  # tolerate small skips only
            continue
        spans.append((j, j + len(u), s, e))
        cur = j + len(u)
    return spans


def split_spans(text, spans, min_sec, max_sec):
    """Cut text at sentence punctuation into segments of min_sec..max_sec using unit times."""
    segs, start_i = [], 0
    while start_i < len(spans):
        end_i, last_ok = start_i, None
        while end_i < len(spans) and spans[end_i][3] - spans[start_i][2] <= max_sec:
            tail = text[spans[end_i][1]: spans[end_i + 1][0] if end_i + 1 < len(spans) else len(text)]
            if any(ch in SENT_END for ch in tail) and spans[end_i][3] - spans[start_i][2] >= min_sec:
                last_ok = end_i
            end_i += 1
        if last_ok is None:
            last_ok = max(start_i, end_i - 1)
        a, b = spans[start_i], spans[last_ok]
        t_end_pos = spans[last_ok + 1][0] if last_ok + 1 < len(spans) else len(text)
        segs.append((a[2], b[3], text[a[0]:t_end_pos].strip()))
        start_i = last_ok + 1
    return segs


def anchors_from_rough(ref_text, rough):
    """[(ref_pos, time)] anchors by matching normalized reference vs rough hypothesis."""
    ref_n, ref_idx = norm_zh(ref_text)
    hyp_n, hyp_t = "", []
    for ch in rough["chunks"]:
        n, _ = norm_zh(ch["text"])
        dur = ch["end"] - ch["start"]
        hyp_n += n
        hyp_t += [ch["start"] + dur * k / max(1, len(n)) for k in range(len(n))]
    sm = difflib.SequenceMatcher(None, ref_n, hyp_n, autojunk=False)
    anchors = [(0, 0.0)]
    for a, b, size in sm.get_matching_blocks():
        if size >= MIN_ANCHOR:
            anchors.append((ref_idx[a], hyp_t[b]))
            anchors.append((ref_idx[a + size - 1] + 1, hyp_t[b + size - 1]))
    anchors.append((len(ref_text), rough["duration"]))
    # keep monotonic
    out = []
    for p, t in sorted(anchors):
        if not out or (p >= out[-1][0] and t >= out[-1][1]):
            out.append((p, t))
    return out


def windows_from_anchors(ref_text, anchors):
    """Cut the talk into ≤WINDOW_SEC windows at anchor points: [(t0, t1, text_slice)]."""
    wins, i = [], 0
    while i < len(anchors) - 1:
        p0, t0 = anchors[i]
        j = i + 1
        while j + 1 < len(anchors) and anchors[j + 1][1] - t0 <= WINDOW_SEC:
            j += 1
        p1, t1 = anchors[j]
        if t1 - t0 > WINDOW_SEC + 30 or p1 <= p0:  # un-anchored stretch: skip it
            i = j
            continue
        wins.append((t0, t1, ref_text[p0:p1].strip()))
        i = j
    return wins


def process_talk(tid, wav, tpath, rough_dir, aligner, out_dir, min_sec, max_sec, refine):
    kind, data = read_transcript(tpath)
    audio = load_wav(wav)
    dur = len(audio) / SR
    segs = []
    if kind == "cues":
        for s, e, text in merge_cues(data, min_sec, max_sec):
            s0, e0 = max(0.0, s - 0.5), min(dur, e + 0.5)
            if refine and aligner is not None:
                items = aligner.align(audio[int(s0 * SR): int(e0 * SR)], text)
                if items:
                    s, e = s0 + items[0][1], s0 + items[-1][2]
            segs.append((max(0.0, s - PAD), min(dur, e + PAD), text))
    else:
        rough_p = Path(rough_dir) / f"{tid}.json"
        if not rough_p.exists():
            raise FileNotFoundError(f"plain-text transcript needs step-1 output: {rough_p}")
        rough = json.loads(rough_p.read_text(encoding="utf-8"))
        for t0, t1, text in windows_from_anchors(data, anchors_from_rough(data, rough)):
            a0, a1 = int(max(0, t0 - 1.0) * SR), int(min(dur, t1 + 1.0) * SR)
            items = aligner.align(audio[a0:a1], text)
            spans = map_units_to_text(items, text)
            for s, e, seg_text in split_spans(text, spans, min_sec, max_sec):
                segs.append((max(0.0, a0 / SR + s - PAD), min(dur, a0 / SR + e + PAD), seg_text))
    rows = []
    for k, (s, e, text) in enumerate(segs):
        if e - s < 1.0 or not text:
            continue
        p = Path(out_dir) / tid / f"{tid}_{k:04d}.wav"
        write_wav(p, audio[int(s * SR): int(e * SR)])
        rows.append({"talk": tid, "seg": k, "audio": str(p), "start": round(s, 3), "end": round(e, 3),
                     "duration": round(e - s, 3), "text": text, "source": kind})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--transcripts_dir")
    ap.add_argument("--map", help="CSV id,transcript_path (alternative to --transcripts_dir)")
    ap.add_argument("--rough_dir", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--aligner", default="Qwen/Qwen3-ForcedAligner-0.6B")
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--min_sec", type=float, default=6.0)
    ap.add_argument("--max_sec", type=float, default=28.0)
    ap.add_argument("--no_refine", action="store_true", help="srt/vtt: trust cue times, skip aligner")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pairs = []
    if args.map:
        with open(args.map, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pairs.append((r["id"], Path(args.audio_dir) / f"{r['id']}.wav", Path(r["transcript_path"])))
    else:
        for t in sorted(Path(args.transcripts_dir).iterdir()):
            if t.suffix.lower() in (".srt", ".vtt", ".txt", ".md"):
                pairs.append((t.stem, Path(args.audio_dir) / f"{t.stem}.wav", t))
    pairs = [p for p in pairs if p[1].exists()]
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"{len(pairs)} talks with both audio and transcript")

    need_aligner = not args.no_refine or any(p[2].suffix.lower() in (".txt", ".md") for p in pairs)
    aligner = Aligner(args.aligner, args.language) if need_aligner else None
    all_rows, failed = [], []
    for i, (tid, wav, tpath) in enumerate(pairs, 1):
        try:
            rows = process_talk(tid, wav, tpath, args.rough_dir, aligner, args.out_dir,
                                args.min_sec, args.max_sec, not args.no_refine)
            all_rows += rows
            print(f"[{i}/{len(pairs)}] {tid}: {len(rows)} segments, "
                  f"{sum(r['duration'] for r in rows)/60:.1f} min", flush=True)
        except Exception as e:  # keep going; report at the end
            failed.append((tid, repr(e)))
            traceback.print_exc()
    write_jsonl(Path(args.out_dir) / "segments.jsonl", all_rows)
    hours = sum(r["duration"] for r in all_rows) / 3600
    print(f"\n{len(all_rows)} segments, {hours:.1f} h -> {Path(args.out_dir) / 'segments.jsonl'}")
    if failed:
        print(f"{len(failed)} talks failed:", *[f"  {t}: {e}" for t, e in failed], sep="\n")


if __name__ == "__main__":
    main()
