#!/usr/bin/env python3
"""Step 20 (Wenzhou dialect, Mac): turn OCR'd subtitle cues of TV news episodes into SFT segments.

Input: `{id}.cues.jsonl` from 12_ocr_subtitles.py (Mandarin subtitles burned into the Wenzhou-dialect news show
《百晓讲新闻》) and the episode videos `{id}.mp4`. Consecutive cues are grouped into segments of <= --max_sec with gaps
<= --max_gap; the audio is cut from the episode (16 kHz mono) with small margins; the label is the cues joined with
"，" (the subtitles carry no punctuation, spaces inside a cue are clause breaks). The task is dialect speech -> Mandarin
text, so the labels are what the subtitler wrote, digits included.

Filters: cue conf >= --min_conf, segment 0.8-25 s, 1.2-9 chars/s, no reporter credits (…台 报道 / 记者 …), no cue
longer than --max_cue (a static caption, not speech), no scrolling-crawl text (shifted windows of one long notice) and no
clause repeated inside a segment (OCR re-display). Split by episode: --n_test / --n_dev episodes held out
(deterministic hash of the id). Rows use the SFT schema (`language Chinese<asr_text>{text}`), plus `labels_raw.jsonl`
(audio, talk, start, end) for 13_score_subs.py-style talk-level scoring.

  python 20_cues_to_segments.py --cues ~/.OminiX/data/wz_subs --videos ~/.OminiX/data/wz_video --out ~/.OminiX/data/wz_sft
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import SR, _levenshtein, read_jsonl, write_jsonl  # noqa: E402

CREDIT = re.compile(r"(台|记者|编辑|摄像|通讯员)\s*报道|^记者\s|^（?记者|百晓|^\(?本台|微信|电[话活][:：]|热线|扫码|二维码|℃|\d+-\d+C\b|"
                    r"来温返温|明天[阴晴多云小中大雨雪]")   # show credits, tickers, weather crawl


def clean_cue(t):
    t = re.sub(r"[\s　]+", "，", t.strip())
    t = re.sub(r"[，,]+", "，", t).strip("，")
    t = re.sub(r"[（(《〈][^）)》〉]{0,6}$", "", t)         # dangling bracket from an OCR flicker
    return t


def scroll_like(parts, kmin=8, pos=2):
    """A scrolling crawl (government notices at the end of the show) OCRs as shifted windows of one long text: the
    tail of one clause reappears at the head of the next."""
    for a, b in zip(parts, parts[1:]):
        for k in range(kmin, min(len(a), len(b)) + 1):
            if a[-k:] != a and 0 <= b.find(a[-k:]) <= pos:
                return True
    return False


def repeated_clause(parts, lmin=4):
    """The same clause twice in one segment: an OCR re-display of a caption (or a genuine repeat we cannot tell apart)."""
    c = Counter(p for p in parts if len(p) >= lmin)
    return any(v > 1 for v in c.values())


def group(cues, max_sec, max_gap, max_cue, min_conf, min_split_gap=0.25):
    """Consecutive cues -> segments. A gap > max_gap always splits; when a group would exceed max_sec it is split at
    the largest pause inside it (>= min_split_gap) so the cut does not fall mid-word in continuous speech."""
    segs, cur = [], []
    for c in cues:
        if c["conf"] < min_conf or c["end"] - c["start"] > max_cue or len(clean_cue(c["text"])) < 2:
            if cur:
                segs.append(cur)
                cur = []
            continue
        if cur and c["start"] - cur[-1]["end"] > max_gap:
            segs.append(cur)
            cur = []
        if cur and c["end"] - cur[0]["start"] > max_sec:
            gaps = [(cur[i]["start"] - cur[i - 1]["end"], i) for i in range(1, len(cur))]
            g, i = max(gaps) if gaps else (0.0, len(cur))
            if g >= min_split_gap:
                segs.append(cur[:i])
                cur = cur[i:]
            else:
                segs.append(cur)
                cur = []
        cur.append(c)
    if cur:
        segs.append(cur)
    return segs


def split_of(vid, n_test, n_dev, ids, fixed=None):
    """fixed = {"test": set(ids), "dev": set(ids)} keeps an earlier split's held-out episodes (so numbers stay comparable
    when more episodes are added); everything else goes to train."""
    if fixed is not None:
        return "test" if vid in fixed["test"] else "dev" if vid in fixed["dev"] else "train"
    order = sorted(ids, key=lambda i: hashlib.md5(i.encode()).hexdigest())
    if vid in order[:n_test]:
        return "test"
    if vid in order[n_test:n_test + n_dev]:
        return "dev"
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_sec", type=float, default=20.0)
    ap.add_argument("--max_gap", type=float, default=0.8)
    ap.add_argument("--max_cue", type=float, default=12.0)
    ap.add_argument("--min_conf", type=float, default=0.5)
    ap.add_argument("--pad_start", type=float, default=0.2)
    ap.add_argument("--pad_end", type=float, default=0.35)
    ap.add_argument("--n_test", type=int, default=30)
    ap.add_argument("--n_dev", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep_split", default="", help="dir of an earlier build: reuse its test/dev episodes, new ones -> train")
    args = ap.parse_args()
    fixed = None
    if args.keep_split:
        fixed = {k: {r["talk"] for r in read_jsonl(Path(args.keep_split) / f"{k}.jsonl")} for k in ("test", "dev")}
        print(f"keeping split from {args.keep_split}: {len(fixed['test'])} test / {len(fixed['dev'])} dev episodes")
    out = Path(args.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    cue_files = sorted(Path(args.cues).glob("*.cues.jsonl"))
    ids = [p.name.split(".")[0] for p in cue_files]
    def media(vid):
        """episode media: the mp4 downloaded on the Mac, or the 16 kHz flac/m4a shipped back from the mini fleet"""
        for ext in ("mp4", "flac", "m4a", "mkv"):
            p = Path(args.videos) / f"{vid}.{ext}"
            if p.exists():
                return p
        return None

    ids = [i for i in ids if media(i) is not None]
    print(f"{len(ids)} episodes with cues and media")

    def one(vid):
        cues = sorted(read_jsonl(Path(args.cues) / f"{vid}.cues.jsonl"), key=lambda c: c["start"])
        src = str(media(vid))
        dur_ep = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                       src], capture_output=True, text=True).stdout.strip() or 0)
        rows, drop = [], Counter()
        for i, seg in enumerate(group(cues, args.max_sec, args.max_gap, args.max_cue, args.min_conf)):
            parts = []
            for c in seg:
                t = clean_cue(c["text"])
                if parts and _levenshtein(t, parts[-1]) <= max(2, int(0.3 * max(len(t), len(parts[-1])))):
                    continue                                   # OCR re-read of the same subtitle after a dropout
                parts.append(t)
            text = "，".join(parts)
            text = re.sub(r"，+", "，", text).strip("，")
            s = max(0.0, seg[0]["start"] - args.pad_start)
            e = min(dur_ep, seg[-1]["end"] + args.pad_end) if dur_ep else seg[-1]["end"] + args.pad_end
            d = e - s
            cjk = len(re.findall(r"[一-鿿]", text))
            if d < 0.8 or d > 25:
                drop["duration"] += 1
                continue
            if cjk < 2 or not 1.2 <= cjk / d <= 9:
                drop["rate"] += 1
                continue
            if CREDIT.search(text):
                drop["credit"] += 1
                continue
            clauses = text.split("，")
            if scroll_like(clauses) or repeated_clause(clauses):
                drop["scroll"] += 1
                continue
            p = out / "wav" / f"{vid}_{i:04d}.wav"
            if not p.exists():
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{s:.2f}", "-t", f"{d:.2f}", "-i",
                                src, "-vn", "-ac", "1", "-ar", str(SR), str(p)], check=True)
            rows.append({"audio": str(p), "text": f"language Chinese<asr_text>{text}。", "prompt": "", "talk": vid,
                         "start": round(s, 2), "end": round(e, 2), "duration": round(d, 3), "ref": text + "。",
                         "language": "wuu", "source": "wz_sub", "n_cues": len(seg),
                         "conf": round(min(c["conf"] for c in seg), 2)})
        return vid, rows, drop

    all_rows, drops = {}, Counter()
    with ThreadPoolExecutor(args.workers) as ex:
        for vid, rows, drop in ex.map(one, ids):
            all_rows[vid] = rows
            drops.update(drop)
            print(f"{vid}: {len(rows)} segments / {sum(r['duration'] for r in rows) / 60:.1f} min  dropped {dict(drop)}", flush=True)
    splits = {"train": [], "dev": [], "test": []}
    for vid, rows in all_rows.items():
        splits[split_of(vid, args.n_test, args.n_dev, list(all_rows), fixed)].extend(rows)
    for k, rows in splits.items():
        write_jsonl(out / f"{k}.jsonl", rows)
        print(f"{k}: {len(rows)} segments, {sum(r['duration'] for r in rows) / 3600:.2f} h, "
              f"{len({r['talk'] for r in rows})} episodes")
    write_jsonl(out / "labels_raw.jsonl", [r for rows in splits.values() for r in rows])
    print("dropped:", dict(drops))


if __name__ == "__main__":
    main()
