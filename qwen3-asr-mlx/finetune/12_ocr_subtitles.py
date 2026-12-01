#!/usr/bin/env python3
"""Step 12: recover GOSIM's burned-in subtitles from the videos (Apple Vision OCR) as an independent reference.

GOSIM Hangzhou 2025 / China 2024 recordings carry bilingual subtitles rendered into the picture (Chinese line
below an English translation). No caption track exists on YouTube, so we sample the bottom band of the frame
at --fps (bottom 30%: some interview edits put the Chinese line ABOVE the English one, a 20% band cut it off), OCR it with Vision (zh-Hans + en-US) and save every recognised line per frame to {video_id}.frames.jsonl
(the slow part, done once). Cues are then built from those frames: keep CJK lines that are confident and
horizontally centred (subtitles are centred; stage backdrops, slide text and the English translation are not or
score low), merge consecutive frames with the same text into {video_id}.cues.jsonl {"start","end","text","conf"}.
`--rebuild` re-derives the cues from saved frames with new filter settings without re-running OCR.

  python 12_ocr_subtitles.py --videos ~/.OminiX/data/gosim_video/*.mp4 --out ~/.OminiX/data/gosim_subs
  (run several copies on the same list: a .lock file per video shares the work)
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import _levenshtein  # noqa: E402

CJK = re.compile(r"[一-鿿]")


def ocr(path, langs=("zh-Hans", "en-US"), lang_correct=False):  # noqa: B006
    import Quartz
    import Vision
    from Foundation import NSURL
    src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path)), None)
    img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setRecognitionLanguages_(list(langs))
    req.setUsesLanguageCorrection_(bool(lang_correct))
    h = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None)
    ok, err = h.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(err)
    out = []
    for o in req.results() or []:
        c = o.topCandidates_(1)[0]
        bb = o.boundingBox()  # normalised, origin bottom-left
        out.append([round(1 - bb.origin.y - bb.size.height, 3), round(bb.origin.x, 3), round(bb.size.width, 3),
                    round(float(c.confidence()), 2), str(c.string())])
    return sorted(out)


def clean(t):
    return re.sub(r"\s+", " ", t).strip()


def frame_text(lines, min_conf, center_tol, left_max=None, y_min=0.0):
    """Chinese subtitle text of one frame: confident, CJK-bearing lines top-to-bottom, joined.
    Subtitles are centred (GOSIM: |centre - 0.5| <= center_tol) or left-anchored (Wenzhou TV news: the line starts
    at x <= left_max, which also rejects the station logo, timestamps and reporter credits on the right)."""
    def placed(l):
        return l[1] <= left_max if left_max is not None else abs(l[1] + l[2] / 2 - 0.5) <= center_tol
    keep = [l for l in lines if CJK.search(l[4]) and l[3] >= min_conf and placed(l) and l[0] >= y_min]
    if not keep:
        return "", 0.0
    y0 = keep[-1][0]                                   # a wrapped subtitle is two lines close together
    keep = [l for l in keep if y0 - l[0] < 0.6]
    return clean(" ".join(l[4] for l in keep)), min(l[3] for l in keep)


def similar(a, b, max_ratio=0.3):
    """Same cue despite an OCR flicker: identical, one a fragment of the other (fade-in), or an edit distance within
    max_ratio of the longer text (the TV font makes Vision change several characters between frames)."""
    if a == b:
        return True
    if min(len(a), len(b)) >= 4 and (a in b or b in a):
        return True
    n = max(len(a), len(b))
    return n > 0 and _levenshtein(a, b) <= max(2, int(max_ratio * n))


def merge_near_duplicates(cues, max_ratio=0.3):
    """A subtitle whose OCR drifted beyond `similar` mid-display came out as 2-3 consecutive cues with the same text:
    merge adjacent near-duplicates (same test as `similar`), keeping the reading with most frames, then the longest."""
    out = []
    for c in cues:
        if out and similar(out[-1]["text"], c["text"], max_ratio) and c["start"] - out[-1]["end"] <= 1.0:
            p = out[-1]
            p["end"] = max(p["end"], c["end"])
            p["reads"] = p.get("reads", [(p["text"], p["conf"], p.get("n", 1))]) + [(c["text"], c["conf"], c.get("n", 1))]
            best = max(p["reads"], key=lambda r: (r[2], len(r[0]), r[1]))
            p["text"], p["conf"], p["n"] = best[0], best[1], sum(r[2] for r in p["reads"])
            p["agree"] = round(best[2] / p["n"], 2)
            continue
        out.append(dict(c))
    for c in out:
        c.pop("reads", None)
    return out


def close(cur):
    """final text of a cue = the reading most frames agree on (ties: the more confident one)."""
    votes = {}
    for text, conf in cur.pop("reads"):
        n, c = votes.get(text, (0, 0.0))
        votes[text] = (n + 1, max(c, conf))
    cur["text"], (cur["n"], cur["conf"]) = max(votes.items(), key=lambda kv: kv[1])
    cur["agree"] = round(cur["n"] / sum(v[0] for v in votes.values()), 2)
    return cur


def build_cues(frames, fps, min_conf, center_tol, min_dur=0.9, left_max=None, y_min=0.0):
    cues, cur = [], None
    for fr in frames:
        t = fr["t"]
        text, conf = frame_text(fr["lines"], min_conf, center_tol, left_max, y_min)
        if cur and text and similar(text, cur["text"]):
            cur["end"] = t + 1 / fps
            cur["reads"].append((text, conf))
            continue
        if cur:
            cues.append(close(cur))
            cur = None
        if text:
            cur = {"start": t, "end": t + 1 / fps, "text": text, "conf": conf, "reads": [(text, conf)]}
    if cur:
        cues.append(close(cur))
    cues = merge_near_duplicates(cues)
    cues = [c for c in cues if c["end"] - c["start"] >= min_dur]   # one-frame flickers are OCR noise
    for c in cues:
        c["start"], c["end"] = round(c["start"], 2), round(c["end"], 2)
    return cues


def write_cues(cues, out, vid):
    with open(out, "w", encoding="utf-8") as f:
        for c in cues:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{vid}: {len(cues)} cues, {sum(len(c['text']) for c in cues)} chars -> {out}", flush=True)


def process(video, out_dir, args):
    vid = Path(video).stem
    out_dir = Path(out_dir)
    frames_p, cues_p, lock = out_dir / f"{vid}.frames.jsonl", out_dir / f"{vid}.cues.jsonl", out_dir / f"{vid}.lock"
    if frames_p.exists():
        if args.rebuild or not cues_p.exists():
            frames = [json.loads(l) for l in open(frames_p, encoding="utf-8")]
            write_cues(build_cues(frames, args.fps, args.min_conf, args.center_tol, left_max=args.left_max, y_min=args.y_min), cues_p, vid)
        else:
            print(f"{vid}: done, skip")
        return
    if lock.exists():
        print(f"{vid}: claimed by another worker, skip")
        return
    lock.touch()
    try:
        with tempfile.TemporaryDirectory() as td:
            # bottom `band` of the frame, 2x upscale helps Vision on 720p text; the black padding matters:
            # Vision silently drops a text line that touches the image border
            vf = (f"fps={args.fps},crop=iw:ih*{args.band}:0:ih*(1-{args.band}),scale=iw*{args.scale}:ih*{args.scale},"
                  f"pad=iw:ih+120:0:60:black")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-i", video, "-vf", vf, "-q:v", "3", f"{td}/f%06d.jpg"],
                           check=True)
            files = sorted(Path(td).glob("f*.jpg"))
            print(f"{vid}: {len(files)} frames at {args.fps} fps", flush=True)
            frames = []
            with open(frames_p.with_suffix(".part"), "w", encoding="utf-8") as f:
                for i, p in enumerate(files):
                    fr = {"t": round(i / args.fps, 2), "lines": ocr(p, langs=args.langs.split(","), lang_correct=args.lang_correct)}
                    frames.append(fr)
                    f.write(json.dumps(fr, ensure_ascii=False) + "\n")
                    if i % 1000 == 0 and i:
                        print(f"  {vid}: {i}/{len(files)} frames", flush=True)
        frames_p.with_suffix(".part").rename(frames_p)
        write_cues(build_cues(frames, args.fps, args.min_conf, args.center_tol, left_max=args.left_max, y_min=args.y_min), cues_p, vid)
    finally:
        lock.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--band", type=float, default=0.30, help="fraction of the frame height to keep (bottom)")
    ap.add_argument("--min_conf", type=float, default=0.5, help="per-line Vision confidence (0.3 / 0.5 / 1.0)")
    ap.add_argument("--center_tol", type=float, default=0.12, help="max |line centre - 0.5| (subtitles are centred)")
    ap.add_argument("--left_max", type=float, default=None,
                    help="left-anchored subtitles: keep lines whose left edge x <= this (overrides --center_tol)")
    ap.add_argument("--langs", default="zh-Hans,en-US", help="Vision recognition languages, comma separated")
    ap.add_argument("--scale", type=int, default=2, help="upscale factor before OCR (2 for 720p bars; 3 for small TV subtitles)")
    ap.add_argument("--lang_correct", action="store_true", help="let Vision apply its language model to the Chinese text")
    ap.add_argument("--y_min", type=float, default=0.0,
                    help="keep only lines whose top is below this normalised height of the padded band (drop captions above)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild cues from saved frames.jsonl, no OCR")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for v in args.videos:
        try:
            process(v, args.out, args)
        except Exception as e:  # noqa: BLE001
            print(f"{v}: ERROR {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
