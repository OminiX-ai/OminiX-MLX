#!/usr/bin/env python3
"""Step 6: post-review fixes to merged pseudo-labels (findings from reading the Qwen3.8 merge):

  1. The merge sometimes "cleans" speech despite instructions — drop rows where it removed >= N fillers
     (呃/嗯/啊…) relative to Qwen, so the training style stays verbatim.
  2. Title-contradicted term swaps: e.g. "ROS→Rust" applied inside a talk whose title says ROS 2.
     Revert the swap for talks whose title contains the original term.
  3. Explicit bad swaps seen in review (云→语音): revert to Qwen's wording.

  python 06_fix_labels.py --inp labels.jsonl --out labels_fixed.jsonl --yt_dir ~/data/gosim/yt
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import is_cjk_heavy, read_jsonl, talk_info, write_jsonl  # noqa: E402

FILLERS = re.compile(r"呃|嗯|啊|哎|呐")
STUTTER = re.compile(r"(..)\1")                       # doubled 2-char unit, e.g. 我们我们 / 实际上是实际上是
DIGIT = re.compile(r"[0-9]")
CN_NUM = re.compile(r"[零一二三四五六七八九十百千万亿点两]")
# (from, to) swaps the merge makes that must not happen when the talk title contains `from`
TITLE_GUARDED = [("ROS", "Rust"), ("Rust", "ROS"), ("iOS", "ROS"), ("Dora", "Dora-rs")]
# swaps judged wrong on review: always revert
ALWAYS_REVERT = [("云", "语音"), ("云端", "应该")]


def swapped(changes, a, b):
    return any(re.search(rf"{re.escape(a)}\s*→\s*{re.escape(b)}", c) for c in changes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yt_dir", required=True)
    ap.add_argument("--max_filler_drop", type=int, default=1,
                    help="drop rows where the merge removed >= this many fillers (run 3 showed the model learns the cleaning)")
    ap.add_argument("--keep_digit_intro", action="store_true", help="keep rows where the merge turned Chinese numerals into digits")
    ap.add_argument("--keep_stutter_removal", action="store_true", help="keep rows where the merge removed a repeated word")
    ap.add_argument("--keep_non_cjk", action="store_true", help="keep English-majority rows (otherwise dropped: they taught "
                    "'language Chinese' to truncate English in run 3)")
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    titles = {t: talk_info(Path(args.yt_dir) / f"{t}.wav")[0] for t in {r["talk"] for r in rows}}
    kept, reverted = [], 0
    dropped = {"fillers_removed": 0, "digits_introduced": 0, "stutter_removed": 0, "non_chinese": 0}
    for r in rows:
        ch = r.get("changes", [])
        q, t = r["qwen"], r["text"]
        if len(FILLERS.findall(q)) - len(FILLERS.findall(t)) >= args.max_filler_drop:
            dropped["fillers_removed"] += 1
            continue
        if not args.keep_digit_intro and len(DIGIT.findall(t)) > len(DIGIT.findall(q)) and CN_NUM.search(q):
            dropped["digits_introduced"] += 1
            continue
        if not args.keep_stutter_removal and len(STUTTER.findall(q)) - len(STUTTER.findall(t)) >= 1:
            dropped["stutter_removed"] += 1
            continue
        if not args.keep_non_cjk and not is_cjk_heavy(t):
            dropped["non_chinese"] += 1
            continue
        text = r["text"]
        for a, b in TITLE_GUARDED:
            if a.lower() in titles.get(r["talk"], "").lower() and swapped(ch, a, b) and b in text:
                text = text.replace(b, a)
                reverted += 1
        for a, b in ALWAYS_REVERT:
            if swapped(ch, a, b) and b in text and a in r["qwen"]:
                text = text.replace(b, a)
                reverted += 1
        if text != r["text"]:
            r["changes"] = ch + ["[06] reverted title-contradicted/bad swap"]
            r["text"] = text
        kept.append(r)
    write_jsonl(args.out, kept)
    print(f"{len(rows)} -> {len(kept)} rows; dropped {dropped}; reverted {reverted} swaps -> {args.out}")


if __name__ == "__main__":
    main()
