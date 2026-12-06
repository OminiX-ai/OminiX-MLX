#!/usr/bin/env python3
"""Step 15 (box): assemble mixC = distilled real GOSIM (14_distill_labels) + the verified TTS rows + ASCEND train,
with the same dev set as mixA. Real speech dominates on purpose (anti-drift); --gosim_hours caps it if needed.

  python 15_build_mixC.py --distill ~/data/gosim_distill/train.jsonl --mixA ~/data/termmix/mixA --out ~/data/termmix/mixC
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill", required=True)
    ap.add_argument("--mixA", required=True, help="mixA dir: its verified TTS + ASCEND rows and dev set are reused")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gosim_hours", type=float, default=0, help="cap on distilled GOSIM hours (0 = all)")
    ap.add_argument("--tts_repeat", type=int, default=1, help="repeat the term-dense TTS rows this many times")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    a = list(read_jsonl(f"{args.mixA}/train.jsonl"))
    synth = [r for r in a if r["source"] == "ascend"] + [r for r in a if r["source"] == "tts"] * args.tts_repeat
    g = list(read_jsonl(args.distill))
    rng.shuffle(g)
    if args.gosim_hours:
        keep, h = [], 0.0
        for r in g:
            if h >= args.gosim_hours:
                break
            keep.append(r); h += r["duration"] / 3600
        g = keep
    rows = synth + g
    rng.shuffle(rows)
    out = Path(args.out)
    write_jsonl(out / "train.jsonl", rows)
    write_jsonl(out / "dev.jsonl", list(read_jsonl(f"{args.mixA}/dev.jsonl")))
    def h(rs):
        return sum(r["duration"] for r in rs) / 3600
    print(f"mixC: {len(rows)} rows / {h(rows):.1f} h = gosim {len(g)} rows {h(g):.1f} h + tts/ascend {len(synth)} rows {h(synth):.1f} h -> {out}")


if __name__ == "__main__":
    main()
