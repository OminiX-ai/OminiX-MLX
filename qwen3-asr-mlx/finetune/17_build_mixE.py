#!/usr/bin/env python3
"""Step 17 (box): mixE = mixA (the best recipe so far) + an extra batch of term-dense TTS rows for the terms the
mixA model was found to miss or confuse on real talks (RISC-V said "RISC five", eBPF, Cranelift, Wasmer, ...).
The extra rows are repeated --extra_repeat times so a 260-sentence batch carries weight comparable to the
12-sentences-per-term main batch. Audio paths are rewritten from the Mac layout to the box layout.

  python 17_build_mixE.py --mixA ~/data/termmix/mixA --extra ~/data/termsynth_extra/sft/train.jsonl --out ~/data/termmix/mixE
"""
import argparse
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixA", required=True)
    ap.add_argument("--extra", nargs="+", required=True, help="extra TTS sft jsonl file(s), Mac paths")
    ap.add_argument("--mac_prefix", default=os.path.expanduser("~/.OminiX/data/"))
    ap.add_argument("--box_prefix", default=os.path.expanduser("~/data/"))
    ap.add_argument("--extra_repeat", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    a = list(read_jsonl(f"{args.mixA}/train.jsonl"))
    extra = []
    for f in args.extra:
        for r in read_jsonl(f):
            audio = r["audio"].replace(args.mac_prefix, args.box_prefix.rstrip("/") + "/", 1)
            if not Path(audio).exists():
                continue
            extra.append({"audio": audio, "text": r["text"], "prompt": "", "talk": r.get("talk", ""),
                          "duration": r["duration"], "source": "tts_extra"})
    rows = a + extra * args.extra_repeat
    rng.shuffle(rows)
    out = Path(args.out)
    write_jsonl(out / "train.jsonl", rows)
    write_jsonl(out / "dev.jsonl", list(read_jsonl(f"{args.mixA}/dev.jsonl")))
    print(f"mixE: {len(rows)} rows / {sum(r['duration'] for r in rows) / 3600:.1f} h = mixA {len(a)} + extra {len(extra)} x{args.extra_repeat} "
          f"({sum(r['duration'] for r in extra) / 60:.1f} min of new TTS) -> {out}")


if __name__ == "__main__":
    main()
