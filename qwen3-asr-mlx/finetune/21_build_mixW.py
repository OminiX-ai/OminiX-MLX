#!/usr/bin/env python3
"""Step 21 (box): mixW = Wenzhou-dialect subtitle segments (20_cues_to_segments.py, uploaded to ~/data/wz_sft) +
the mixA replay (GOSIM real speech, term TTS, ASCEND) so Mandarin and the term training are not forgotten while
the audio encoder is unfrozen for the new dialect. Audio paths are rewritten from the Mac layout to the box layout.

  python 21_build_mixW.py --wz ~/data/wz_sft --mixA ~/data/termmix/mixA --out ~/data/termmix/mixW [--wz_repeat 1] [--replay_hours 40]
"""
import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wz", required=True)
    ap.add_argument("--mixA", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mac_prefix", default=os.path.expanduser("~/.OminiX/data/"))
    ap.add_argument("--box_prefix", default=os.path.expanduser("~/data/"))
    ap.add_argument("--wz_repeat", type=int, default=1)
    ap.add_argument("--replay_hours", type=float, default=0, help="subsample mixA to this many hours (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    def fix(r):
        r = dict(r)
        r["audio"] = r["audio"].replace(args.mac_prefix, args.box_prefix.rstrip("/") + "/", 1)
        return r

    wz_train = [fix(r) for r in read_jsonl(f"{args.wz}/train.jsonl")]
    wz_dev = [fix(r) for r in read_jsonl(f"{args.wz}/dev.jsonl")]
    missing = [r for r in wz_train if not Path(r["audio"]).exists()]
    if missing:
        print(f"WARNING: {len(missing)} Wenzhou rows have no audio on the box (e.g. {missing[0]['audio']}); dropped")
        wz_train = [r for r in wz_train if Path(r["audio"]).exists()]
    replay = list(read_jsonl(f"{args.mixA}/train.jsonl"))
    if args.replay_hours:
        rng.shuffle(replay)
        acc, keep = 0.0, []
        for r in replay:
            if acc >= args.replay_hours * 3600:
                break
            keep.append(r)
            acc += r["duration"]
        replay = keep
    rows = replay + wz_train * args.wz_repeat
    rng.shuffle(rows)
    out = Path(args.out)
    write_jsonl(out / "train.jsonl", rows)
    dev = list(read_jsonl(f"{args.mixA}/dev.jsonl")) + wz_dev
    write_jsonl(out / "dev.jsonl", dev)
    h = lambda rs: sum(r["duration"] for r in rs) / 3600
    print(f"mixW: {len(rows)} rows / {h(rows):.1f} h = replay {len(replay)} ({h(replay):.1f} h) + Wenzhou {len(wz_train)} "
          f"({h(wz_train):.1f} h) x{args.wz_repeat}; dev {len(dev)} rows -> {out}")


if __name__ == "__main__":
    main()
