#!/usr/bin/env python3
"""Step 11 (term training): assemble the SFT mixes from the three sources, with audio paths rewritten
for the training box.

  mixA = TTS term sentences (augmented) + ASCEND zh/mixed + real GOSIM replay (train talks only)
  mixB = TTS term sentences (augmented) + ASCEND zh/mixed            (ablation: is replay needed?)
  dev  = shared small dev set (TTS dev + ASCEND validation sample + GOSIM dev-talk clips)

Only GOSIM rows whose audio actually exists locally are used (the training box that held the full set
was deleted; the Mac kept 39 train talks). Test talks are never included.

  python 11_build_mix.py --out ~/.OminiX/data/termmix
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl, write_jsonl  # noqa: E402

H = os.path.expanduser("~")
BOX = os.environ.get("BOX_HOME", "/home/octos-one")  # home directory on the training box
# local path prefix -> box path prefix
MAP = [
    (f"{H}/.OminiX/data/gosim_full/", f"{BOX}/data/gosim/full/"),
    (f"{H}/.OminiX/data/ascend_sft/", f"{BOX}/data/ascend_sft/"),
    (f"{H}/.OminiX/data/termsynth/sft/", f"{BOX}/data/termsynth/sft/"),
]


def to_box(p):
    for a, b in MAP:
        if p.startswith(a):
            return b + p[len(a):]
    return p


def to_local(p):
    for a, b in MAP:
        if p.startswith(b):
            return a + p[len(b):]
    return p


def keep_fields(r, source):
    return {"audio": to_box(r["audio"]), "text": r["text"], "prompt": "", "talk": r.get("talk", ""),
            "duration": r.get("duration", 0), "source": source}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", default=f"{H}/.OminiX/data/termsynth/sft")
    ap.add_argument("--ascend", default=f"{H}/.OminiX/data/ascend_sft")
    ap.add_argument("--gosim", default=f"{H}/.OminiX/data/gosim_labels/sft")
    ap.add_argument("--out", default=f"{H}/.OminiX/data/termmix")
    ap.add_argument("--dev_ascend", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    tts = [keep_fields(r, "tts") for r in read_jsonl(f"{args.tts}/train.jsonl")]
    tts_dev = [keep_fields(r, "tts") for r in read_jsonl(f"{args.tts}/dev.jsonl")]
    asc = [keep_fields(r, "ascend") for r in read_jsonl(f"{args.ascend}/train.jsonl")]
    asc_dev = [keep_fields(r, "ascend") for r in read_jsonl(f"{args.ascend}/validation.jsonl")]
    rng.shuffle(asc_dev)
    asc_dev = asc_dev[: args.dev_ascend]

    def present(rows):
        return [r for r in rows if os.path.exists(to_local(r["audio"]))]
    g_all = list(read_jsonl(f"{args.gosim}/train.jsonl"))
    g = [keep_fields(r, "gosim") for r in present(g_all)]
    g_dev = [keep_fields(r, "gosim") for r in present(list(read_jsonl(f"{args.gosim}/dev.jsonl")))]
    test_talks = {r["talk"] for r in read_jsonl(f"{args.gosim}/test.jsonl")}
    assert not ({r["talk"] for r in g} & test_talks), "test talk leaked into replay"

    for name, rows in {"tts": tts, "ascend": asc, "gosim": g}.items():
        print(f"{name:7s} {len(rows):6d} rows {sum(r['duration'] for r in rows) / 3600:6.2f} h")
    print(f"gosim replay uses {len(g)}/{len(g_all)} train rows (audio present locally)")

    out = Path(args.out)
    dev = tts_dev + asc_dev + g_dev
    for name, rows in {"mixA": tts + asc + g, "mixB": tts + asc}.items():
        rng.shuffle(rows)
        write_jsonl(out / name / "train.jsonl", rows)
        write_jsonl(out / name / "dev.jsonl", dev)
        print(f"{name}: train {len(rows)} rows / {sum(r['duration'] for r in rows) / 3600:.2f} h, dev {len(dev)} -> {out / name}")
    # upload list: every local audio file the mixes reference
    files = sorted({to_local(r["audio"]) for r in tts + tts_dev + asc + asc_dev + g + g_dev})
    with open(out / "audio_files.txt", "w") as f:
        f.write("\n".join(files) + "\n")
    print(f"{len(files)} audio files referenced -> {out / 'audio_files.txt'}")


if __name__ == "__main__":
    main()
