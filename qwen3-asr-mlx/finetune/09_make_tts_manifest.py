#!/usr/bin/env python3
"""Step 9 (term training): turn the clean synthetic sentences into a Qwen3-TTS batch manifest.

Each sentence gets a deterministic speaker (the 9 CustomVoice presets; Chinese-native voices weighted
higher than the Japanese/Korean ones, which read Chinese with an accent), a seed, the language tag and a
speed (85% at 1.0, 15% at 0.9 = natural slow speech via EOS steering; faster speech is added later by
resampling in 10_augment_tts.py). The manifest is shuffled so any prefix is a balanced sample of terms.
Synthesis itself is the Rust example `qwen3-tts-mlx/examples/batch_synthesize.rs` (one model load, resumable):

  python 09_make_tts_manifest.py --sentences ~/.OminiX/data/termsynth/sentences_clean.jsonl \
      --out ~/.OminiX/data/termsynth/manifest.jsonl
  target/release/examples/batch_synthesize -m ~/.OminiX/models/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit \
      --manifest ~/.OminiX/data/termsynth/manifest.jsonl -o ~/.OminiX/data/termsynth/wav24k \
      --log ~/.OminiX/data/termsynth/tts_log.jsonl [--shard 0 --shards 2]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl, write_jsonl  # noqa: E402

SPEAKERS = {"vivian": 1.0, "serena": 1.0, "uncle_fu": 1.0, "ryan": 1.0, "aiden": 1.0, "eric": 1.0, "dylan": 1.0,
            "ono_anna": 0.3, "sohee": 0.3}


def clean_text(t):
    t = re.sub(r"\s+", " ", t.replace("　", " ")).strip()
    t = t.strip("\"'“”‘’「」")
    if t and t[-1] not in "。！？!?.…":
        t += "。"
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slow_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--id_prefix", default="ts", help="use a different prefix for an extra batch (ids must not collide)")
    ap.add_argument("--spoken", default="", help="TSV term<TAB>spoken: pronunciation the TTS should read for a term")
    args = ap.parse_args()
    spoken_of = {}
    if args.spoken:
        for line in list(open(args.spoken, encoding="utf-8"))[1:]:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 2:
                spoken_of[f[0]] = f[1]
    rng = random.Random(args.seed)
    names, weights = zip(*SPEAKERS.items())
    rows = list(read_jsonl(args.sentences))
    rng.shuffle(rows)
    out, seen = [], set()
    for i, r in enumerate(rows):
        text = clean_text(r["text"])
        if len(text) < 4 or text in seen:
            continue
        seen.add(text)
        item = {"id": f"{args.id_prefix}{i:05d}", "text": text, "speaker": rng.choices(names, weights)[0],
                "language": "chinese", "seed": i + 1, "speed": 0.9 if rng.random() < args.slow_frac else 1.0,
                "term": r["term"], "cooccur": r.get("cooccur", [])}
        # a term whose spoken form differs from its written form (RISC-V is said "RISC five", X86 "X八六"):
        # TTS reads the spoken form, the ASR label keeps the written one
        # replace every term that has a spoken form (the row's own term and any co-occurring one), longest first
        forms = dict(spoken_of)
        if r.get("spoken"):
            forms[r["term"]] = r["spoken"]
        tts = text
        for t in sorted(forms, key=len, reverse=True):
            if t in tts:
                tts = tts.replace(t, forms[t])
        if tts != text:
            item["label"] = text
            item["text"] = tts
        out.append(item)
    write_jsonl(args.out, out)
    spk = Counter(o["speaker"] for o in out)
    chars = sum(len(o["text"]) for o in out)
    print(f"{len(out)} items ({len(rows) - len(out)} dropped), {len({o['term'] for o in out})} terms, "
          f"{chars} chars (~{chars / 4.2 / 3600:.1f} h at 4.2 char/s) -> {args.out}")
    print("speakers:", dict(spk.most_common()), " slow:", sum(o["speed"] < 1 for o in out))


if __name__ == "__main__":
    main()
