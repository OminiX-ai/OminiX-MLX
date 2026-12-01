#!/usr/bin/env python3
"""Mac side: score MLX (8-bit) Qwen3-ASR models on the held-out GOSIM test split copied from the box,
so the number we ship (quantized, on Apple Silicon) is measured, not assumed.

  python eval_mac.py --test ~/.OminiX/data/gosim_test/test.jsonl --audio_root ~/.OminiX/data/gosim_test/segments \
      --models ~/.OminiX/models/qwen3-asr-1.7b ~/.OminiX/models/qwen3-asr-1.7b-gosim-8bit [--limit 300]
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, collapse_repeats, has_loop, read_jsonl  # noqa: E402

BOX_PREFIX = "/home/octos-one/data/gosim/full/segments/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--audio_root", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--collapse", action="store_true", help="collapse degenerate repetition loops before scoring")
    ap.add_argument("--rep_penalty", type=float, default=0.0, help="mlx-audio repetition_penalty (0 = off)")
    ap.add_argument("--dump", default="", help="write ref/hyp per segment (jsonl)")
    args = ap.parse_args()

    rows = read_jsonl(args.test)
    if args.limit:
        rows = rows[: args.limit]
    for r in rows:
        r["local"] = str(Path(args.audio_root) / r["audio"].replace(BOX_PREFIX, ""))
        r["refx"] = r.get("ref") or r["text"].split("<asr_text>", 1)[-1]
        r["lang"] = r["text"].split("<asr_text>", 1)[0].replace("language ", "").strip() or "Chinese"
    missing = [r for r in rows if not Path(r["local"]).exists()]
    if missing:
        print(f"warning: {len(missing)} audio files missing locally (copy still running?)")
        rows = [r for r in rows if Path(r["local"]).exists()]
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"{len(rows)} segments, {hours:.1f} h, {len({r['talk'] for r in rows})} talks\n")
    from mlx_audio.stt import load
    print(f"{'model':46s} {'CER':>7s} {'loops':>6s} {'speed':>8s}")
    for m in args.models:
        model = load(m)
        t = time.time()
        cers, loops, by_talk = [], 0, defaultdict(list)
        for r in rows:
            hyp = model.generate(r["local"], language=r["lang"], max_tokens=512,
                                 repetition_penalty=args.rep_penalty or None).text
            if args.collapse:
                hyp = collapse_repeats(hyp)
            if args.dump:
                import json
                with open(args.dump, "a") as f:
                    f.write(json.dumps({"model": Path(m).name, "audio": r["local"], "ref": r["refx"], "hyp": hyp}, ensure_ascii=False) + "\n")
            c = cer(r["refx"], hyp)
            loops += has_loop(hyp)
            if c is not None:
                cers.append(c)
                by_talk[r["talk"]].append(c)
        el = time.time() - t
        print(f"{Path(m).name[:46]:46s} {sum(cers)/len(cers):7.2%} {loops/len(rows):6.2%} {hours*3600/el:7.0f}x")
        worst = sorted(by_talk.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))[:3]
        print("   worst talks:", ", ".join(f"{k}={sum(v)/len(v):.1%}" for k, v in worst))


if __name__ == "__main__":
    main()
