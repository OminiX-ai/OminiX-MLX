#!/usr/bin/env python3
"""Evaluate Qwen3-ASR checkpoints on public human-labelled Chinese test sets (HF parquet with
embedded audio): KeSpeech test (accented Mandarin, per-dialect CER) and AISHELL-1 test.

  python eval_bench.py --bench kespeech --data ~/data/bench/KeSpeech/data --models ~/models/Qwen3-ASR-1.7B ~/runs/sft1/checkpoint-XXX
  python eval_bench.py --bench aishell1 --data ~/data/bench/aishell1_test/data --models ...
"""
import argparse
import glob
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import SR, cer, has_loop, mer  # noqa: E402

SCHEMAS = {  # bench -> (audio column, text column, group column or None)
    "kespeech": ("audio", "Text", "Dialect"),
    "aishell1": ("context", "answer", None),
    "ascend": ("audio", "transcription", "language"),   # CAiRE/ASCEND, Mandarin-English code-switching; use --metric mer
}


def load_rows(bench, data_dir, limit=0, split_glob="*.parquet"):
    import pyarrow.parquet as pq
    import soundfile as sf
    acol, tcol, gcol = SCHEMAS[bench]
    rows = []
    for f in sorted(glob.glob(str(Path(data_dir) / split_glob))):
        cols = [acol, tcol] + ([gcol] if gcol else [])
        for batch in pq.ParquetFile(f).iter_batches(batch_size=512, columns=cols):
            for r in batch.to_pylist():
                a, sr = sf.read(io.BytesIO(r[acol]["bytes"]), dtype="float32", always_2d=False)
                if a.ndim > 1:
                    a = a.mean(axis=1)
                if sr != SR:
                    import librosa
                    a = librosa.resample(a, orig_sr=sr, target_sr=SR)
                rows.append({"audio": a.astype(np.float32), "text": r[tcol], "group": r[gcol] if gcol else "all"})
                if limit and len(rows) >= limit:
                    return rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=SCHEMAS, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--language", default="Chinese", help="'auto' = let the model identify the language per utterance")
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--metric", choices=["cer", "mer"], default="cer", help="mer = CJK chars + English words as units")
    ap.add_argument("--split_glob", default="*.parquet", help="e.g. 'test-*.parquet' to pick one split")
    ap.add_argument("--digit_free", action="store_true",
                    help="score only utterances whose reference has no number: a model that writes 2014年/48%% is "
                         "charged ~2x CER on AISHELL/KeSpeech (refs spell 二零一四年/百分之四十八) although it hears fine")
    args = ap.parse_args()
    score = mer if args.metric == "mer" else cer

    t = time.time()
    rows = load_rows(args.bench, args.data, args.limit, args.split_glob)
    if args.digit_free:
        import re
        n0 = len(rows)
        rows = [r for r in rows if not re.search(r"[0-9零一二三四五六七八九十百千万亿两点]", r["text"])]
        print(f"digit-free: {len(rows)}/{n0} utterances kept")
    hours = sum(len(r["audio"]) for r in rows) / SR / 3600
    print(f"{args.bench}: {len(rows)} utterances, {hours:.1f} h (loaded in {time.time()-t:.0f}s)\n")
    from qwen_asr import Qwen3ASRModel
    results = {}
    for m in args.models:
        asr = Qwen3ASRModel.LLM(model=m, gpu_memory_utilization=args.gpu_mem,
                                max_inference_batch_size=args.batch, max_new_tokens=256)
        t = time.time()
        hyps = []
        for i in range(0, len(rows), args.batch):
            res = asr.transcribe([(r["audio"], SR) for r in rows[i:i + args.batch]],
                                 language=None if args.language == "auto" else args.language)
            hyps += [o.text for o in res]
        del asr
        by = defaultdict(list)
        cers = []
        for r, h in zip(rows, hyps):
            c = score(r["text"], h)
            if c is not None:
                cers.append(c)
                by[r["group"]].append(c)
        name = Path(m).name
        results[name] = {"cer": sum(cers) / len(cers), "loops": sum(has_loop(h) for h in hyps) / len(hyps),
                         "by_group": {g: sum(v) / len(v) for g, v in sorted(by.items())}, "n": len(cers)}
        print(f"{name:45s} {args.metric.upper()} {results[name]['cer']:.2%}  loops {results[name]['loops']:.2%}  "
              f"({hours*3600/(time.time()-t):.0f}x realtime)")
        if args.out_dir:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(args.out_dir) / f"{args.bench}_{name}.jsonl", "w", encoding="utf-8") as f:
                for r, h in zip(rows, hyps):
                    f.write(json.dumps({"ref": r["text"], "hyp": h, "group": r["group"]}, ensure_ascii=False) + "\n")
    if len(results) > 1 or next(iter(results.values()))["by_group"].keys() != {"all"}:
        groups = sorted({g for v in results.values() for g in v["by_group"]})
        print(f"\n{'group':16s}" + "".join(f"{n[:22]:>24s}" for n in results))
        for g in groups:
            print(f"{g:16s}" + "".join(f"{v['by_group'].get(g, float('nan')):24.2%}" for v in results.values()))


if __name__ == "__main__":
    main()
