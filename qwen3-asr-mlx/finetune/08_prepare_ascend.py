#!/usr/bin/env python3
"""Step 8 (term training): convert CAiRE/ASCEND (HF parquet, human-labelled Mandarin-English
code-switching) into our SFT layout: 16 kHz mono wavs + JSONL rows in Qwen's finetuning format.

Only 'zh' and 'mixed' utterances are used, all labelled `language Chinese` — pure-English rows are
skipped (run 3 showed `language English` labels teach the model to truncate English under a forced
Chinese prompt). The test split is never converted here: it stays a benchmark (eval_bench --bench ascend).

  python 08_prepare_ascend.py --data ~/data/bench/ASCEND/main --out ~/data/ascend_sft
"""
import argparse
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import SR, write_jsonl, write_wav  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,validation")
    ap.add_argument("--min_sec", type=float, default=1.0)
    args = ap.parse_args()
    import pyarrow.parquet as pq
    import soundfile as sf
    out = Path(args.out)
    for split in args.splits.split(","):
        rows, skipped = [], {"en": 0, "short": 0}
        for f in sorted(glob.glob(str(Path(args.data) / f"{split}-*.parquet"))):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["id", "audio", "transcription", "language", "duration", "original_speaker_id", "session_id"]):
                for r in batch.to_pylist():
                    if r["language"] == "en":
                        skipped["en"] += 1
                        continue
                    if r["duration"] < args.min_sec or not r["transcription"].strip():
                        skipped["short"] += 1
                        continue
                    a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
                    if a.ndim > 1:
                        a = a.mean(axis=1)
                    if sr != SR:
                        import librosa
                        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
                    p = out / split / f"{r['id']}.wav"
                    write_wav(p, a.astype(np.float32))
                    rows.append({"audio": str(p), "text": f"language Chinese<asr_text>{r['transcription'].strip()}", "prompt": "",
                                 "talk": f"ascend_{r['original_speaker_id']}", "duration": round(len(a) / SR, 3),
                                 "ref": r["transcription"].strip(), "language": r["language"], "source": "ascend"})
        write_jsonl(out / f"{split}.jsonl", rows)
        print(f"{split}: {len(rows)} rows, {sum(r['duration'] for r in rows)/3600:.2f} h (skipped {skipped}) -> {out / f'{split}.jsonl'}")


if __name__ == "__main__":
    main()
