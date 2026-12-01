#!/usr/bin/env python3
"""Step 1: rough 30-s-chunk transcripts of every talk with the *current* Qwen3-ASR.

Two uses: (a) language ID per talk, (b) time anchors for aligning plain-text
transcripts in step 2 (not needed when transcripts are .srt/.vtt).

  python 01_rough_transcribe.py --audio_dir ~/data/gosim/yt --out_dir ~/data/gosim/rough \
      --model ~/models/Qwen3-ASR-1.7B
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import SR, chunk_audio, load_wav  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--chunk_sec", type=float, default=30.0)
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0, help="only first N talks (smoke test)")
    args = ap.parse_args()

    from qwen_asr import Qwen3ASRModel
    asr = Qwen3ASRModel.LLM(model=args.model, gpu_memory_utilization=args.gpu_mem,
                            max_inference_batch_size=128, max_new_tokens=512)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wavs = sorted(Path(args.audio_dir).glob("*.wav"))
    if args.limit:
        wavs = wavs[: args.limit]
    t_all, audio_s = time.time(), 0.0
    for i, w in enumerate(wavs, 1):
        dst = out / (w.stem + ".json")
        if dst.exists():
            continue
        a = load_wav(w)
        chunks = chunk_audio(a, args.chunk_sec)
        if not chunks:
            continue
        payload = [(c, SR) for _, c in chunks]
        # language ID on up to 4 chunks spread over the talk, then forced Chinese pass
        probe_idx = sorted(set(int(k * (len(payload) - 1) / 3) for k in range(4)))
        probe = asr.transcribe([payload[k] for k in probe_idx], language=None)
        langs = Counter((r.language or "unknown") for r in probe)
        lid = langs.most_common(1)[0][0]
        res = asr.transcribe(payload, language=lid if lid != "unknown" else "Chinese")
        rec = {
            "id": w.stem, "audio": str(w), "duration": len(a) / SR, "lid": lid, "lid_votes": dict(langs),
            "chunks": [{"start": s, "end": s + len(c) / SR, "text": r.text}
                       for (s, c), r in zip(chunks, res)],
        }
        dst.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        audio_s += rec["duration"]
        el = time.time() - t_all
        print(f"[{i}/{len(wavs)}] {w.stem} {rec['duration']/60:.0f} min lid={lid} "
              f"({audio_s/el:.0f}x realtime so far)", flush=True)


if __name__ == "__main__":
    main()
