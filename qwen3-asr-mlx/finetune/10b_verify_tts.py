#!/usr/bin/env python3
"""Step 10b (term training, on the GPU box): round-trip check of the synthetic speech with base Qwen3-ASR.

TTS can truncate endings, stall, or garble a sentence; training on such audio with the full text as the label
teaches the ASR to invent words. Each TTS row is transcribed by the base model and dropped when
  - the ending is missing (last 2 chars of the reference not found near the end of the hypothesis), or
  - more than --max_cer of the reference's Chinese characters are missing from the hypothesis (Latin text and
    insertions are ignored: the terms are exactly what the base model gets wrong and what training should fix).
Rows from other sources pass through untouched.

  python 10b_verify_tts.py --mixes ~/data/termmix/mix{A,B}/{train,dev}.jsonl --terms_from ~/data/termsynth/sft/train.jsonl,~/data/termsynth/sft/dev.jsonl \
      --clean_dir ~/data/termsynth/sft/wav_clean --model ~/models/Qwen3-ASR-1.7B --out_dir ~/logs/tts_verify
  (rewrites the mix files in place after backing them up to *.unverified.jsonl)
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, read_jsonl, write_jsonl  # noqa: E402


def norm(t):
    return re.sub(r"[^\w]", "", t.lower())


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def strip_prefix(t):
    return t.split("<asr_text>", 1)[1] if "<asr_text>" in t else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixes", nargs="+", required=True, help="train/dev jsonl files to filter (same TTS rows)")
    ap.add_argument("--terms_from", required=True, help="TTS sft train+dev jsonl with the 'term' field (local copy)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--clean_dir", required=True, help="dir with the un-augmented 16 kHz copies (same file names)")
    ap.add_argument("--max_cer", type=float, default=0.10)
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--reuse", action="store_true", help="reuse hyps from out_dir/verify.jsonl instead of re-transcribing")
    args = ap.parse_args()

    term_of = {}
    for f in args.terms_from.split(","):
        for r in read_jsonl(f):
            term_of[Path(r["audio"]).name] = (r.get("term", ""), r.get("cooccur", []))
    clean_dir = Path(args.clean_dir)
    tts = {}
    for f in args.mixes:
        for r in read_jsonl(f):
            if r.get("source") == "tts":
                tts[r["audio"]] = strip_prefix(r["text"])
    paths = sorted(tts)
    print(f"{len(paths)} TTS clips to verify")
    prev = Path(args.out_dir) / "verify.jsonl"
    if args.reuse and prev.exists():
        old = {r["audio"]: r["hyp"] for r in read_jsonl(prev)}
        hyps = [old[p] for p in paths]
    else:
        from qwen_asr import Qwen3ASRModel
        asr = Qwen3ASRModel.LLM(model=args.model, gpu_memory_utilization=args.gpu_mem,
                                max_inference_batch_size=args.batch, max_new_tokens=256)
        hyps = []
        for i in range(0, len(paths), args.batch):
            hyps += [o.text for o in asr.transcribe([str(clean_dir / Path(p).name) for p in paths[i:i + args.batch]],
                                                    language="Chinese")]
    bad, reasons = set(), {"ending": 0, "cer": 0}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "verify.jsonl", "w", encoding="utf-8") as f:
        for p, h in zip(paths, hyps):
            ref = tts[p]
            term, co = term_of.get(Path(p).name, ("", []))
            # Chinese-character coverage: share of the reference's CJK chars that the hypothesis reproduces in
            # order (LCS). Latin text (the terms, which the base model is expected to get wrong, often as made-up
            # characters) and insertions (fillers the TTS adds) cost nothing; truncated / garbled audio loses coverage.
            rn, hn = norm(ref), norm(h)
            rt = rn
            for t in sorted([term] + list(co), key=len, reverse=True):   # Chinese terms (具身智能) are exempt too
                if norm(t):
                    rt = rt.replace(norm(t), "")
            rc = re.sub(r"[a-z0-9_]", "", rt)
            c = 1.0 - lcs(rc, hn) / len(rc) if rc else 0.0
            hc = re.sub(r"[a-z0-9_]", "", hn)
            ending_ok = len(rc) < 2 or rc[-2:] in hc[-8:]
            reason = "" if ending_ok else "ending"
            if not reason and c > args.max_cer:
                reason = "cer"
            if reason:
                bad.add(p)
                reasons[reason] += 1
            f.write(json.dumps({"audio": p, "ref": ref, "hyp": h, "miss_cjk": round(c, 4), "drop": reason},
                               ensure_ascii=False) + "\n")
    print(f"dropping {len(bad)}/{len(paths)} TTS clips: {reasons}")
    for f in args.mixes:
        rows = list(read_jsonl(f))
        bk = f.replace(".jsonl", ".unverified.jsonl")
        if not Path(bk).exists():
            shutil.copy(f, bk)
        keep = [r for r in rows if r["audio"] not in bad]
        write_jsonl(f, keep)
        print(f"{f}: {len(rows)} -> {len(keep)} rows")


if __name__ == "__main__":
    main()
