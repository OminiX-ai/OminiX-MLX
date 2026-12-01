#!/usr/bin/env python3
"""Evaluate one or more Qwen3-ASR checkpoints on a held-out JSONL (from step 3): CER, loop rate,
optionally with the context prompt, per talk.

  python eval_cer.py --test ~/data/gosim/sft/test.jsonl --models ~/models/Qwen3-ASR-1.7B ~/runs/sft1/checkpoint-600
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, has_loop, read_jsonl  # noqa: E402


def run(model, rows, language, use_context, gpu_mem, batch=128):
    from qwen_asr import Qwen3ASRModel
    asr = Qwen3ASRModel.LLM(model=model, gpu_memory_utilization=gpu_mem,
                            max_inference_batch_size=batch, max_new_tokens=512)
    hyps = []
    for i in range(0, len(rows), batch):
        b = rows[i:i + batch]
        res = asr.transcribe([r["audio"] for r in b],
                             context=[r.get("prompt", "") if use_context else "" for r in b],
                             language=language)
        hyps += [r.text for r in res]
    return hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--context", action="store_true", help="pass each row's prompt as context")
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="", help="write per-segment ref/hyp/cer rows here (jsonl, one block per model)")
    args = ap.parse_args()

    rows = read_jsonl(args.test)
    if args.limit:
        rows = rows[: args.limit]
    refs = [r.get("ref") or r["text"].split("<asr_text>", 1)[-1] for r in rows]
    print(f"{len(rows)} segments, {sum(r['duration'] for r in rows)/3600:.2f} h, "
          f"{len(set(r['talk'] for r in rows))} talks\n")
    print(f"{'model':48s} {'CER':>7s} {'loops':>6s} {'segs':>6s}")
    for m in args.models:
        hyps = run(m, rows, args.language, args.context, args.gpu_mem)
        cers = [cer(r, h) for r, h in zip(refs, hyps)]
        valid = [c for c in cers if c is not None]
        loops = sum(has_loop(h) for h in hyps)
        print(f"{Path(m).name[:48]:48s} {sum(valid)/len(valid):7.2%} {loops/len(hyps):6.2%} {len(hyps):6d}")
        by_talk = defaultdict(list)
        for r, c in zip(rows, cers):
            if c is not None:
                by_talk[r["talk"]].append(c)
        worst = sorted(by_talk.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))[:5]
        print("   worst talks:", ", ".join(f"{t}={sum(c)/len(c):.1%}" for t, c in worst))
        if args.dump:
            import json
            with open(args.dump, "a") as f:
                for r, ref, h, c in zip(rows, refs, hyps, cers):
                    f.write(json.dumps({"model": Path(m).name, "audio": r["audio"], "talk": r["talk"], "ref": ref,
                                        "hyp": h, "cer": c, "duration": r["duration"], "conf": r.get("conf"),
                                        "n_cues": r.get("n_cues")}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
