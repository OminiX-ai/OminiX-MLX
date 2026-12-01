#!/usr/bin/env python3
"""Step 3: score every segment with the current model, drop misaligned ones, split by talk,
write Qwen3-ASR SFT JSONL — and, as a by-product, the *baseline* CER report (step 0 diagnostic).

  python 03_filter_split.py --segments ~/data/gosim/segments/segments.jsonl --out_dir ~/data/gosim/sft \
      --model ~/models/Qwen3-ASR-1.7B

Output JSONL rows follow Qwen's finetuning/README: {"audio", "text": "language Chinese<asr_text>…", "prompt"}.
`prompt` (system turn) carries context terms for a fraction of rows so the model also learns to use
a vocabulary list: fine (terms from this segment), talk-level (mostly distractors), or none.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, has_loop, is_cjk_heavy, latin_terms, read_jsonl, talk_title, write_jsonl  # noqa: E402


def transcribe_all(model, rows, language, gpu_mem, batch=128):
    from qwen_asr import Qwen3ASRModel
    asr = Qwen3ASRModel.LLM(model=model, gpu_memory_utilization=gpu_mem,
                            max_inference_batch_size=batch, max_new_tokens=512)
    hyps = []
    for i in range(0, len(rows), batch):
        res = asr.transcribe([r["audio"] for r in rows[i:i + batch]], language=language)
        hyps += [r.text for r in res]
        print(f"  scored {min(i + batch, len(rows))}/{len(rows)}", flush=True)
    return hyps


def context_prompt(kind, seg_terms, talk_terms, title):
    if kind == "none" or not (seg_terms or talk_terms or title):
        return ""
    terms = seg_terms if kind == "fine" else talk_terms
    head = f"这是技术演讲《{title}》的录音。" if title else "这是一段技术演讲录音。"
    return head + ("可能出现的专有名词：" + "、".join(terms[:25]) + "。" if terms else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--max_cer", type=float, default=0.5, help="drop segments above this (misalignment)")
    ap.add_argument("--max_sec", type=float, default=40.0)
    ap.add_argument("--max_new_chars", type=int, default=3,
                    help="drop pseudo-labelled rows whose merge added more CJK chars than this (hallucination guard)")
    ap.add_argument("--test_frac", type=float, default=0.10, help="fraction of TALKS held out for test")
    ap.add_argument("--dev_frac", type=float, default=0.05)
    ap.add_argument("--context_mix", default="fine:0.4,talk:0.3,none:0.3")
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yt_dir", default="", help="dir with <talk>.info.json (titles for the report/context)")
    args = ap.parse_args()
    random.seed(args.seed)

    rows = [r for r in read_jsonl(args.segments) if r["duration"] <= args.max_sec and r["text"].strip()]
    n0 = len(rows)
    rows = [r for r in rows if r.get("new_chars", 0) <= args.max_new_chars]
    print(f"{len(rows)} segments to score ({n0 - len(rows)} dropped for >{args.max_new_chars} invented chars)")
    hyps = transcribe_all(args.model, rows, args.language, args.gpu_mem)
    for r, h in zip(rows, hyps):
        r["hyp"] = h
        r["cer"] = cer(r["text"], h)
        r["loop"] = has_loop(h)

    # ---- baseline report (this is the step-0 diagnostic) ----
    by_talk = defaultdict(list)
    for r in rows:
        by_talk[r["talk"]].append(r)
    scored = [r for r in rows if r["cer"] is not None]
    report = {
        "segments": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
        "baseline_cer_all": round(sum(r["cer"] for r in scored) / max(1, len(scored)), 4),
        "loop_rate": round(sum(r["loop"] for r in rows) / max(1, len(rows)), 4),
        "dropped_as_misaligned(cer>%.2f)" % args.max_cer: sum(1 for r in scored if r["cer"] > args.max_cer),
        "per_talk": {t: {"segments": len(rs), "minutes": round(sum(r["duration"] for r in rs) / 60, 1),
                         "cer": round(sum(r["cer"] for r in rs if r["cer"] is not None) / max(1, len(rs)), 4),
                         "title": talk_title(Path(args.yt_dir or Path(rs[0]["audio"]).parent.parent.parent / "yt") / f"{t}.wav")}
                     for t, rs in sorted(by_talk.items())},
    }
    kept = [r for r in scored if r["cer"] <= args.max_cer]
    report["baseline_cer_kept"] = round(sum(r["cer"] for r in kept) / max(1, len(kept)), 4)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_jsonl(out / "scored_segments.jsonl", rows)
    print(f"baseline CER {report['baseline_cer_all']:.2%} (kept {report['baseline_cer_kept']:.2%}), "
          f"loops {report['loop_rate']:.2%}, dropped {report['dropped_as_misaligned(cer>%.2f)' % args.max_cer]}")

    # ---- split by talk (speaker), never by segment ----
    talks = sorted(by_talk)
    random.shuffle(talks)
    n_test, n_dev = max(1, int(len(talks) * args.test_frac)), max(1, int(len(talks) * args.dev_frac))
    split = {t: "test" for t in talks[:n_test]}
    split.update({t: "dev" for t in talks[n_test:n_test + n_dev]})
    mix = [(k, float(v)) for k, v in (kv.split(":") for kv in args.context_mix.split(","))]
    talk_terms = {t: latin_terms(" ".join(r["text"] for r in rs)) for t, rs in by_talk.items()}
    titles = {t: report["per_talk"][t]["title"] for t in by_talk}

    sets = defaultdict(list)
    for r in kept:
        s = split.get(r["talk"], "train")
        kind = random.choices([k for k, _ in mix], [w for _, w in mix])[0] if s == "train" else "none"
        # talks LID'd as Chinese still contain English Q&A/passages: label the prefix per segment
        seg_lang = args.language if is_cjk_heavy(r["text"]) else "English"
        sets[s].append({"audio": r["audio"],
                        "text": f"language {seg_lang}<asr_text>{r['text']}",
                        "prompt": context_prompt(kind, latin_terms(r["text"]), talk_terms[r["talk"]], titles[r["talk"]]),
                        "talk": r["talk"], "duration": r["duration"], "ref": r["text"]})
    for s, rs in sets.items():
        write_jsonl(out / f"{s}.jsonl", rs)
        print(f"{s:5s}: {len(rs):6d} segments, {sum(r['duration'] for r in rs)/3600:.1f} h, "
              f"{len(set(r['talk'] for r in rs))} talks")


if __name__ == "__main__":
    main()
