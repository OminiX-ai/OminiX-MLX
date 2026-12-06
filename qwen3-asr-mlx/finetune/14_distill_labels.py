#!/usr/bin/env python3
"""Step 14 (box): context distillation labels for the real GOSIM talks.

The per-talk keyword prompt fixes ~70% of the base model's term errors but costs a system prompt at inference and
occasionally drops an English sentence. Distil it instead: transcribe every training segment with the base model
*and* the talk's keyword list, keep the prompted output only where it agrees with the unprompted output outside the
term spellings (so the label keeps the model's own filler/style and no prompt artefacts), and train the student
without any prompt. Where the prompted output is not trustworthy the previous merged label (labels_fixed) is used.

Keyword list per talk = name/tech terms of the *train* split of terms_judged.tsv that occur in that talk's merged
labels (never held-out terms, so the held-out recall stays an honest generalisation test), ≤ --max_kw by count.

  python 14_distill_labels.py --raw ~/data/gosim/full/labels_raw.jsonl --fixed ~/data/gosim/full/labels_fixed.jsonl \
      --splits ~/data/gosim_labels/sft --terms termdata/terms_judged.tsv --model ~/models/Qwen3-ASR-1.7B \
      --out ~/data/gosim_distill
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import norm_zh, read_jsonl, write_jsonl  # noqa: E402


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def cjk_only(s):
    return re.sub(r"[a-z0-9_]", "", s)


def latin_tokens(s):
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9.+#_-]*", s)]


def spacing_or_case_regression(base, h):
    """True when the Latin words of the prompted output are the same letters as the base's but split into more
    tokens or merely re-cased. Merges (Cross AI -> CrossAI, L M -> LM) are the fixes we want and pass; everything
    else with identical letters teaches the student nothing but inconsistency."""
    lb = re.findall(r"[A-Za-z][A-Za-z0-9.+#_-]*", base)
    lt = re.findall(r"[A-Za-z][A-Za-z0-9.+#_-]*", h)
    if lb == lt:
        return False
    if "".join(lb).lower() != "".join(lt).lower():
        return False                              # real content change: judged by the other filters
    return len(lt) >= len(lb)                     # split or case-only change


def count(term, text):
    if re.search(r"[A-Za-z]", term):
        return len(re.findall(r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])", text.lower()))
    return text.count(term)


def is_echo(text, ctx):
    def n(x):
        return "".join(c.lower() for c in x if c.isalnum())
    cn, o = n(ctx), n(text)
    if not cn or not o:
        return False
    if len(o) >= 8 and o in cn:
        return True
    items = [n(x) for x in re.split(r"[、,，;；\n]", text)]
    items = [x for x in items if x]
    return len(items) >= 3 and sum(x in cn for x in items) >= 0.7 * len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--fixed", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--terms", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio_root", default="", help="if set, rewrite the audio path prefix of --raw rows to this root")
    ap.add_argument("--max_kw", type=int, default=40)
    ap.add_argument("--min_cjk_cov", type=float, default=0.97, help="CJK agreement (LCS coverage) prompted vs unprompted")
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    split = {}
    for s in ("train", "dev", "test"):
        for r in read_jsonl(f"{args.splits}/{s}.jsonl"):
            split[r["talk"]] = s
    term_split = {}
    for line in list(open(args.terms, encoding="utf-8"))[1:]:
        f = line.rstrip("\n").split("\t")
        if len(f) >= 7 and f[1] in ("name", "tech"):
            term_split[f[0]] = f[6]
    train_terms = sorted((t for t, s in term_split.items() if s != "heldout"), key=len, reverse=True)

    raw = list(read_jsonl(args.raw))
    fixed = {r["audio"]: r for r in read_jsonl(args.fixed)}
    rows = [r for r in raw if split.get(r["talk"]) == "train"]
    if args.limit:
        rows = rows[: args.limit]
    if args.audio_root:
        for r in rows:
            r["audio"] = re.sub(r"^.*/segments/", args.audio_root.rstrip("/") + "/", r["audio"])
    rows = [r for r in rows if Path(r["audio"]).exists()]
    print(f"{len(rows)} train segments with audio, {sum(r['duration'] for r in rows) / 3600:.1f} h", flush=True)

    # per-talk keyword lists from the merged labels
    by_talk = defaultdict(Counter)
    for r in rows:
        for t in train_terms:
            c = count(t, r["text"])
            if c:
                by_talk[r["talk"]][t] += c
    ctx_of = {}
    for talk, cnt in by_talk.items():
        kws = [t for t, _ in cnt.most_common(args.max_kw)]
        ctx_of[talk] = ", ".join(kws)
    print(f"{len(ctx_of)} talks with keyword lists; median size "
          f"{sorted(len(v.split(', ')) for v in ctx_of.values())[len(ctx_of) // 2]}", flush=True)

    from qwen_asr import Qwen3ASRModel
    asr = Qwen3ASRModel.LLM(model=args.model, gpu_memory_utilization=args.gpu_mem,
                            max_inference_batch_size=args.batch, max_new_tokens=512)
    hyps = []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        res = asr.transcribe([r["audio"] for r in chunk], context=[ctx_of.get(r["talk"], "") for r in chunk],
                             language="Chinese")
        hyps += [o.text for o in res]
        if (i // args.batch) % 10 == 0:
            print(f"  {i + len(chunk)}/{len(rows)}", flush=True)

    stats = Counter()
    labelled = []
    with open(out / "distill_log.jsonl", "w", encoding="utf-8") as log:
        for r, h in zip(rows, hyps):
            base = r["qwen"]                       # unprompted base output from the original pass
            ctx = ctx_of.get(r["talk"], "")
            bn, _ = norm_zh(base)
            hn, _ = norm_zh(h)
            bc, hc = cjk_only(bn), cjk_only(hn)
            cov = lcs(bc, hc) / max(len(bc), 1) if bc else 1.0
            ratio = len(hn) / max(len(bn), 1)
            reason = ""
            if is_echo(h, ctx):
                reason = "echo"
            elif not (0.9 <= ratio <= 1.12):
                reason = "length"
            elif cov < args.min_cjk_cov:
                reason = "cjk_disagree"
            elif len(latin_tokens(h)) < len(latin_tokens(base)) and len(hc) > len(bc):
                reason = "latin_to_cjk"           # the prompt turned an English word into characters (Chat Law -> Chat洛)
            elif spacing_or_case_regression(base, h):
                reason = "split_or_case"          # ComfyUI -> comfy UI, Open Source -> open source: same letters, worse form
            if not reason:
                stats["prompted"] += 1
                text, src = h, "distill"
                if latin_tokens(h) != latin_tokens(base):
                    stats["prompted_changed_terms"] += 1
            elif r["audio"] in fixed:
                stats["fallback_fixed"] += 1
                text, src = fixed[r["audio"]]["text"], "merged"
            else:
                stats["dropped"] += 1
                log.write(json.dumps({"audio": r["audio"], "reason": reason, "base": base, "prompted": h}, ensure_ascii=False) + "\n")
                continue
            if reason:
                log.write(json.dumps({"audio": r["audio"], "reason": reason, "base": base, "prompted": h}, ensure_ascii=False) + "\n")
            labelled.append({"audio": r["audio"], "text": f"language Chinese<asr_text>{text}", "prompt": "",
                             "talk": r["talk"], "duration": r["duration"], "source": f"gosim_{src}"})
    write_jsonl(out / "train.jsonl", labelled)
    print(f"{len(labelled)} rows / {sum(r['duration'] for r in labelled) / 3600:.1f} h -> {out / 'train.jsonl'}; {dict(stats)}")


if __name__ == "__main__":
    main()
