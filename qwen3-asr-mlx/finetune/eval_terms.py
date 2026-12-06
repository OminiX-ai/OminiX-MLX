#!/usr/bin/env python3
"""Term-recall evaluation on real held-out GOSIM talks: did fine-tuning teach the model the terms?

For each model, transcribes the held-out clips once and reports
  - CER (char level, as eval_cer.py) and loop rate,
  - term recall for terms that were in training ("seen") and for the 20% held out of all synthetic
    training ("heldout"): occurrences of the term in the reference that also appear in the hypothesis
    (case-insensitive for Latin terms, min(count_hyp, count_ref) per clip),
  - English-word error over Latin tokens.
Only name/tech terms from terms_judged.tsv are scored. Hypotheses are saved for later diffing.

  python eval_terms.py --test ~/data/gosim_test/test.jsonl --terms termdata/terms_judged.tsv \
      --models ~/models/Qwen3-ASR-1.7B ~/runs/mixA/checkpoint-N --out_dir ~/logs/terms
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, has_loop, read_jsonl  # noqa: E402

LAT = re.compile(r"[A-Za-z][A-Za-z0-9.+#_-]*")


def strip_prefix(t):
    return t.split("<asr_text>", 1)[1] if "<asr_text>" in t else t


def count(term, text):
    if re.search(r"[A-Za-z]", term):
        # whole-token match for Latin terms (vLLM must not match inside "vLLMs"? allow suffix-free match)
        pat = r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])"
        return len(re.findall(pat, text.lower()))
    return text.count(term)


def word_err(ref, hyp):
    r = [w.lower() for w in LAT.findall(ref)]
    h = [w.lower() for w in LAT.findall(hyp)]
    if not r:
        return None, 0
    # edit distance over Latin tokens
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--terms", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--gpu_mem", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--context", choices=["none", "talk", "global", "meta"], default="none",
                    help="keyword prompt (crate keywords_prompt phrasing): talk = name/tech terms occurring in that "
                         "talk's references (oracle per-talk list, upper bound), global = one fixed list of the "
                         "--global_n most frequent terms the base model gets wrong (base_recall < 0.9)")
    ap.add_argument("--max_kw", type=int, default=40)
    ap.add_argument("--meta_dir", default="", help="meta mode: {talk}.json with title/description (YouTube metadata); "
                    "the list = inventory terms + Latin/CamelCase tokens found in title+description (no transcript access)")
    ap.add_argument("--style", choices=["zh", "bilingual", "bare"], default="zh",
                    help="zh = crate keywords_prompt; bilingual = also says the talk mixes Chinese and English; bare = list only")
    ap.add_argument("--global_n", type=int, default=60)
    args = ap.parse_args()

    rows = list(read_jsonl(args.test))
    if args.limit:
        rows = rows[: args.limit]
    for r in rows:
        r["ref"] = strip_prefix(r["text"])
    split = {}
    for line in list(open(args.terms, encoding="utf-8"))[1:]:
        f = line.rstrip("\n").split("\t")
        if len(f) >= 7 and f[1] in ("name", "tech"):
            split[f[0]] = "heldout" if f[6] == "heldout" else "seen"
    # longest terms first so "OpenHarmony" is not also scored as "Harmony" in the same span
    terms = sorted(split, key=len, reverse=True)
    occ = []   # (row index, term, ref count)
    for i, r in enumerate(rows):
        for t in terms:
            c = count(t, r["ref"])
            if c:
                occ.append((i, t, c))
    n_occ = defaultdict(int)
    for _, t, c in occ:
        n_occ[split[t]] += c
    print(f"{len(rows)} clips; term occurrences: {dict(n_occ)} over {len({t for _, t, _ in occ})} distinct terms\n")

    def kw_prompt(kws):
        if not kws:
            return ""
        if args.style == "bare":
            return ", ".join(kws)
        if args.style == "bilingual":
            return ("这是一场中英文混合的技术演讲，英文部分请按英文原文转写。"
                    f"可能出现的专有名词和术语：{', '.join(kws)}。")
        return f"以下是音频中可能出现的专有名词、人名和术语：{'、'.join(kws)}。"
    ctx = [""] * len(rows)
    if args.context == "talk":
        by_talk = defaultdict(lambda: defaultdict(int))
        for i, t, c in occ:
            by_talk[rows[i].get("talk", "")][t] += c
        lists = {k: [t for t, _ in sorted(v.items(), key=lambda x: -x[1])[: args.max_kw]] for k, v in by_talk.items()}
        ctx = [kw_prompt(lists.get(r.get("talk", ""), [])) for r in rows]
    elif args.context == "meta":
        import json as _j
        inv = sorted({t for t in split}, key=len, reverse=True)
        lists = {}
        for talk in {r.get("talk", "") for r in rows}:
            mp = Path(args.meta_dir) / f"{talk}.json"
            if not mp.exists():
                continue
            m = _j.load(open(mp, encoding="utf-8"))
            txt = m["title"] + "\n" + m.get("description", "")
            kws = [t for t in inv if count(t, txt)]
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*[A-Za-z0-9+#]", txt):
                if (any(c.isupper() for c in tok[1:]) or any(c.isdigit() for c in tok) or tok.isupper()) \
                        and len(tok) >= 2 and not tok.startswith("http") and tok.lower() not in {k.lower() for k in kws}:
                    kws.append(tok)
            lists[talk] = kws[: args.max_kw]
        ctx = [kw_prompt(lists.get(r.get("talk", ""), [])) for r in rows]
        for talk, kws in list(lists.items())[:4]:
            print("meta list", talk, kws)
    elif args.context == "global":
        cand = []
        for line in list(open(args.terms, encoding="utf-8"))[1:]:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 7 and f[1] in ("name", "tech") and f[5] not in ("", "None") and float(f[5]) < 0.9:
                cand.append((int(f[3]), f[0]))
        g = kw_prompt([t for _, t in sorted(cand, reverse=True)[: args.global_n]])
        print("global context:", g)
        ctx = [g] * len(rows)
    from qwen_asr import Qwen3ASRModel
    summary = {}
    for m in args.models:
        asr = Qwen3ASRModel.LLM(model=m, gpu_memory_utilization=args.gpu_mem,
                                max_inference_batch_size=args.batch, max_new_tokens=512)
        hyps = []
        for i in range(0, len(rows), args.batch):
            res = asr.transcribe([r["audio"] for r in rows[i:i + args.batch]], context=ctx[i:i + args.batch],
                                 language="Chinese")
            hyps += [o.text for o in res]
        if args.context != "none":
            # echo guard, as in the crate: output that is mostly the keyword list -> redo without context
            def norm_e(x):
                return "".join(c.lower() for c in x if c.isalnum())
            def is_echo(text, c):
                cn, o = norm_e(c), norm_e(text)
                if not cn or not o:
                    return False
                if len(o) >= 8 and o in cn:
                    return True
                items = [norm_e(x) for x in re.split(r"[、,，;；\n]", text)]
                items = [x for x in items if x]
                return len(items) >= 3 and sum(x in cn for x in items) >= 0.7 * len(items)
            redo = [i for i, h in enumerate(hyps) if is_echo(h, ctx[i])]
            if redo:
                res = asr.transcribe([rows[i]["audio"] for i in redo], language="Chinese")
                for i, o in zip(redo, res):
                    hyps[i] = o.text
            print(f"echo guard: {len(redo)} clips re-transcribed without context")
        del asr
        hit = defaultdict(int)
        per_term = defaultdict(lambda: [0, 0])
        for i, t, c in occ:
            h = min(c, count(t, hyps[i]))
            hit[split[t]] += h
            per_term[t][0] += h
            per_term[t][1] += c
        cers = [x for x in (cer(r["ref"], h) for r, h in zip(rows, hyps)) if x is not None]
        we = [word_err(r["ref"], h) for r, h in zip(rows, hyps)]
        e, n = sum(x[0] for x in we if x[0] is not None), sum(x[1] for x in we)
        name = Path(m).name if "checkpoint" not in m else "/".join(Path(m).parts[-2:])
        if args.context != "none":
            name += f"+ctx_{args.context}_{args.style}"
        from common import norm_zh, _levenshtein
        pe = pn = 0
        for r, h in zip(rows, hyps):
            a, _ = norm_zh(r["ref"]); b, _ = norm_zh(h)
            pe += _levenshtein(a, b); pn += len(a)
        summary[name] = {"pooled_cer": pe / max(pn, 1), "cer": sum(cers) / len(cers), "loops": sum(has_loop(h) for h in hyps) / len(hyps),
                         "eng_word_err": e / max(n, 1),
                         "recall_seen": hit["seen"] / max(n_occ["seen"], 1),
                         "recall_heldout": hit["heldout"] / max(n_occ["heldout"], 1),
                         "per_term": {t: v for t, v in per_term.items()}}
        s = summary[name]
        print(f"{name:40s} pooled CER {s['pooled_cer']:.2%}  clip-mean CER {s['cer']:.2%}  EN-word err {s['eng_word_err']:.2%}  recall seen {s['recall_seen']:.1%}  "
              f"heldout {s['recall_heldout']:.1%}  loops {s['loops']:.2%}", flush=True)
        if args.out_dir:
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(args.out_dir) / f"hyps_{name.replace('/', '_')}.jsonl", "w", encoding="utf-8") as f:
                for r, h in zip(rows, hyps):
                    f.write(json.dumps({"audio": r["audio"], "ref": r["ref"], "hyp": h}, ensure_ascii=False) + "\n")
    if args.out_dir:
        with open(Path(args.out_dir) / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    # biggest per-term movers between the first model (base) and each other model
    names = list(summary)
    for other in names[1:]:
        a, b = summary[names[0]]["per_term"], summary[other]["per_term"]
        mv = sorted(((b[t][0] - a[t][0]) / a[t][1], t, a[t][1], split[t]) for t in a if a[t][1] >= 5)
        print(f"\n{other} vs {names[0]}: worst {[(t, f'{d:+.0%}', s) for d, t, n, s in mv[:8]]}")
        print(f"{'':>{len(other)}}       best  {[(t, f'{d:+.0%}', s) for d, t, n, s in mv[-8:][::-1]]}")


if __name__ == "__main__":
    main()
