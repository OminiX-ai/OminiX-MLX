#!/usr/bin/env python3
"""Step 13: score transcripts against GOSIM's own burned-in subtitles (from 12_ocr_subtitles.py).

The subtitles are an independent, organiser-made reference: term spellings are authoritative, but fillers and
stutters are edited out, so every system is compared after the same normalisation (fillers 呃/嗯/啊/哦 removed and
immediate repeats collapsed on BOTH sides). Scoring is per talk on the concatenated text, so segment-boundary
timing does not matter; only cues that fall inside a scored test segment are used.

Reports, pooled over talks: CER (normalised), CER-no-filler, English-word error, term recall for the name/tech
terms of terms_judged.tsv (occurrences counted in the subtitle text).

  python 13_score_subs.py --cues ~/.OminiX/data/gosim_subs --segments ~/.OminiX/data/gosim_full/labels_raw.jsonl \
      --terms termdata/terms_judged.tsv --hyps base=~/.OminiX/data/termtrain_logs/terms/hyps_Qwen3-ASR-1.7B.jsonl mixA2=...
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import _levenshtein, norm_zh, read_jsonl  # noqa: E402

LAT = re.compile(r"[A-Za-z][A-Za-z0-9.+#_-]*")
FILLER = re.compile(r"[呃嗯啊哦呀诶唉嘛]")


def no_filler(s):
    s = FILLER.sub("", s)
    # collapse immediate repeats of 1-3 char units: 我我我 -> 我, 这个这个 -> 这个
    for n in (3, 2, 1):
        s = re.sub(r"(.{%d})\1+" % n, r"\1", s)
    return s


def count(term, text):
    if re.search(r"[A-Za-z]", term):
        return len(re.findall(r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])", text.lower()))
    return text.count(term)


def count_lenient(term, text):
    """Hits in a hypothesis: spacing-insensitive ("Open Harmony" == "OpenHarmony"; the subtitles themselves are
    inconsistent about it), substring match on the space-stripped lowercase text."""
    if re.search(r"[A-Za-z]", term):
        return text.lower().replace(" ", "").count(term.lower().replace(" ", ""))
    return text.count(term)


def latin_char_err(ref, hyp):
    """Edit distance between the Latin-only character streams (lowercase, no spaces): spelling errors in English
    terms without the token-split noise of 'Open Harmony' vs 'OpenHarmony'."""
    r = "".join(w.lower() for w in LAT.findall(ref))
    h = "".join(w.lower() for w in LAT.findall(hyp))
    return (_levenshtein(r, h), len(r)) if r else (0, 0)


def word_err(ref, hyp):
    r = [w.lower() for w in LAT.findall(ref)]
    h = [w.lower() for w in LAT.findall(hyp)]
    if not r:
        return 0, 0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", required=True)
    ap.add_argument("--segments", required=True, help="labels_raw.jsonl: audio, talk, start, end")
    ap.add_argument("--terms", required=True)
    ap.add_argument("--hyps", nargs="+", required=True, help="name=path (jsonl with audio, hyp)")
    ap.add_argument("--min_cue_conf", type=float, default=0.5)
    ap.add_argument("--min_coverage", type=float, default=0.6, help="skip talks whose cues cover fewer segments than this")
    ap.add_argument("--dump", default="", help="write per-talk ref/hyp pairs here for inspection")
    args = ap.parse_args()

    seg = {r["audio"]: r for r in read_jsonl(args.segments)}
    models = {}
    for spec in args.hyps:
        name, path = spec.split("=", 1)
        models[name] = {r["audio"]: r["hyp"] for r in read_jsonl(Path(path).expanduser())}
    scored_audios = set.intersection(*(set(m) for m in models.values()))
    talks = defaultdict(list)
    for a in scored_audios:
        if a in seg:
            talks[seg[a]["talk"]].append(seg[a])
    split = {}
    for line in list(open(args.terms, encoding="utf-8"))[1:]:
        f = line.rstrip("\n").split("\t")
        if len(f) >= 7 and f[1] in ("name", "tech"):
            split[f[0]] = "heldout" if f[6] == "heldout" else "seen"
    terms = sorted(split, key=len, reverse=True)

    refs, hyps = {}, {m: {} for m in models}
    n_cues = n_used = 0
    for cf in sorted(Path(args.cues).glob("*.cues.jsonl")):
        talk = cf.name.split(".")[0]
        if talk not in talks:
            continue
        segs = sorted(talks[talk], key=lambda s: s["start"])
        cues = [c for c in read_jsonl(cf) if c["conf"] >= args.min_cue_conf]
        n_cues += len(cues)
        used, covered = [], set()
        for c in cues:
            mid = (c["start"] + c["end"]) / 2
            for i, s in enumerate(segs):
                if s["start"] <= mid <= s["end"]:
                    used.append(c["text"])
                    covered.add(i)
                    break
        if len(covered) < args.min_coverage * len(segs):
            print(f"{talk}: subtitles cover only {len(covered)}/{len(segs)} segments, skipped (no Chinese subtitle track?)")
            continue
        n_used += len(used)
        refs[talk] = " ".join(used)
        for m, h in models.items():
            hyps[m][talk] = " ".join(h[s["audio"]] for s in segs)
    print(f"{len(refs)} talks with subtitles; {n_used}/{n_cues} cues inside scored segments; "
          f"{sum(len(norm_zh(r)[0]) for r in refs.values())} reference chars\n")
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            for t in refs:
                f.write(json.dumps({"talk": t, "ref": refs[t], **{m: hyps[m][t] for m in models}}, ensure_ascii=False) + "\n")

    occ = defaultdict(int)
    for t, r in refs.items():
        for term in terms:
            occ[(t, term)] = count(term, r)
    n_occ = defaultdict(int)
    for (t, term), c in occ.items():
        n_occ[split[term]] += c
    print(f"term occurrences in subtitles: {dict(n_occ)}")
    print(f"\n{'model':28s} {'CER':>7s} {'CER no-filler':>14s} {'EN-word err':>12s} {'EN-char err':>12s} "
          f"{'recall seen':>12s} {'heldout':>8s}")
    per_term = {}
    for m in models:
        E = N = E2 = N2 = We = Wn = Ce = Cn = 0
        hit = defaultdict(int)
        pt = defaultdict(lambda: [0, 0])
        for t, r in refs.items():
            h = hyps[m][t]
            rn, _ = norm_zh(r)
            hn, _ = norm_zh(h)
            E += _levenshtein(rn, hn); N += len(rn)
            r2, h2 = no_filler(rn), no_filler(hn)
            E2 += _levenshtein(r2, h2); N2 += len(r2)
            e, n = word_err(r, h); We += e; Wn += n
            e, n = latin_char_err(r, h); Ce += e; Cn += n
            for term in terms:
                c = occ[(t, term)]
                if c:
                    k = min(c, count_lenient(term, h))
                    hit[split[term]] += k
                    pt[term][0] += k; pt[term][1] += c
        per_term[m] = pt
        print(f"{m:28s} {E / N:7.2%} {E2 / N2:14.2%} {We / max(Wn, 1):12.2%} {Ce / max(Cn, 1):12.2%} "
              f"{hit['seen'] / max(n_occ['seen'], 1):12.1%} {hit['heldout'] / max(n_occ['heldout'], 1):8.1%}")
    names = list(models)
    for other in names[1:]:
        a, b = per_term[names[0]], per_term[other]
        mv = sorted(((b[t][0] - a[t][0]) / a[t][1], t, a[t][1]) for t in a if a[t][1] >= 5)
        print(f"\n{other} vs {names[0]}: worst {[(t, f'{d:+.0%}', n) for d, t, n in mv[:8]]}")
        print(f"{'':>{len(other)}}       best  {[(t, f'{d:+.0%}', n) for d, t, n in mv[-8:][::-1]]}")


if __name__ == "__main__":
    main()
