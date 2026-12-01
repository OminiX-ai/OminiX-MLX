"""Re-score GOSIM hyps against the organiser subtitles, as 13_score_subs.py does, with optional cleanup of
OCR artifacts in the *reference* (the hyps are never edited, except the symmetric compound join):

  dedup   drop a cue that is an OCR re-read of the previous cue (normalised similarity >= 80, starts < 1.5 s
          after it ends): the same subtitle line read twice with small OCR differences (由/宙, AGl/AGI)
  ocrfix  Latin OCR confusions in the reference: an all-caps token with l for I (Al -> AI, AGl -> AGI,
          APl -> API), GOS/GOSI/GOSIN/GOSi -> GOSIM, GOSIMIHANGZHOU -> GOSIM HANGZHOU
  logo    z7D3h_15-eU only: drop GOS* tokens (a GOSIM logo in the scene, OCR'd as a second line at y~0.21 under
          the subtitle at y~0.41 and merged into 99 cues; no system outputs GOSIM anywhere in that talk)
  join    on BOTH sides: consecutive Latin tokens (each >= 2 chars) whose concatenation is a one-word inventory
          term are joined (Web Assembly -> WebAssembly, Open Harmony -> OpenHarmony); spelled-out letters
          (A G I) are not joined, so letter-by-letter output stays an error

  num     on BOTH sides: Arabic numbers to spoken Chinese numerals (2018年 -> 二零一八年, 50% -> 百分之五十;
          digits glued to a Latin letter stay: ROS2, GPT-4) -- the subtitles write digits, the models mostly do not

Metrics, pooled over talks: CER no-filler (13_score_subs), MER no-filler (CJK chars + English words),
EN-WER with sub/del/ins over Latin tokens (13_score_subs tokenisation), term recall seen / held-out.

  python 22_score_subs_clean.py --levels raw,join,num --hyps base=... mixA+kw=...   (one name=hyps.jsonl per system;
  only clips present in every hyps file are scored, so pass complete runs)

With the public eval kit (eval/ in the Hugging Face model repo), from that directory:
  python 22_score_subs_clean.py --segments segments.jsonl --cues subtitles --terms terms_judged.tsv \
      --levels raw,num --hyps termft+kw=hyps/crate-8bit_termft_keywords.jsonl base=hyps/crate-8bit_base.jsonl
"""
import argparse
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

FT = Path(__file__).resolve().parent
sys.path.insert(0, str(FT))
from common import _levenshtein, mixed_tokens, norm_zh, read_jsonl  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from numnorm import spoken_numbers  # noqa: E402

spec = importlib.util.spec_from_file_location("score_subs", FT / "13_score_subs.py")
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)

D = Path.home() / ".OminiX/data"
LAT = ss.LAT
FILL = set("呃嗯啊哦呀诶唉嘛")


def nf_tokens(toks):
    t = [x for x in toks if x not in FILL]
    for n in (3, 2, 1):
        out = []
        for x in t:
            out.append(x)
            if len(out) >= 2 * n and out[-n:] == out[-2 * n:-n]:
                del out[-n:]
        t = out
    return t


def ocr_fix(text):
    text = text.replace("GOSIMIHANGZHOU", "GOSIM HANGZHOU")

    def fix(m):
        w = m.group(0)
        if re.fullmatch(r"GOS[INi]*", w):
            return "GOSIM"
        if "l" in w and re.fullmatch(r"[A-Zl]+", w) and re.search(r"[A-Z]", w):
            return w.replace("l", "I")
        return w
    return re.sub(r"(?<![A-Za-z0-9])[A-Za-z]+(?![A-Za-z0-9])", fix, text)


def make_joiner(words):
    """Join runs of 2-3 Latin tokens (each >= 2 chars, separated by spaces only) whose concatenation is a
    one-word inventory term."""
    pat = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9]+)(?: ([A-Za-z][A-Za-z0-9]+))(?: ([A-Za-z][A-Za-z0-9]+))?(?![A-Za-z0-9])")

    def sub(m):
        parts = [p for p in m.groups() if p]
        for k in (len(parts), 2):
            cat = "".join(parts[:k])
            if cat.lower() in words:
                return words[cat.lower()] + ("" if k == len(parts) else " " + " ".join(parts[k:]))
        return m.group(0)
    return lambda s: pat.sub(sub, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyps", nargs="+", required=True, help="name=path (jsonl with audio, hyp)")
    ap.add_argument("--segments", default=str(D / "gosim_full/labels_raw.jsonl"), help="jsonl with audio, talk, start, end")
    ap.add_argument("--cues", default=str(D / "gosim_subs"), help="directory of <talk>.cues.jsonl (12_ocr_subtitles.py)")
    ap.add_argument("--terms", default=str(FT / "termdata/terms_judged.tsv"))
    ap.add_argument("--levels", default="raw,dedup,ocrfix,logo,join,num")
    ap.add_argument("--min_cue_conf", type=float, default=0.5)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    seg = {r["audio"]: r for r in read_jsonl(Path(args.segments).expanduser())}
    models = {}
    for spec_ in args.hyps:
        name, path = spec_.split("=", 1)
        models[name] = {r["audio"]: r["hyp"] for r in read_jsonl(Path(path).expanduser())}
    scored = set.intersection(*(set(m) for m in models.values()))
    talks = defaultdict(list)
    for a in scored:
        if a in seg:
            talks[seg[a]["talk"]].append(seg[a])

    split, words = {}, {}
    for line in list(open(Path(args.terms).expanduser(), encoding="utf-8"))[1:]:
        f = line.rstrip("\n").split("\t")
        if len(f) >= 7 and f[1] in ("name", "tech"):
            split[f[0]] = "heldout" if f[6] == "heldout" else "seen"
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9]+", f[0]):
                words.setdefault(f[0].lower(), f[0])
    terms = sorted(split, key=len, reverse=True)
    join = make_joiner(words)
    levels = args.levels.split(",")

    for level in levels:
        order = ["raw", "dedup", "ocrfix", "logo", "join", "num"]
        k = order.index(level)
        dedup, fix, logo, jn, num = k >= 1, k >= 2, k >= 3, k >= 4, k >= 5
        post = (lambda x: spoken_numbers(join(x))) if num else (join if jn else (lambda x: x))
        refs, hyps = {}, {m: {} for m in models}
        n_cues = n_drop = 0
        for cf in sorted(Path(args.cues).expanduser().glob("*.cues.jsonl")):
            talk = cf.name.split(".")[0]
            if talk not in talks:
                continue
            segs = sorted(talks[talk], key=lambda s: s["start"])
            cues = sorted((c for c in read_jsonl(cf) if c["conf"] >= args.min_cue_conf), key=lambda c: c["start"])
            if dedup:
                kept, prev = [], None
                for c in cues:
                    n = norm_zh(c["text"])[0]
                    if prev is not None and n and prev[1] and fuzz.ratio(n, prev[1]) >= 80 and c["start"] - prev[0]["end"] < 1.5:
                        n_drop += 1
                        continue
                    kept.append(c)
                    prev = (c, n)
                cues = kept
            used, covered = [], set()
            for c in cues:
                mid = (c["start"] + c["end"]) / 2
                for i, s in enumerate(segs):
                    if s["start"] <= mid <= s["end"]:
                        used.append(c["text"])
                        covered.add(i)
                        break
            if len(covered) < 0.6 * len(segs):
                continue
            n_cues += len(used)
            r = " ".join(used)
            if fix:
                r = ocr_fix(r)
            if logo and talk == "z7D3h_15-eU":
                r = re.sub(r"(?<![A-Za-z0-9])GOS[A-Za-z]*®?", "", r)
            refs[talk] = post(r)
            for m, h in models.items():
                t = " ".join(h[s["audio"]] for s in segs)
                hyps[m][talk] = post(t)
        occ = {(t, term): ss.count(term, r) for t, r in refs.items() for term in terms}
        n_occ = defaultdict(int)
        for (t, term), c in occ.items():
            n_occ[split[term]] += c
        nref_w = sum(len(LAT.findall(r)) for r in refs.values())
        print(f"\n[{level}] {len(refs)} talks, {n_cues} cues used ({n_drop} re-read cues dropped), "
              f"{sum(len(norm_zh(r)[0]) for r in refs.values())} ref chars, {nref_w} English words, "
              f"term occurrences {dict(n_occ)}")
        print(f"{'model':14s} {'CER-nf':>7s} {'MER-nf':>7s} {'EN-WER':>7s} {'(sub':>6s} {'del':>5s} {'ins)':>5s} "
              f"{'EN-char':>8s} {'recall':>7s} {'heldout':>8s}")
        for m in models:
            E2 = N2 = Em = Nm = S = Dl = I = Ce = Cn = 0
            hit = defaultdict(int)
            for t, r in refs.items():
                h = hyps[m][t]
                r2, h2 = ss.no_filler(norm_zh(r)[0]), ss.no_filler(norm_zh(h)[0])
                E2 += _levenshtein(r2, h2); N2 += len(r2)
                a, b = nf_tokens(mixed_tokens(r)), nf_tokens(mixed_tokens(h))
                Em += Levenshtein.distance(a, b); Nm += len(a)
                rw = [w.lower() for w in LAT.findall(r)]
                hw = [w.lower() for w in LAT.findall(h)]
                for op, _, _ in Levenshtein.editops(rw, hw):
                    if op == "replace": S += 1
                    elif op == "delete": Dl += 1
                    else: I += 1
                e, n = ss.latin_char_err(r, h); Ce += e; Cn += n
                for term in terms:
                    c = occ[(t, term)]
                    if c:
                        hit[split[term]] += min(c, ss.count_lenient(term, h))
            print(f"{m:14s} {E2 / N2:7.2%} {Em / Nm:7.2%} {(S + Dl + I) / nref_w:7.2%} {S / nref_w:6.1%} "
                  f"{Dl / nref_w:5.1%} {I / nref_w:5.1%} {Ce / max(Cn, 1):8.2%} "
                  f"{hit['seen'] / max(n_occ['seen'], 1):7.1%} {hit['heldout'] / max(n_occ['heldout'], 1):8.1%}")
        if args.dump and level == levels[-1]:
            with open(args.dump, "w", encoding="utf-8") as f:
                for t in refs:
                    f.write(json.dumps({"talk": t, "ref": refs[t], **{m: hyps[m][t] for m in models}},
                                       ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
