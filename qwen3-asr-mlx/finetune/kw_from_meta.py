#!/usr/bin/env python3
"""Per-recording keyword list for `transcribe --keywords`, built from the talk's title and description only.

Rules (what worked on GOSIM, see RESULTS.md):
  - every name/tech term of the term inventory that occurs in the text,
  - CamelCase / all-caps / digit-bearing tokens (OpenHarmony, ORM, GPT-4),
  - capitalised words that are not ordinary English (Zino, Yusuan, Zan): checked against /usr/share/dict/words
    with a crude stem so that Thoughts / Practices / Building do not slip through,
  - never event boilerplate (GOSIM, HANGZHOU, CEO, PhD, ...).
Keep the list short: every word that is not in the audio costs a little.

  python kw_from_meta.py meta.json            # {"title":..., "description":...}
  python kw_from_meta.py --title "..." --description "..."
"""
import argparse
import json
import re
import sys
from pathlib import Path

STOP = {"gosim", "hangzhou", "shenzhen", "beijing", "paris", "china", "ceo", "cto", "phd", "keynote", "talk", "panel",
        "conference", "workshop", "founder", "director", "author", "engineer", "speaker", "session", "track", "day",
        "intro", "id", "bio", "abstract", "title", "youtube", "github"}


def load_words():
    p = Path("/usr/share/dict/words")
    if not p.exists():
        return set()
    return {w.strip().lower() for w in p.open(encoding="utf-8", errors="ignore")}


def is_english(tok, words):
    low = tok.lower()
    if low in words:
        return True
    for suf in ("s", "es", "ed", "ing", "ly", "er", "ers", "ies"):
        if low.endswith(suf) and (low[: -len(suf)] in words or low[: -len(suf)] + "e" in words or low[: -len(suf)] + "y" in words):
            return True
    return False


def count(term, text):
    if re.search(r"[A-Za-z]", term):
        return len(re.findall(r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])", text.lower()))
    return text.count(term)


def keywords(title, description, terms_tsv=None, max_kw=25):
    txt = f"{title}\n{description or ''}"
    words = load_words()
    kws, seen = [], set()
    if terms_tsv and Path(terms_tsv).exists():
        inv = []
        for line in list(open(terms_tsv, encoding="utf-8"))[1:]:
            f = line.rstrip("\n").split("\t")
            # only terms the model actually tends to miss: a word it already gets right (Rust, AI, GPU) adds nothing
            # and pulls other words towards it ("RISC-V" -> "Rust Five" when Rust is in the list)
            try:
                recall = float(f[5]) if len(f) > 5 and f[5] not in ("", "None") else 0.0
            except ValueError:
                recall = 0.0
            if len(f) >= 2 and f[1] in ("name", "tech") and recall < 0.9:
                inv.append(f[0])
        for t in sorted(inv, key=len, reverse=True):
            if t.lower() not in STOP and count(t, txt):
                kws.append(t); seen.add(t.lower())
    # Chinese names given in brackets or after a speaker label: 周鹤洋 in "Zhou Heyang (周鹤洋)" / "讲者：周鹤洋"
    for m in re.finditer(r"[（(]\s*([\u4e00-\u9fff]{2,4})\s*[)）]|(?:讲者|演讲者|嘉宾|主讲|Speaker)[:：]\s*([\u4e00-\u9fff]{2,4})", txt):
        name = m.group(1) or m.group(2)
        if name and name not in seen:
            kws.append(name); seen.add(name)
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*[A-Za-z0-9+#]", txt):
        low = tok.lower()
        if low in seen or low in STOP or tok.startswith("http") or len(tok) < 2:
            continue
        camel = any(c.isupper() for c in tok[1:]) or any(c.isdigit() for c in tok)
        allcaps = tok.isupper() and len(tok) >= 2
        name_like = tok[0].isupper() and len(tok) >= 3 and not is_english(tok, words)
        if camel or allcaps or name_like:
            kws.append(tok); seen.add(low)
    return kws[:max_kw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta", nargs="?", help="json with title/description (yt-dlp --print-json subset)")
    ap.add_argument("--title", default="")
    ap.add_argument("--description", default="")
    ap.add_argument("--terms", default=str(Path(__file__).parent / "termdata" / "terms_judged.tsv"))
    ap.add_argument("--max_kw", type=int, default=25)
    args = ap.parse_args()
    if args.meta:
        m = json.load(open(args.meta, encoding="utf-8"))
        title, desc = m.get("title", ""), m.get("description", "")
    else:
        title, desc = args.title, args.description
    kws = keywords(title, desc, args.terms, args.max_kw)
    print(",".join(kws))


if __name__ == "__main__":
    main()
