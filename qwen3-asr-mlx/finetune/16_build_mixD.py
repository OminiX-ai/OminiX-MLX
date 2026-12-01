#!/usr/bin/env python3
"""Step 16 (box): mixD = ALL merged-label real GOSIM train speech (the Qwen+gpt+LLM labels of gosim_labels/sft, whose
English spellings come from gpt and agree with the organiser subtitles better than the prompted base model's) + the
mixA TTS rows (repeated --tts_repeat times) + ASCEND, with every label's stand-alone Arabic numbers rewritten in
spoken Chinese form (KeSpeech/AISHELL references spell numbers out; mixA learned digits from the TTS text and
paid 0.2 CER for it). Numbers glued to Latin (GPT-4, V3, H800) are left alone.

  python 16_build_mixD.py --gosim ~/data/gosim_labels/sft/train.jsonl --mixA ~/data/termmix/mixA --out ~/data/termmix/mixD
"""
import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import read_jsonl, write_jsonl  # noqa: E402

DIG = "零一二三四五六七八九"
UNITS = ["", "十", "百", "千"]
BIG = ["", "万", "亿"]


def int_cn(n):
    if n == 0:
        return "零"
    parts = []
    for b, big in enumerate(BIG):
        chunk, n = n % 10000, n // 10000
        if chunk:
            s = ""
            zero = False
            for i in range(3, -1, -1):
                d = (chunk // 10 ** i) % 10
                if d:
                    if zero:
                        s += "零"
                    s += DIG[d] + UNITS[i]
                    zero = False
                elif s:
                    zero = True
            s = re.sub(r"^一十", "十", s)
            parts.append(s + big)
        if n == 0:
            break
    return "".join(reversed(parts))


def num_cn(tok, year):
    if year or (len(tok) == 4 and tok.startswith(("19", "20")) and False):
        return "".join(DIG[int(c)] for c in tok)
    if "." in tok:
        a, b = tok.split(".", 1)
        return int_cn(int(a)) + "点" + "".join(DIG[int(c)] for c in b if c.isdigit())
    if len(tok) > 12:
        return "".join(DIG[int(c)] for c in tok)
    return int_cn(int(tok))


def normalize_numbers(t):
    def rep(m):
        tok, suf = m.group(1), m.group(2) or ""
        before, after = t[max(0, m.start() - 2):m.start()], t[m.end():m.end() + 2]
        # glued to Latin (GPT-4, V3, H800, 5G, 3D, v2.5): leave alone
        if re.search(r"[A-Za-z][\-_.]?$", before) or re.match(r"[\-_.]?[A-Za-z]", after):
            return m.group(0)
        tok = tok.replace(",", "")
        if suf == "%":
            return "百分之" + num_cn(tok, False)
        return num_cn(tok, suf == "年") + suf
    return re.sub(r"(\d[\d,]*(?:\.\d+)?)(%|年)?", lambda m: rep(m) if m.group(1) else m.group(0), t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gosim", required=True)
    ap.add_argument("--mixA", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tts_repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    a = list(read_jsonl(f"{args.mixA}/train.jsonl"))
    synth = [r for r in a if r["source"] == "ascend"] + [r for r in a if r["source"] == "tts"] * args.tts_repeat
    g = [dict(r, source="gosim_merged") for r in read_jsonl(args.gosim) if Path(r["audio"]).exists()]
    rows = synth + g
    rng.shuffle(rows)
    n_changed = 0
    for r in rows:
        head, _, body = r["text"].partition("<asr_text>")
        nb = normalize_numbers(body)
        if nb != body:
            n_changed += 1
        r["text"] = f"{head}<asr_text>{nb}" if body else normalize_numbers(r["text"])
    out = Path(args.out)
    write_jsonl(out / "train.jsonl", rows)
    write_jsonl(out / "dev.jsonl", list(read_jsonl(f"{args.mixA}/dev.jsonl")))
    def h(rs):
        return sum(r["duration"] for r in rs) / 3600
    print(f"mixD: {len(rows)} rows / {h(rows):.1f} h = gosim merged {len(g)} rows {h(g):.1f} h + tts/ascend {len(synth)} rows "
          f"{h(synth):.1f} h; numbers rewritten in {n_changed} labels -> {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        for s in ["2015年8月有499万人", "GPT-4和DeepSeek V3，H800", "占比20%，7.3倍，1,200款", "4096这么一个长度", "2001年春节前至2005年8月", "十年前"]:
            print(s, "->", normalize_numbers(s))
    else:
        main()
