#!/usr/bin/env python3
"""Do the subtitles match the speech?  Independent check on the clips the *base* model (which never saw a subtitle) can
read, i.e. the Mandarin-speaking interviewees of the Wenzhou show: if the subtitle were a verbatim transcript the base
model (AISHELL CER ~3%) should land near 5%; what it inserts relative to the subtitle tells what the editor cut.

  python sub_vs_speech.py --base ~/logs/wz_dump_base.jsonl --ft ~/logs/wz_dump_mixW2.jsonl --ft_tag 582 [--thr 0.3]

Inputs are `eval_cer.py --dump` files. Result 2026-11-04 (135 clips / 31 min): base vs subtitle 18.0% = 10.3 ins +
5.6 sub + 2.1 del, 57% of inserted chars are fillers/repeats -> subtitles are edited (disfluencies removed, light
rewording); the fine-tuned model scores 10.9% on the same clips because it learned the editing.
"""
import argparse
import json
import os
import re
from collections import Counter

FUNC = set("的了是就那呢啊嘛吧这个然后但是也都我们你他它在有和跟还很呀哦嗯对")


def norm(s):
    return re.sub(r"[^一-鿿0-9A-Za-z%]", "", s)


def align(ref, hyp):
    """Levenshtein backtrace -> (S, I, D, inserted chars, deleted chars)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, I, D, ins, dele = n, m, 0, 0, 0, [], []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]
            i -= 1
            j -= 1
        elif j > 0 and d[i][j] == d[i][j - 1] + 1:
            I += 1
            ins.append(hyp[j - 1])
            j -= 1
        else:
            D += 1
            dele.append(ref[i - 1])
            i -= 1
    return S, I, D, ins, dele


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="eval_cer.py --dump of the base model on the test split")
    ap.add_argument("--ft", default="", help="dump of a fine-tuned model on the same split (optional)")
    ap.add_argument("--ft_tag", default="", help="substring of the model name to pick inside --ft (e.g. a checkpoint step)")
    ap.add_argument("--thr", type=float, default=0.3, help="base CER below which a clip counts as readable Mandarin")
    ap.add_argument("--wav_dir", default=os.path.expanduser("~/.OminiX/data/wz_sft/wav/"), help="for the afplay hints")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()
    base = {r["audio"]: r for r in map(json.loads, open(args.base))}
    ft = {}
    if args.ft:
        for r in map(json.loads, open(args.ft)):
            if args.ft_tag in r["model"]:
                ft[r["audio"]] = r
    man = [r for r in base.values() if r["cer"] < args.thr and r["duration"] >= 5]
    print(f"base-readable clips (base CER < {args.thr:.0%}, >= 5 s): {len(man)} of {len(base)}  "
          f"({sum(r['duration'] for r in man) / 60:.0f} min)")
    tot, nref, ins_all, del_all = Counter(), 0, Counter(), Counter()
    for r in man:
        ref, hyp = norm(r["ref"]), norm(r["hyp"])
        s, i, d, ins, dele = align(ref, hyp)
        tot.update({"S": s, "I": i, "D": d})
        nref += len(ref)
        ins_all.update(ins)
        del_all.update(dele)
    print(f"base vs subtitle on those clips: CER {sum(tot.values()) / nref:.1%} = sub {tot['S'] / nref:.1%} + "
          f"ins {tot['I'] / nref:.1%} + del {tot['D'] / nref:.1%}")
    fi = sum(v for k, v in ins_all.items() if k in FUNC)
    print(f"inserted chars that are function words/fillers: {fi / max(1, tot['I']):.0%}; "
          f"top inserted: {''.join(k for k, _ in ins_all.most_common(15))}  "
          f"top deleted: {''.join(k for k, _ in del_all.most_common(15))}")
    if ft:
        print(f"fine-tuned model CER on the same clips: "
              f"{sum(ft[r['audio']]['cer'] for r in man if r['audio'] in ft) / len(man):.1%}")
    print("\nexamples (base = never saw a subtitle):")
    man.sort(key=lambda r: -r["duration"])
    for r in [x for x in man if 0.1 <= x["cer"] < args.thr][:args.examples]:
        name = os.path.basename(r["audio"])
        print(f"\n[{name}  {r['duration']:.1f}s  base CER {r['cer']:.2f}]  afplay {args.wav_dir}{name}")
        print(f"  字幕: {r['ref']}\n  base: {r['hyp']}")
        if r["audio"] in ft:
            print(f"  ft:   {ft[r['audio']]['hyp']}")


if __name__ == "__main__":
    main()
