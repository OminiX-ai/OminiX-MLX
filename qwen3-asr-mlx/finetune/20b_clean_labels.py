#!/usr/bin/env python3
"""Step 20b (box, ~/venv_llm): proofread the OCR'd subtitle labels with Qwen3.8-27B.

Apple Vision misreads a few characters of the TV subtitle font (品→晶/最, 穷→究, 关→美, 2020→2029). The LLM is asked
to fix only obvious OCR character errors and return the sentence otherwise unchanged; an answer is accepted only if
it is close to the input (edit distance <= max(2, 15% of the length), same digit count), else the original is kept.
Rewrites `text`/`ref` in place (original kept as `ref_ocr`) and logs every accepted change.

  ~/venv_llm/bin/python 20b_clean_labels.py --files ~/data/wz_sft/train.jsonl ~/data/wz_sft/dev.jsonl ~/data/wz_sft/test.jsonl \
      --llm ~/models/Qwen3.8-27B
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import _levenshtein, read_jsonl, write_jsonl  # noqa: E402

SYSTEM = ("你是字幕校对员。下面每一行是电视新闻的普通话字幕，由 OCR 识别得到，可能有个别形近字识别错误"
          "（例如 品→晶/最、穷→究、关→美、锁→琐、心→申、2020→2029）。请只改正明显的 OCR 错字，"
          "不要改写句子、不要增删词语、不要加标点、不要改数字格式、保留人名地名原样。"
          "每行以“N:”开头，输出时保持同样的编号和顺序，每行只输出“N:校对后的句子”，没有错误的行原样输出。")


def accept(src, out):
    if not out or out == src:
        return False
    if re.findall(r"\d", src) != re.findall(r"\d", out) and len(re.findall(r"\d", out)) != len(re.findall(r"\d", src)):
        return False
    return _levenshtein(src, out) <= max(2, int(0.15 * len(src)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--chunk", type=int, default=25, help="segments per request")
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.llm, gpu_memory_utilization=args.gpu_mem, max_model_len=4096, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=2000)
    changed_all = []
    for f in args.files:
        rows = list(read_jsonl(f))
        srcs = [r["ref"].rstrip("。") for r in rows]
        reqs = []
        for i in range(0, len(srcs), args.chunk):
            body = "\n".join(f"{j + 1}:{s}" for j, s in enumerate(srcs[i:i + args.chunk]))
            reqs.append([{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}])
        outs = llm.chat(reqs, sp, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
        n_changed = 0
        for ci, o in enumerate(outs):
            got = {}
            for line in o.outputs[0].text.splitlines():
                m = re.match(r"\s*(\d+)[:：]\s*(.*)$", line)
                if m:
                    got[int(m.group(1))] = m.group(2).strip()
            for j in range(args.chunk):
                k = ci * args.chunk + j
                if k >= len(rows):
                    break
                new = got.get(j + 1, "")
                if accept(srcs[k], new):
                    rows[k]["ref_ocr"] = rows[k]["ref"]
                    rows[k]["ref"] = new + "。"
                    rows[k]["text"] = f"language Chinese<asr_text>{new}。"
                    changed_all.append({"file": Path(f).name, "audio": rows[k]["audio"], "ocr": srcs[k], "fixed": new})
                    n_changed += 1
        write_jsonl(f, rows)
        print(f"{f}: {n_changed}/{len(rows)} labels changed", flush=True)
    if args.log:
        write_jsonl(args.log, changed_all)
    for c in changed_all[:30]:
        print(f"  {c['ocr']}  ->  {c['fixed']}")


if __name__ == "__main__":
    main()
