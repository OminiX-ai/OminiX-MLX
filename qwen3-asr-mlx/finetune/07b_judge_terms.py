#!/usr/bin/env python3
"""Step 7b: have a local LLM classify every inventory term so junk never reaches TTS/training.

Categories: name (product/project/company/model/person/event), tech (generic technical term, e.g. prefill,
crate, 端侧), word (ordinary English/Chinese word), typo (mis-transcription/variant of a real name — e.g.
GoSing→GOSIM; the judge supplies the correct form), junk (fragment or coincidental word pair, e.g. "API Rust").
Writes termdata/terms_judged.tsv and a filtered sentences file keeping only name/tech terms.

  python 07b_judge_terms.py --terms termdata/terms_all.tsv --sentences ~/data/termsynth/sentences.jsonl \
      --out_terms termdata/terms_judged.tsv --out_sentences ~/data/termsynth/sentences_clean.jsonl --llm ~/models/Qwen3.8-27B
"""
import argparse
import json
import re
from pathlib import Path

SYSTEM = (
    "你是开源/AI 技术领域的术语审核员。给你一批从中文技术演讲转写中提取的候选术语，请逐个分类：\n"
    "name = 产品/项目/公司/模型/人名/会议名等专有名词（如 vLLM、鸿蒙、仓颉、Hugging Face、GOSIM、Zenoh）\n"
    "tech = 通用技术术语（如 prefill、crate、端侧、RLHF、IDE、fine-tune）\n"
    "word = 普通英文或中文词（如 path、shared、expert、里面）\n"
    "typo = 某个真实名称的错误转写或变体（如 GoSing 是 GOSIM 的误转写），并给出正确写法\n"
    "junk = 碎片或偶然相邻的词对，不是一个真实术语（如 API Rust、MCP AI、Py）\n"
    "用 JSON 回答：{\"items\": [{\"term\": \"...\", \"category\": \"name|tech|word|typo|junk\", \"correct\": \"仅 typo 时填写正确写法，否则为空\"}]}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", required=True)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--out_terms", required=True)
    ap.add_argument("--out_sentences", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=40)
    args = ap.parse_args()

    rows = [l.rstrip("\n").split("\t") for l in open(args.terms, encoding="utf-8")][1:]
    terms = [r[0] for r in rows]
    batches = [terms[i:i + args.batch] for i in range(0, len(terms), args.batch)]
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": "候选术语：\n" + "\n".join(b)}] for b in batches]

    from vllm import LLM, SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
            "term": {"type": "string"}, "category": {"type": "string", "enum": ["name", "tech", "word", "typo", "junk"]},
            "correct": {"type": "string"}}, "required": ["term", "category", "correct"]}}}, "required": ["items"]}
        so = {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        so = {}
    llm = LLM(model=args.llm, gpu_memory_utilization=args.gpu_mem, max_model_len=4096, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=3000, **so)
    try:
        outs = llm.chat(msgs, sp, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
    except TypeError:
        outs = llm.chat(msgs, sp, use_tqdm=True)

    verdict = {}
    for b, o in zip(batches, outs):
        txt = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.DOTALL)
        i, j = txt.find("{"), txt.rfind("}")
        try:
            for it in json.loads(txt[i:j + 1])["items"]:
                if it.get("term") in b:
                    verdict[it["term"]] = (it.get("category", "word"), (it.get("correct") or "").strip())
        except Exception:
            pass
    from collections import Counter
    cats = Counter(v[0] for v in verdict.values())
    with open(args.out_terms, "w", encoding="utf-8") as f:
        f.write("term\tcategory\tcorrect\tcount\tsegments\tbase_recall\tsplit\n")
        for r in rows:
            c, corr = verdict.get(r[0], ("unjudged", ""))
            f.write("\t".join([r[0], c, corr] + r[1:]) + "\n")
    keep = {t for t, (c, _) in verdict.items() if c in ("name", "tech")}
    n_in = n_out = 0
    with open(args.sentences, encoding="utf-8") as fi, open(args.out_sentences, "w", encoding="utf-8") as fo:
        for line in fi:
            n_in += 1
            r = json.loads(line)
            if r["term"] in keep:
                fo.write(line)
                n_out += 1
    print(f"judged {len(verdict)}/{len(terms)} terms: {dict(cats)}; sentences kept {n_out}/{n_in} -> {args.out_sentences}")
    print("typo examples:", [(t, v[1]) for t, v in verdict.items() if v[0] == "typo"][:12])
    print("junk examples:", [t for t, v in verdict.items() if v[0] == "junk"][:15])


if __name__ == "__main__":
    main()
