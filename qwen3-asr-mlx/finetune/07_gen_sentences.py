#!/usr/bin/env python3
"""Step 7 (term training): write natural spoken-style Chinese tech-talk sentences that contain target
terms, with a local LLM via vLLM (structured JSON output). Input: termdata/synth_plan.tsv
(term, sentences, base_recall, segments). Output: JSONL {term, text, cooccur} ready for TTS.

  python 07_gen_sentences.py --plan termdata/synth_plan.tsv --out ~/data/termsynth/sentences.jsonl \
      --llm ~/models/Qwen3.8-27B
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

SYSTEM = (
    "你是一位中文技术大会的演讲者。请用自然的口语化中文写句子，像在台上讲话、答疑或访谈时说的话，"
    "可以带少量口语词（那么、其实、就是、然后），但不要加语气词“呃/嗯/啊”。"
    "每句必须完整包含指定术语，术语保持给定的英文/中文原文拼写（不翻译、不改大小写、不拆开）。"
    "句子长度 15–45 个字，句式和场景多样（介绍、对比、经验、提问、吐槽），术语出现在句子不同位置。"
    "用 JSON 回答：{\"sentences\": [\"...\", ...]}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--cooccur_frac", type=float, default=0.3, help="share of sentences that must also contain a second term")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    plan = [l.rstrip("\n").split("\t") for l in open(args.plan, encoding="utf-8")][1:]
    plan = [(t, int(n)) for t, n, *_ in plan if int(n) > 0]
    if args.limit:
        plan = plan[: args.limit]
    all_terms = [t for t, _ in plan]
    # one request per (term, batch of <=10 sentences) so JSON stays short and valid
    reqs = []
    for t, n in plan:
        left = n
        while left > 0:
            k = min(10, left)
            left -= k
            n_co = round(k * args.cooccur_frac)
            others = random.sample([x for x in all_terms if x != t], min(3, len(all_terms) - 1))
            user = (f"目标术语：「{t}」。请写 {k} 句不同的句子，每句都包含「{t}」。"
                    + (f"其中 {n_co} 句还要包含以下任一术语：{'、'.join(others)}。" if n_co else ""))
            reqs.append((t, k, others, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]))
    print(f"{len(plan)} terms, {sum(n for _, n in plan)} sentences requested in {len(reqs)} requests", flush=True)

    from vllm import LLM, SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        so = {"structured_outputs": StructuredOutputsParams(json={"type": "object", "properties": {"sentences": {"type": "array", "items": {"type": "string"}, "maxItems": 12}}, "required": ["sentences"]})}
    except ImportError:
        so = {}
    llm = LLM(model=args.llm, gpu_memory_utilization=args.gpu_mem, max_model_len=2048, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=900, **so)
    try:
        outs = llm.chat([m for *_, m in reqs], sp, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
    except TypeError:
        outs = llm.chat([m for *_, m in reqs], sp, use_tqdm=True)

    seen, kept, dropped = set(), [], 0
    for (t, k, others, _), o in zip(reqs, outs):
        txt = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.DOTALL)
        i, j = txt.find("{"), txt.rfind("}")
        try:
            sents = json.loads(txt[i:j + 1]).get("sentences", [])
        except Exception:
            dropped += k
            continue
        for s in sents:
            s = re.sub(r"^\s*\d+[.、)]\s*", "", str(s)).strip()
            if not (12 <= len(s) <= 70) or t not in s or s in seen:
                dropped += 1
                continue
            seen.add(s)
            kept.append({"term": t, "text": s, "cooccur": [x for x in others if x in s]})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} sentences ({dropped} dropped: missing term / length / duplicate / bad JSON) -> {args.out}")
    for r in random.sample(kept, min(8, len(kept))):
        print("  ", r["term"], "|", r["text"])


if __name__ == "__main__":
    main()
