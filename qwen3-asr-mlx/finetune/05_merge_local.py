#!/usr/bin/env python3
"""Step 5: merge the Qwen + gpt-transcribe transcripts with a LOCAL open LLM via vLLM — no paid API.

Reads labels_raw.jsonl (from `04_pseudolabel.py --skip_llm`: fields qwen, gpt) and writes labels.jsonl
with text = merged transcript, using the same instructions as the API merge. Optionally compares the
result against a reference merge (e.g. the gpt-5.5 pilot) to validate the local model.

  python 05_merge_local.py --inp ~/data/gosim/full/labels_raw.jsonl --out ~/data/gosim/full/labels.jsonl \
      --yt_dir ~/data/gosim/yt --llm ~/models/Qwen3-30B-A3B-Instruct-2507 [--ref_merge pilot/labels.jsonl]
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, new_cjk_chars, read_jsonl, talk_info, write_jsonl  # noqa: E402

_spec = importlib.util.spec_from_file_location("pl", Path(__file__).parent / "04_pseudolabel.py")
_pl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pl)
MERGE_SYSTEM = _pl.MERGE_SYSTEM


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except json.JSONDecodeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yt_dir", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--no_structured", action="store_true", help="don't constrain output to the JSON schema")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ref_merge", default="", help="labels.jsonl with a trusted `text` to compare against")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (default: off, faster)")
    ap.add_argument("--max_model_len", type=int, default=4096)
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    if args.limit:
        rows = rows[: args.limit]
    meta = {t: talk_info(Path(args.yt_dir) / f"{t}.wav") for t in {r["talk"] for r in rows}}
    msgs = []
    for r in rows:
        title, desc = meta[r["talk"]]
        user = (f"演讲标题：{title}\n演讲简介：{desc[:400]}\n\nA（Qwen3-ASR）：{r['qwen']}\n\n"
                f"B（gpt-transcribe）：{r['gpt'] or r['qwen']}")
        msgs.append([{"role": "system", "content": MERGE_SYSTEM}, {"role": "user", "content": user}])

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.llm, gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
              enable_prefix_caching=True)
    t0 = time.time()
    kw = {} if args.think else {"chat_template_kwargs": {"enable_thinking": False}}
    sp_kw = {"temperature": 0.0, "max_tokens": args.max_tokens}
    if not args.no_structured:
        schema = {"type": "object", "properties": {"transcript": {"type": "string"},
                                                   "changes": {"type": "array", "items": {"type": "string"}, "maxItems": 8}},
                  "required": ["transcript", "changes"]}
        try:  # vLLM >= 0.11
            from vllm.sampling_params import StructuredOutputsParams
            sp_kw["structured_outputs"] = StructuredOutputsParams(json=schema)
        except ImportError:
            try:  # vLLM 0.6–0.10
                from vllm.sampling_params import GuidedDecodingParams
                sp_kw["guided_decoding"] = GuidedDecodingParams(json=schema)
            except ImportError:
                print("no structured-output support in this vLLM; relying on prompt + parser")
    try:
        outs = llm.chat(msgs, SamplingParams(**sp_kw), use_tqdm=True, **kw)
    except TypeError:  # older vLLM without chat_template_kwargs
        outs = llm.chat(msgs, SamplingParams(**sp_kw), use_tqdm=True)
    parsed_ok = 0
    for r, o in zip(rows, outs):
        c = parse_json(o.outputs[0].text)
        if c and c.get("transcript"):
            parsed_ok += 1
            r["text"], r["changes"] = c["transcript"], c.get("changes", [])
        else:
            r["text"], r["changes"] = r["qwen"], ["merge parse failed; kept Qwen"]
        r["source"] = "pseudo:merge-local"
        r["qwen_vs_merged"] = cer(r["text"], r["qwen"])
        r["new_chars"] = new_cjk_chars(r["text"], r["qwen"], r["gpt"] or "")
    write_jsonl(args.out, rows)
    el = time.time() - t0
    qm = [r["qwen_vs_merged"] for r in rows if r["qwen_vs_merged"] is not None]
    print(f"\n{len(rows)} segments merged in {el:.0f}s ({len(rows)/el:.1f}/s); JSON parsed {parsed_ok}/{len(rows)}; "
          f"changed {sum(qm)/len(qm):.1%} of Qwen chars; >3 invented CJK chars: {sum(1 for r in rows if r['new_chars'] > 3)}")
    if args.ref_merge:
        ref = {x["audio"]: x["text"] for x in read_jsonl(args.ref_merge)}
        d = [cer(ref[r["audio"]], r["text"]) for r in rows if r["audio"] in ref]
        d = [x for x in d if x is not None]
        print(f"vs reference merge: differs on {sum(d)/len(d):.1%} of chars over {len(d)} shared segments")


if __name__ == "__main__":
    main()
