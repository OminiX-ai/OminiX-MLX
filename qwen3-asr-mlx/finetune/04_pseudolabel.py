#!/usr/bin/env python3
"""Step 4 (pseudo-label route): label segments without human transcripts.

  A. Qwen3-ASR (local vLLM)            — verbatim, strong on code-switched tech terms
  B. OpenAI gpt-transcribe (API)        — comparable accuracy, different error profile
  C. LLM merge (API, JSON mode)         — resolves A/B disagreements with the talk title as context,
                                           fixes homophones/terms, forbidden to invent content

Writes labels.jsonl (same schema as segments.jsonl, `text` = merged transcript, plus qwen/gpt/changes
and disagreement rates). Resumable: already-labelled segments are skipped. Key read from --key_file.

  python 04_pseudolabel.py --segments .../segments.jsonl --out .../labels.jsonl --yt_dir ~/data/gosim/yt \
      --qwen_model ~/models/Qwen3-ASR-1.7B --key_file ~/.openai_key
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import cer, new_cjk_chars, read_jsonl, talk_info  # noqa: E402

MERGE_SYSTEM = (
    "你是中文技术演讲的转写校对员。给你同一段音频的两份 ASR 转写（A 和 B）以及演讲的标题和简介，输出最可能正确的逐字转写。\n"
    "规则：\n"
    "1. 逐字风格：保留口语、语气词（呃、嗯、啊）、口吃、重复和自我纠正，不润色、不改语序、不删减、不补全没说完的句子。\n"
    "2. 只在 A 与 B 不一致处做选择，或修正明显的同音字/术语/字母拼读错误（如 机械币→机械臂、思维量→思维链、h t t p→HTTP）。"
    "演讲标题/简介中出现的产品名、项目名、术语是强依据：若转写中出现发音相近的无意义词（如标题含 uni-app X 而转写为 优利差），应修正为标题中的写法。\n"
    "3. 严禁加入 A 和 B 中都不存在的词语。唯一例外：把明显的同音/近音误字改成正确的字（巨深智能→具身智能），"
    "或把字母拼读合并成缩写。如果你只是“觉得”说话人可能说了某个词，但 A 和 B 都没有，不要加。\n"
    "4. 无法判断时以 A 为准；若两者覆盖范围不同，以内容更完整的为准。\n"
    "英文术语保留英文。用 JSON 回答：{\"transcript\": \"...\", \"changes\": [\"...\"]}，"
    "changes 每条不超过 15 个字（如 \"币→臂\"），最多 6 条，不要解释理由。"
)


def post(url, key, timeout=120, json_body=None, files=None, data=None, retries=5):
    import requests
    for attempt in range(retries):
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=json_body, files=files,
                              data=data, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(2 ** attempt)
                continue
            return {"error": f"{r.status_code} {r.text[:200]}"}
        except Exception as e:  # network blip
            if attempt == retries - 1:
                return {"error": repr(e)}
            time.sleep(2 ** attempt)
    return {"error": "retries exhausted"}


def gpt_transcribe(key, path, model, language):
    with open(path, "rb") as f:
        r = post("https://api.openai.com/v1/audio/transcriptions", key,
                 files={"file": (Path(path).name, f, "audio/wav")},
                 data={"model": model, "language": language, "response_format": "json"})
    return r.get("text", ""), r.get("error")


def llm_merge(key, model, title, desc, a, b, reasoning_effort=""):
    user = f"演讲标题：{title}\n演讲简介：{desc[:400]}\n\nA（Qwen3-ASR）：{a}\n\nB（gpt-transcribe）：{b}"
    body = {"model": model, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": MERGE_SYSTEM}, {"role": "user", "content": user}]}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    r = post("https://api.openai.com/v1/chat/completions", key, json_body=body)
    if "error" in r:
        return a, ["LLM error: " + str(r["error"])], {}
    try:
        c = json.loads(r["choices"][0]["message"]["content"])
        return c.get("transcript") or a, c.get("changes", []), r.get("usage", {})
    except Exception as e:
        return a, [f"parse error {e}"], r.get("usage", {})


def run_api_stage(args, key):
    """Fill `gpt` for rows in --out that lack it. No GPU. Checkpoints the file every 500 completions."""
    import os
    rows = read_jsonl(args.out)
    todo = [r for r in rows if not r.get("gpt")]
    print(f"api stage: {len(todo)} of {len(rows)} rows need gpt-transcribe", flush=True)

    def checkpoint():
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, args.out)

    t0, errs, n = time.time(), 0, 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(gpt_transcribe, key, r["audio"], args.asr_model, args.iso_lang): r for r in todo}
        for f in as_completed(futs):
            r = futs[f]
            txt, err = f.result()
            errs += bool(err)
            if txt:
                r["gpt"], r["qwen_vs_gpt"] = txt, cer(r["qwen"], txt)
            n += 1
            if n % 500 == 0:
                checkpoint()
                el = time.time() - t0
                print(f"  {n}/{len(todo)} ({errs} errors, {n/el*60:.0f}/min, ETA {(len(todo)-n)/(n/el)/60:.0f} min)", flush=True)
    checkpoint()
    minutes = sum(r["duration"] for r in todo) / 60
    print(f"api stage done: {n} segments, {minutes:.0f} min audio, {errs} errors, {time.time()-t0:.0f}s; "
          f"ASR API ≈ ${minutes*0.006:.2f} (if billed like gpt-4o-transcribe) -> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yt_dir", required=True, help="dir with <talk>.info.json for titles")
    ap.add_argument("--qwen_model", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--key_file", default=str(Path.home() / ".openai_key"))
    ap.add_argument("--asr_model", default="gpt-transcribe")
    ap.add_argument("--llm_model", default="gpt-5.5")
    ap.add_argument("--reasoning_effort", default="low", help="for reasoning models; '' to omit")
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--iso_lang", default="zh")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--gpu_mem", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_llm", action="store_true", help="only A+B, text = Qwen")
    ap.add_argument("--stage", choices=["all", "qwen", "api"], default="all",
                    help="qwen: GPU pass only (writes qwen/text); api: fill `gpt` for rows lacking it, no GPU")
    args = ap.parse_args()
    key = Path(args.key_file).read_text().strip()

    if args.stage == "api":
        return run_api_stage(args, key)

    rows = read_jsonl(args.segments)
    if args.limit:
        rows = rows[: args.limit]
    done = {r["audio"] for r in read_jsonl(args.out)} if Path(args.out).exists() else set()
    rows = [r for r in rows if r["audio"] not in done]
    print(f"{len(rows)} segments to label ({len(done)} already done)")
    if not rows:
        return
    meta = {t: talk_info(Path(args.yt_dir) / f"{t}.wav") for t in {r["talk"] for r in rows}}

    # A. Qwen via vLLM
    from qwen_asr import Qwen3ASRModel
    asr = Qwen3ASRModel.LLM(model=args.qwen_model, gpu_memory_utilization=args.gpu_mem,
                            max_inference_batch_size=128, max_new_tokens=512)
    t0 = time.time()
    for i in range(0, len(rows), 128):
        res = asr.transcribe([r["audio"] for r in rows[i:i + 128]], language=args.language)
        for r, o in zip(rows[i:i + 128], res):
            r["qwen"] = o.text
    print(f"A. Qwen done: {sum(r['duration'] for r in rows)/(time.time()-t0):.0f}x realtime", flush=True)
    del asr
    if args.stage == "qwen":
        for r in rows:
            r["gpt"], r["text"], r["changes"], r["source"] = None, r["qwen"], [], "pseudo:qwen"
        with open(args.out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"stage qwen: appended {len(rows)} rows -> {args.out}")
        return

    # B. gpt-transcribe, parallel
    t0, errs = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = {ex.submit(gpt_transcribe, key, r["audio"], args.asr_model, args.iso_lang): r for r in rows}
        for n, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            r["gpt"], err = f.result()
            errs += bool(err)
            if n % 50 == 0:
                print(f"  B. {n}/{len(rows)} ({errs} errors)", flush=True)
    print(f"B. {args.asr_model} done in {time.time()-t0:.0f}s, {errs} errors", flush=True)

    # C. LLM merge, parallel
    usage_in = usage_out = 0
    if not args.skip_llm:
        t0 = time.time()
        with ThreadPoolExecutor(args.concurrency) as ex:
            futs = {ex.submit(llm_merge, key, args.llm_model, *meta[r["talk"]], r["qwen"], r["gpt"] or r["qwen"],
                              args.reasoning_effort): r for r in rows}
            for n, f in enumerate(as_completed(futs), 1):
                r = futs[f]
                r["text"], r["changes"], u = f.result()
                usage_in += u.get("prompt_tokens", 0)
                usage_out += u.get("completion_tokens", 0)
                if n % 50 == 0:
                    print(f"  C. {n}/{len(rows)}", flush=True)
        print(f"C. {args.llm_model} merge done in {time.time()-t0:.0f}s; tokens in/out {usage_in}/{usage_out}", flush=True)
    else:
        for r in rows:
            r["text"], r["changes"] = r["qwen"], []

    for r in rows:
        r["source"] = "pseudo:" + ("merge" if not args.skip_llm else "qwen")
        r["qwen_vs_gpt"] = cer(r["qwen"], r["gpt"]) if r["gpt"] else None
        r["qwen_vs_merged"] = cer(r["text"], r["qwen"])
        r["new_chars"] = new_cjk_chars(r["text"], r["qwen"], r["gpt"] or "")
    with open(args.out, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    minutes = sum(r["duration"] for r in rows) / 60
    qg = [r["qwen_vs_gpt"] for r in rows if r["qwen_vs_gpt"] is not None]
    qm = [r["qwen_vs_merged"] for r in rows if r["qwen_vs_merged"] is not None]
    print(f"\n{len(rows)} segments, {minutes:.0f} min audio. Qwen≠GPT on {sum(qg)/len(qg):.1%} of chars; "
          f"merge changed {sum(qm)/len(qm):.1%} of Qwen's chars; "
          f"segments with >3 CJK chars absent from both sources: {sum(1 for r in rows if r['new_chars'] > 3)}. "
          f"ASR API ≈ ${minutes*0.006:.2f}; LLM tokens {usage_in}/{usage_out}. -> {args.out}")


if __name__ == "__main__":
    main()
