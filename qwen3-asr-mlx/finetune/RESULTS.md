# Qwen3-ASR on GOSIM Chinese talks — what we tried and what worked (2026-10-30/31)

## Data
- GOSIM YouTube channel: 590 videos / 333 h; **261 Chinese talks, 146.2 h** (language-ID verified). No captions
  exist for any Chinese talk (manual or auto), so there were no reference transcripts.
- Segmented at pauses into 23,464 clips (mean 22.4 s). Every clip transcribed by **Qwen3-ASR-1.7B** (vLLM, H200)
  and **gpt-transcribe** (OpenAI API, ≈$53 for 146 h at the assumed $0.006/min; 38 min wall-clock).
- Labels = LLM merge of the two (Qwen3.8-27B, local, structured JSON; validated against a gpt-5.5 merge on a
  346-clip pilot: 2.4% char disagreement). 60% of clips unchanged; 2.0% of characters changed, overwhelmingly
  correct domain-term fixes (具身智能, 仓颉, 宇树, 鸿蒙, vLLM, OpenHarmony…). Residual defects removed before
  training: filler/stutter "cleaning", Chinese-numeral→digit edits, English-majority rows, >3 invented chars.
- Split by talk: train 118 h / 222 talks, dev 6 h, test 15–18 h / 26 talks.

## Baselines (base Qwen3-ASR-1.7B, greedy, our char-level normalization)
| Set | CER |
|---|---|
| KeSpeech test (31 h accented Mandarin, 9 regions, human labels) | 5.45% (Mandarin 2.70 … Jiang-Huai 9.26) |
| AISHELL-1 test (9.7 h, human labels) | 2.74% |
| GOSIM held-out vs merged labels | 1.1–1.8% (reference is Qwen-derived → biased low) |

## Fine-tuning runs (Qwen's official `qwen3_asr_sft.py`)
| Run | Recipe | Held-out GOSIM | KeSpeech | AISHELL-1 |
|---|---|---|---|---|
| 1–2 | upstream script as shipped | — | — | — |
| 3 | full params, lr 2e-5, 2 ep, context prompts | 1.77 → **2.64** | 5.44 → **5.84** | 2.74 → **2.91** |
| 4 | **audio encoder frozen**, lr 5e-6, 1 ep, no prompts, style-filtered labels | 1.08 → 1.62* | 5.45 → 5.44 | 2.74 → 2.69 |

Runs 1–2 died: OOM at batch 32 (fixed: 16×8), and an **upstream bug** — the collator masks
`labels[:, :prefix_len]` assuming right padding, but the Qwen3-ASR processor left-pads, so shorter clips were
trained to emit their chat prefix and hundreds of `<|audio_pad|>` tokens (loss started at 48). `patch_sft.py`
fixes the mask and adds `FREEZE_AUDIO=1`.

Run 3 regressed everywhere: digit-style drift from GPT-flavoured labels, weakened acoustic grounding
(fluent hallucinations; deletions ×1.8 on KeSpeech) from fine-tuning the encoder on noisy pseudo-labels,
truncation at Chinese→English switches (per-segment `language English` labels), learned filler removal.

Run 4 removed all of that and is **neutral**: on the 165 held-out clips where Qwen and gpt-transcribe
independently agreed (near-certain references) base 0.28% vs fine-tuned 0.30%; *the held-out "regression" is
reference bias toward the base model. **Conclusion: pseudo-labels that are 98% the model's own output cannot
teach it anything measurable; no teacher hears accented Mandarin better than Qwen3-ASR-1.7B itself.**
Improving dialect acoustics needs human-labelled dialect speech (e.g. the KeSpeech training split).

## What worked: context biasing at inference (now in the crate)
`transcribe_with_context` / `--keywords` / `--context` put names and domain terms in the prompt's system turn.
A/B with the Rust binary on 80 held-out clips (29 min):

| Condition | CER |
|---|---|
| no context | 3.02% |
| generic 30-term GOSIM list | 3.04% |
| **terms from the talk title + list** | **2.57%** (−15% relative) |

(80-clip sample. The full 2,935-clip measurement in *Per-talk keyword prompt at scale* below is the number to
quote: listed-term recall +10 points, whole-transcript CER +0.2 points.)

Relevance is what matters: generic lists do nothing; terms tied to the recording (title, abstract, agenda,
speaker list) fix the dominant error class — homophones of domain terms (机械币→机械臂). `gosim_terms.txt`
lists the 150 terms the base model most often mis-transcribes on GOSIM audio.

## Mixed Chinese/English content (2026-10-31)
- On 18,828 GOSIM segments: **Chinese-character CER 0.66% vs English-word error 13.2%** (55k words); 56% of segments are mixed.
  The problem is English tech terms, not Chinese: OpenHarmony, vLLM→"VM", SGLang, Dora, ChatGPT, API, MCP, Llama, WebAssembly, ROS.
- Run 4 (decoder-only SFT) raised recall of listed terms 85.6% → 88.5% (ChatGPT 80→96, OpenHarmony 54→79, WebAssembly 81→92)
  while neutral overall → targeted term training with real labels is the viable SFT route.
- Context prompt: title-derived terms −2% CER on 300 clips (−15% on a lucky 80-clip sample); generic lists *over-bias*
  (RISC-V → "Rust Five", Mac OS → "Memos") and raise English-word error; instruction phrasing ("write acronyms as CPU") hurts (3.61% vs 2.57%).
- ASCEND test (human-labelled code-switching, MER): forced `language=Chinese` 26.9% overall = zh 7.7 / **mixed 15.8** / en 94.2
  (pure-English speech gets *translated* under a forced Chinese prompt); auto language ID 22.7% = zh 9.4 / mixed 20.2 / en 61.9.
  → forced Chinese is the right default for mixed talks; an "auto"/English-guard mode is needed for all-English stretches.
- Term inventory (`termdata/`): 1,147 candidates with base-model recall → LLM-judged: 405 names, 318 tech terms, 191 words, 34 typos
  (升腾→昇腾, Chat GPT→ChatGPT, RHF→RLHF), 199 junk pairs. Blind spots: Zenoh/BigDL-LLM/ArkUI-X/Dora-rs 0%, vLLM 3%, Qwen 8%,
  SGLang 14%, 昇腾 14%, 宇树 30%, 具身(智能) 34–38%. 20% of terms held out for generalization tests.
- Training text: 7,664 clean synthetic sentences (Qwen3.8-27B, spoken register, exact spellings, 30% with co-occurring terms);
  16,270 real GOSIM segments carry training terms (Qwen missed one in 2,490); ASCEND train 6,472 utts / 6.9 h (zh+mixed) converted.
  Next: TTS synthesis (qwen3-tts-mlx), mix 35/15/50 with ASCEND and real replay, run-4 recipe, evaluate seen vs held-out term recall.

## Term training with synthetic speech (2026-11-02): did not beat the base model
Data: 7,664 Qwen3-TTS sentences from the term inventory (9 voices, 12.5 h; speed / reverb / coloured-noise /
band-limit augmentation; 3.9% dropped by a base-ASR round-trip check for truncated or garbled audio) + ASCEND
zh/mixed train (6.9 h) ± 17.5 h real GOSIM replay (train talks only). Decoder-only (audio encoder frozen), bs 16×8.

| Model | GOSIM pooled CER | EN-word err | term recall seen / held-out | ASCEND mixed MER | KeSpeech | AISHELL-1 |
|---|---|---|---|---|---|---|
| base Qwen3-ASR-1.7B | **1.73%** | **16.5%** | 83.6 / **86.9** | 15.7% | **5.44%** | **2.74%** |
| mixA: TTS + ASCEND + replay, lr 1e-5, 2 ep | 2.47% | 18.1% | **89.7** / 85.0 | 12.7% | 5.77% | 2.83% |
| mixA2: + English-heavy replay ×3, lr 5e-6, 1 ep | 2.48% | 18.3% | 87.6 / 84.3 | 14.2% | 5.71% | 2.85% |
| mixB: TTS + ASCEND, no replay, lr 1e-5, 2 ep | 3.15% | 25.3% | 83.4 / 78.1 | **12.1%** | 6.09% | 2.91% |

- Recall of the *trained* terms rises 6 points (昇腾 +83%, 具身智能 +70%, NAPI +57%, MLIR +50%, CUDA +44%), but
  held-out terms get worse in every run: the model memorises listed spellings, it does not get better at English terms in general.
- The CER regression is style drift learned from clean TTS labels (drops fillers 呃/嗯/啊, rewrites 的/他: ~80% of the
  extra edits) plus 6-7 clips that stop at long English stretches. It is already present at lr 5e-6 / 1 epoch, so it is not over-training.
- Real replay is required (mixB: CER 3.15%, KeSpeech 6.09%). ASCEND mixed improves in all runs (15.7 → 12-14%).
- Pitfalls fixed on the way: the round-trip filter must compare *normalised* text and ignore the target terms
  (first version dropped 40% of clips for "Rust SBI" vs "RustSBI"); report *pooled* CER, the mean of per-clip CER is
  dominated by one-character clips (a context-echo on a "嗯。" clip scores 225).
- ~~Verdict: SFT on synthetic term speech is closed too.~~ **Wrong, see the next section**: the GOSIM test reference was
  built from the base model's own output, so it punished every change of style. Judged by GOSIM's own subtitles, the
  fine-tuned models are better than the base on every metric.

## Per-talk keyword prompt at scale (2026-11-03): all 2,935 held-out clips, 26 talks
Keyword list in the system turn (`keywords_prompt`), echo guard on (see below). Lists are either *realistic*
(terms found in the talk's YouTube title + description: 2-22 items per talk, 56% of which actually occur in the talk)
or *oracle* (name/tech terms that occur in the talk's reference, ≤ 40: an upper bound).

| Keyword list | Prompt style | pooled CER | EN-word err | term recall seen / held-out |
|---|---|---|---|---|
| none | | **1.74%** | **16.5%** | 83.7 / 86.5 |
| realistic (title + description) | bare comma list | 1.96% | 18.8% | 85.6 / 82.1 |
| realistic | Chinese sentence (crate default) | 2.10% | 20.1% | 85.2 / 81.4 |
| realistic | bilingual instruction ("英文部分请按英文原文转写") | 2.10% | 20.1% | 84.8 / 78.8 |
| oracle | Chinese sentence | 2.09% | 17.8% | **91.3 / 89.4** |
| oracle | bare comma list | 2.12% | 19.9% | 89.9 / 89.8 |
| one global 60-term list (terms the base gets wrong most) | Chinese sentence | 2.68% | 21.5% | 85.0 / 76.6 |

Split by whether a term was *in the realistic list* (bare style): **listed terms 86% → 96% recall** (1,409 occurrences;
misses −70%), unlisted terms 83% → 80% (2,872). Per talk, where the description names the product the gain is large:
LLaMA Factory 50 → 100%, Dora 60 → 96%, MemOS 75 → 99%, Cocos/OpenHarmony 66 → 88%, ArkWeb 83 → 100%.

- The CER cost (+0.2 to +0.4) comes from *having* a system prompt, not from the list: the largest talk (1,019 clips)
  got the list "AI, GOSIM" and still went 1.81 → 1.99%. The model changes fillers and occasionally drops or translates
  a whole English sentence under a Chinese prompt; the bilingual instruction does **not** fix that (EN-word error rises).
- Any list biases *away* from unlisted terms (the global list: held-out 86.5 → 76.6%). Only prompt with terms that belong to the recording.
- Echo guard: on near-silent clips the model prints the keyword list back (4 of 2,935). The crate now detects this
  (`is_context_echo`) and re-transcribes the clip without context; it never fired on real speech in 2,935 unprompted clips.
- **Recommendation:** per-talk lists from title / abstract / speaker names, bare list style, ≤ ~15 items, only when real
  terms are available. Judged by the organiser subtitles (next section) the prompt is worth +5.7 points of term recall on
  the base model, less than fine-tuning (+8) but needs no training; the two should stack (not yet measured).

## Re-evaluation against GOSIM's own subtitles (2026-11-03): fine-tuning does help
The test labels (merged Qwen + gpt-transcribe + LLM) are biased toward the base model: when the fine-tuned model writes
`AGI` and the label copied Qwen's `A G I`, the correction counts as an error. An independent reference exists: the
Hangzhou 2025 / GOBI recordings carry organiser-made bilingual subtitles burned into the picture. `12_ocr_subtitles.py`
recovers them (Apple Vision OCR on the bottom band, 2 fps; `13_score_subs.py` scores per talk on concatenated text, so
cue timing does not matter). 16 of the 26 test talks have a Chinese subtitle track (the China 2024 videos carry an
English translation only): 141,298 reference characters, 1,467 term occurrences. Subtitles drop fillers and stutters, so
absolute CER is high for every system; the ordering is what counts (CER no-filler removes 呃/嗯/啊 and repeats on both sides).

| Model | CER | CER no-filler | EN-word err | EN-char err | term recall seen / held-out |
|---|---|---|---|---|---|
| base Qwen3-ASR-1.7B | 16.27% | 14.18% | 55.2% | 28.0% | 83.3 / 91.2 |
| gpt-transcribe (OpenAI) | **15.62%** | 14.76% | **46.6%** | 28.8% | 87.2 / 91.2 |
| **mixA** (TTS + ASCEND + replay, lr 1e-5, 2 ep) | 16.01% | 14.00% | 48.3% | **26.9%** | **91.0** / 91.2 |
| mixA2 (lr 5e-6, 1 ep) | 15.94% | **13.91%** | 47.5% | 27.3% | 88.4 / 91.2 |
| mixB (no replay, 14-talk run) | 16.94% | 14.64% | 50.4% | 28.1% | 88.7 / 91.2 |
| base + per-talk keywords (title + description) | 16.18% | 14.09% | 52.1% | 27.1% | 88.8 / 89.5 |
| base + per-talk keywords (oracle list, 14-talk run) | 16.70% | 14.47% | 52.0% | 26.7% | 93.5 / 93.0 |

- **Fine-tuning is a net gain**: mixA cuts English-word errors by 12% relative and lifts term recall 83 → 91% with no
  CER regression (slightly better). The only real cost is the human-labelled Mandarin benchmarks (KeSpeech 5.44 → 5.77,
  AISHELL-1 2.74 → 2.83). mixA beats mixA2 on terms and on ASCEND mixed (12.7 vs 14.2) at the same CER, so **mixA is the pick**
  (exported: `~/.OminiX/models/qwen3-asr-1.7b-termftA-8bit`; verified in the crate: ROS二→ROS2, A G I→AGI, Open Harmony→OpenHarmony,
  Ark Web→ArkWeb).
- The held-out column (57 occurrences) is too small to say anything about unseen terms.
- **gpt-transcribe vs Qwen** (the user's question): judged by the subtitles, gpt is better on English words and terms
  (46.6 vs 55.2; 87.2 vs 83.3) and worse on Chinese content (no-filler CER 14.76 vs 14.18; per segment Qwen is closer in
  448, gpt in 246; where the two disagree the subtitle has Qwen's wording 578 times and gpt's 271). gpt's typical errors are
  Chinese homophones (一端开发→异端开发, 马丁→马天, 上游社区→上云社区); 977 of its "omissions" are fillers and stutters the
  subtitle drops too, i.e. style, not errors. **The fine-tuned Qwen now beats gpt on terms (91.0 vs 87.2) and matches it on
  English words while keeping the better Chinese.**
- Lesson, written down so it is not repeated: never score a model against a reference derived from that model's own
  output. The subtitle reference lives in `~/.OminiX/data/gosim_subs/` (`*.frames.jsonl` raw OCR, `*.cues.jsonl` cues,
  `score_all.txt`, `threeway_all.txt`).

## Round 3 (2026-11-03): context-distilled real speech does not beat mixA; fine-tune + keyword prompt stacks
The 121 h of train-talk audio were re-downloaded from YouTube and re-cut at the labels_raw timings (`14a_cut_segments.py`),
then labelled by the base model *with* each talk's keyword list (`14_distill_labels.py`: prompted output accepted only
when it agrees with the unprompted output outside Latin spans, no English→汉字, no split/re-cased terms; 90% accepted,
4,094 segments with corrected term spellings; otherwise the merged label). mixC = 117 h distilled GOSIM + the mixA
TTS/ASCEND rows; mixC2 = 30 h of it + TTS ×2 (mixA's ratio). Judged by the organiser subtitles (16 talks):

| Model | CER no-filler | EN-word err | EN-char err | term recall seen / held-out | KeSpeech | AISHELL-1 |
|---|---|---|---|---|---|---|
| base | 14.18% | 55.2% | 28.0% | 83.3 / 91.2 | 5.44 | 2.74 |
| base + per-talk keywords | 14.09% | 52.1% | 27.1% | 88.8 / 89.5 | | |
| mixA | 14.00% | 48.3% | 26.9% | 91.0 / 91.2 | 5.77 | 2.83 |
| mixC (117 h distilled real + synth, 2 ep) | 14.07% | 52.1% | 27.3% | 89.3 / 87.7 | 5.73 | 2.86 |
| mixC2 (30 h distilled real + TTS ×2, 2 ep) | 14.08% | 52.5% | 27.4% | 89.4 / 86.0 | 5.81 | 2.83 |
| mixD (96 h merged-label real + TTS ×2, numbers spelled out, 2 ep) | 14.02% | 49.1% | 27.2% | 89.6 / 89.5 | 5.71 | **2.78** |
| mixE (mixA + 260 targeted TTS sentences ×2, spoken forms for TTS) | 14.00% | 48.5% | 27.2% | 90.6 / 87.7 | 5.77 | 2.82 |
| mixF (mixA + 2,015 targeted TTS sentences: 44 terms × ~40, Qwen3.8-27B-written, spoken forms) | 13.98% | 48.4% | 26.8% | 91.1 / 91.2 | 6.00 | 2.84 |
| **mixA + per-talk keywords** | **13.90%** | **46.0%** | **26.3%** | **93.6** / 91.2 | | |

- Five data variants later (mixA, mixC, mixC2, mixD, plus mixA2/mixB), **mixA is still the best single model**: neither
  117 h of context-distilled real speech, nor 96 h of merged-label real speech, nor TTS ×2, nor spelling numbers out
  in the labels moved term recall above 91% or KeSpeech back to 5.44 (mixD: 5.71; its digit habit on KeSpeech is not
  explained by digits in the labels, only 144 of 36k labels had any). Diminishing returns; training stopped here.
- **Targeted sentence injection (mixE)**: on three real talks outside the test set the mixA model had systematic misses
  the subtitles never measure (RISC-V → "Rust Five" ×5, eBPF, Cranelift, dynasm, Safari, BTB; Zino, SeaORM; RcuCell,
  TechEmpower). The TTS round-trip log showed why: Qwen3-TTS read "RISC-V" as "R C V" and "rustc" as "Roast", so the
  model never heard the spoken forms. 260 new sentences for 44 terms (`termdata/sentences_extra.jsonl`, with a `spoken`
  form the TTS reads while the label keeps the written form, via `09_make_tts_manifest.py --id_prefix tx`) repeated ×2
  on top of mixA: benchmark unchanged (those terms do not occur in the subtitled talks), on the JIT talk "Rust Five" 5 → 3,
  RISC-V 2 → 3, Cranelift/dynasm/Option recovered once each; Wasmer/JIT/Zino unchanged. A real but small effect: ~8
  sentences per term is not enough to override a bias; dozens per term with several spoken variants would be needed.
- **Scaling the injection to ~40 sentences per term (mixF)** did not fix the systematic confusion either: on the JIT talk
  "Rust Five" stays at 5 (mixA 5, mixE 3), RISC-V 2; eBPF/Cranelift/BTB recover 1-2 occurrences each, SeaORM still 0, and
  the extra 3 h of clean TTS cost KeSpeech 0.23 (5.77 → 6.00). mixE or mixA remain the models to ship; term lists at
  inference are the lever for talk-specific names.
- **Regression check (2026-11-03)**: per-talk scores of mixE vs base on the 16 subtitled talks (`13_score_subs.py --dump`
  + a per-talk re-score): CER-no-filler better on 13 talks, worse on 3 by at most 0.19 points (noise on 4-7k-char talks);
  EN-word error better on 12, worse on 3, where the "loss" is the subtitles writing "Open Harmony" as two words while the
  model writes "OpenHarmony" (EN-char error and term recall are not worse on any talk). Character diffs of base vs mixE on
  the three RustChinaConf demo talks (no Chinese subtitles there: 2025 videos carry an English translation line only, the
  2020 video none) show ~65% of change spans are filler/stutter edits, the rest mostly corrections (锻炼→断链, 预循环器→
  运行环境, 过程红→过程宏, 站上替换→栈上替换, 资金→资源, 花屏男→跨平台, Circle→SQL, 漏的→Node, Tech in Power→TechEmpower,
  8 spellings of Wasmer fixed ×20). Real regressions are concentrated in the JIT talk and share one pattern, trained-term
  over-triggering and a Rust bias: Safari→Starry, BTB→BTP ×2, eBPF→EPF, Wasmtime→"Wasmer Time" ×2, 二浪(Erlang)→RustLang,
  二进制翻译器→RISC-V翻译器, PMP dropped ×2, 内联缓存→内存缓存; plus 潘赞→潘子 (ORM talk), data mapper→data map, SQLite→Circle
  Lite, weak count→v count. About 1 regression per 5 corrections on the JIT talk, fewer elsewhere; none on the 16 GOSIM talks.
- Six times more real speech did not help: the term signal lives in the term-dense synthetic rows (half of mixA, 13% of
  mixC) and the distilled corrections are too sparse to replace it; the extra real speech did not protect KeSpeech either.
- **Fine-tuning and the prompt stack**: mixA with realistic per-talk lists (YouTube title + description) is the best
  configuration on every subtitle metric, beats gpt-transcribe on English words (46.0 vs 46.6) and terms (93.6 vs 87.2),
  and keeps the base model's Chinese. This is what to ship: `qwen3-asr-1.7b-termftA-8bit` + `--keywords` per recording.
- mixA's remaining misses (124 of 1,355) are a few names said with Chinese phonology: Llama / LLaMA Factory (13/30, 13/23),
  MemOS 8/40, RAG 7/30, NUMA 5/8, 具身(智能) 5/44; the prompt recovers most of those.

## Subtitle reference audit and shipped-crate check (2026-11-29)
The subtitle reference is independent of the models but not clean. An audit of the 16 talks' cues found artifacts that
add error to every system alike:
- 3.9% of the reference characters are OCR re-reads, the same subtitle line read twice with small differences (由/宙,
  AGl/AGI): about 2.5 points of CER-nf for every system.
- Latin OCR confusions: "Al" ×42 for AI, AGl, GOSIN/GOSI for GOSIM.
- In z7D3h_15-eU a GOSIM logo in the shot was read as a second line and merged into 99 cues; no system outputs it.
- Compounds split by the subtitler ("Web Assembly", "Open Harmony"), and Arabic digits where the models write Chinese
  numerals (about 0.4 points of CER for the Qwen models).

`22_score_subs_clean.py` (+ `numnorm.py`) removes these in cumulative levels: `raw` is exactly `13_score_subs.py`;
`dedup`, `ocrfix` and `logo` edit only the reference; `join` and `num` normalise both sides the same way. It also reports
MER (CJK characters + English words, the usual code-switch WER). Box (bf16) runs, raw → cleaned (`num` level):

| System | CER-nf | MER-nf | EN-word err | term recall (seen) |
|---|---|---|---|---|
| base | 14.18 → 10.99 | 13.28 → 10.12 | 55.2 → 52.1 | 83.3 → 85.1 |
| base + per-talk keywords | 14.09 → 10.88 | 13.25 → 10.04 | 52.1 → 48.4 | 88.8 → 90.4 |
| mixA | 14.00 → 10.79 | 13.09 → 9.91 | 48.3 → 44.2 | 91.0 → 92.7 |
| **mixA + per-talk keywords** | **13.90 → 10.69** | **13.07 → 9.87** | **46.0 → 41.7** | **93.6 → 95.0** |
| gpt-transcribe | 14.76 → 11.88 | 13.70 → 10.92 | 46.6 → 42.5 | 87.2 → 89.0 |

- The ranking is the same at every cleanup level.
- Hand check of 60 random English-touching error events of mixA + keywords against the cleaned reference:
  - 17 number formatting.
  - 13 real recognition errors: Rerun → Rust/rora, NUMA → 六, LLaMA Factory → "的factory" even with the keyword, ARM → LM,
    Mobileye → MobileAI, 小忆 → 小e, Arduino/JavaScript dropped, one English phrase dropped.
  - 2 format errors (ROS 二, DeepSeek 三).
  - 9 subtitle errors where the model is right (朵儿s for Dora-rs, 肉丸master, authentieity, antropic, ...).
  - 14 subtitle editing (English dropped or translated, 雷达 for LiDAR, condensed speech).
  - 3 banner/OCR noise, 2 unclear.
- So about a third of the non-number events are the model's, and the true English-word error of the shipped system
  is well below the 42% that even the cleaned reference shows.

**Shipped crate path.** `qwen3-asr-mlx/examples/batch_transcribe.rs` runs the crate's
`transcribe_samples_with_context_and_config` over a manifest with one model load. It uses `SamplingConfig::default()`:
repetition penalty, token budget, and the echo guard when keywords are given. Run on the 1,232 test clips of the 16
subtitled talks (MacBook with other jobs running, 6-7× realtime; hyps and manifests in
`~/.OminiX/data/termtrain_logs/crate_8bit/`), raw / cleaned:

| System | CER-nf | MER-nf | EN-word err | term recall (seen) |
|---|---|---|---|---|
| crate base (mlx-community 8-bit) | 14.27 / 11.09 | 13.35 / 10.17 | 55.0 / 52.1 | 82.6 / 84.4 |
| box base (bf16) | 14.18 / 10.99 | 13.28 / 10.12 | 55.2 / 52.1 | 83.3 / 85.1 |
| **crate termftA-8bit + per-talk keywords** | **13.99 / 10.78** | **13.17 / 9.97** | **46.6 / 42.3** | **93.8 / 95.3** |
| box mixA + per-talk keywords (bf16) | 13.90 / 10.69 | 13.07 / 9.87 | 46.0 / 41.7 | 93.6 / 95.0 |

- 8-bit costs about 0.1 point of CER on both models. English-word error and recall move by noise:
  - 42-43% of clips are identical.
  - The fine-tuned run's per-talk English errors vs the box: 6 better, 7 worse, 3 tied.
- No guard fired: 0 echo hits, 0 length-guard hits, 0 errors.
- The fine-tune + keyword gain reproduces on the shipped path: English-word error 55.0 → 46.6 (cleaned 52.1 → 42.3),
  term recall 82.6 → 93.8.
- Against gpt-transcribe, the shipped build is level on English words (46.6 vs 46.6; cleaned 42.3 vs 42.5). It is
  clearly better on Chinese (cleaned MER-nf 9.97 vs 10.92) and on terms (95.3 vs 89.0).
- Published (2026-12-01): the termftA weights as [`MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit`](https://huggingface.co/MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit),
  with an `eval/` folder: clip timings, keyword lists, OCR'd subtitles and the six transcript sets of both tables.
  `22_score_subs_clean.py --segments segments.jsonl --cues subtitles --terms terms_judged.tsv` on that folder
  reproduces both tables exactly. The crate code ported onto upstream main (batched decode, MLX 0.32) gives
  byte-identical transcripts on a 308-clip sample.

## Wenzhounese → Mandarin text (2026-11-04): first dialect model

Goal: a per-dialect variant of the crate model for 温州话 (Wu, Oujiang), output = Mandarin text like TV subtitles. No public
corpus exists (WenetSpeech-Wu has 0.3% Wenzhou and an empty HF repo), so the training data was built from the news show
《百晓讲新闻》 (温州电视台, YouTube playlist, 368 unique episodes, 2020-21): burned-in Mandarin subtitles OCR'd with Apple
Vision (`12_ocr_subtitles.py`, 2 fps, bottom 16%, left-anchored lines only, per-cue majority vote), cut into ≤20 s clips
at pauses (`20_cues_to_segments.py`; weather tickers, credits, scrolling notices and single-caption flickers dropped),
labels proofread by Qwen3.8-27B for OCR 形近字 only (`20b_clean_labels.py`: 31% of labels touched, all genuine
申→中 目→日 晶→品 井→并 肉→内 自→白 合→台). Split by episode.

| split | clips | hours | episodes |
|---|---|---|---|
| train | 24,587 (20,785 after dropping single-caption clips < 5 s) | 86.7 (83.7) | 330 |
| dev | 588 | 2.2 | 8 |
| test | 2,285 | 8.2 | 30 |
| **train, wz_sft2** (run 4): + 《温州闲事婆和事佬》 265 eps (dispute-mediation show, spontaneous dialogue) + 128 more 百晓 2021H2 eps from channel UCBkOmk6mFJy5rCQ2DQI18dg; same OCR settings; `--keep_split` keeps dev/test byte-identical | 46,785 (38,497 filtered) | 159.6 (153.3) | 722 |

(The second download round was blocked by YouTube's bot check on both the Mac and the box IP after ~190 episodes; the
last 200 came from 8 Mac minis in parallel, 25 each, 0 errors. New labels proofread by 20b: 22% touched.)

Training: mixW = Wenzhou train + the mixA replay (35.8 h GOSIM/term-TTS/ASCEND), **audio encoder unfrozen**, batch 128.

| run | lr / epochs | Wenzhou test CER (all / no single-caption < 5 s / clips ≥ 15 s) |
|---|---|---|
| base Qwen3-ASR-1.7B (zero-shot) | – | 89.8 / 87.3 / 87.4 |
| mixW ckpt-642 (epoch 2) | 1e-5 / 2 | 48.6 / 44.2 / 40.0 (loss flat at 7.4 from epoch 0.5) |
| mixW2 ckpt-291 | 2e-5 / 3 | 44.3 / 39.2 / 33.8 |
| **mixW2 ckpt-582 (epoch 2)** | 2e-5 / 3 | **40.9 / 35.7 / 32.8** (median clip 33.3) |
| mixW2 ckpt-873 (epoch 3) | 2e-5 / 3 | 41.8 / 36.8 / 32.1 |
| mixW3 ckpt-262/524/786 (train minus clips whose self-CER ≥ 50%, 70.9 h) | 2e-5 / 3 | 43.9 / 39.0 / 34.5 → 41.4 / 36.3 / 32.9 → 41.1 / 36.1 / 32.7 |
| mixW4 ckpt-429 (wz_sft2: 153.3 h, 722 eps, 429 steps/epoch) | 2e-5 / 3 | 53.2 / 36.0 / 32.3 |
| **mixW4 ckpt-858 (epoch 2)** | 2e-5 / 3 | 44.5 / **34.1 / 30.8** (median clip 31.8; pooled CER 33.3 / 31.6 / 30.0 vs mixW2-582 34.4 / 33.4 / 32.1) |
| mixW4 ckpt-1287 (epoch 3) | 2e-5 / 3 | 44.3 / 34.5 / 31.4 |
| mixW5 ckpt-853 (wz_sft3_c: 321.6 h, 1,478 eps, 853 steps/epoch) | 2e-5 / 3 | 39.1 / 33.2 / 30.3 |
| **mixW5 ckpt-1706 (epoch 2, exported)** | 2e-5 / 3 | 39.4 / **32.5 / 29.3** (median clip 30.1; pooled CER 31.2 / 30.0 / 28.5) |
| mixW5 ckpt-2559 (epoch 3) | 2e-5 / 3 | 39.4 / 32.2 / 29.1 (median 29.8; pooled 31.1 / 29.8 / 28.4) |
| mixW6 ckpt-1320 (wz_sft3_c batches 1+2: 560.1 h, 2,307 eps, 1,320 steps/epoch) | 2e-5 / 3 | 39.7 / 33.3 / 29.4 |
| **mixW6 ckpt-2640 (epoch 2)** | 2e-5 / 3 | 39.2 / **32.1 / 28.5** (median clip 29.6; pooled CER 30.6 / 29.3 / 27.8) |
| mixW6 ckpt-3960 (epoch 3) | 2e-5 / 3 | 40.7 / 31.5 / 28.5 (median 29.2; pooled 30.8 / 29.1 / 27.7) |

- **Run 4 (2× data) reads as worse on the "all" column and better everywhere else** — both are real. Every speech subset
  improved (no-single-caption 35.7 → 34.1, ≥ 15 s 32.8 → 30.8, pooled 34.4 → 33.3, median 33.3 → 31.8, clip-mean with
  CER capped at 100% 38.6 → 37.8; by duration 5–10 s 42 → 41, 10–15 s 36 → 35, ≥ 15 s 33 → 31; 22 of 30 test episodes
  better). The whole 3.6-pt loss on "all" sits in the 318 single-caption clips < 5 s (on-screen captions, usually no
  speech): clips with CER > 100% went 81 → 109 and now contribute 11.5 pt of the clip-mean (5.9 for mixW2), because on
  non-speech audio the bigger model hallucinates whole news sentences — 8 of them COVID bulletins (「10月1日0时至24时，温州市
  报告新增本土确诊病例1例」) learned from the 2021H2 episodes; < 3 s clips went 92% → 164% mean CER. The "no single-caption
  < 5 s" column is therefore the headline number from now on, and the crate needs a non-speech guard for this model
  (VAD / energy gate, max tokens by duration, repetition penalty) — the box path has no such guard either. Simulated on
  the dump: collapsing loops alone does nothing (44.5 → 44.4), but capping the output at 7 chars per second of audio
  (+6; subtitles run median 4.1, p99 6.6 chars/s) brings "all" to 41.0 = mixW2's raw number, with the speech subsets
  untouched (34.1) — so a duration-proportional max-token limit is the cheap guard to put in the crate.
  Train loss plateaus higher (6.0–6.2 vs 5.3: the new shows are harder/noisier), dev loss is lower (0.578 vs 0.590).
  Epoch 2 is again the best checkpoint; epoch 3 adds hallucinations (3–5 s bucket 57% → 72%) without helping speech.
  Raw KeSpeech 13.8–14.8 / AISHELL 6.4–7.0 (mixW2: 11.5–12.0 / 5.0–5.6). Digit-free, ckpt-858 / 1287: KeSpeech 11.84 / 12.21
  (base 5.49, mixW2-582 8.84; Northeastern 22.3 vs base 12.8, Jiang-Huai 17.6, Mandarin 5.25 vs ~3.9), AISHELL 3.91 / 3.84
  (base 2.82, mixW2-582 3.17) — **the accented-Mandarin regression grows with the dialect hours** (+3 pt per doubling,
  clean Mandarin +0.7). Fine for a dedicated Wenzhou model; a general model would need `AUDIO_LR_SCALE` < 1 or more
  Mandarin replay (the replay is still the fixed 35.8 h mixA set, now only 19% of the mix vs 30% in run 2).
  GOSIM terms ckpt-858: recall seen 90.3 / held-out 83.2, EN-word err 20.3, pooled CER 3.11 — same band as mixW2.
  New-episode label fit by show (600 new train clips per show scored by mixW2-582, which never saw them): 百晓 2021H2
  pooled 35.4 / median 34.4 / 28.7% of clips ≥ 50% CER — same as the test set (34.4 / 33.3); 闲事婆和事佬 39.3 / 37.5 /
  33.7% — its subtitles are ~4 pt further from the speech (spontaneous dialogue is condensed harder: 「我尤其买的，这个他
  承认，第二个啊，就是四万五不包括什么」→ 字幕「这个他承认的，第二个不包括后期」), noisier but still usable; mixW4-1287
  scores its own training sample at median 29.6–30.0, so 3 epochs do not memorise the labels.

- **Run 5 (2026-11-05, 2.1× run 4's hours): better on every subset and on 29 of 30 test episodes.** Data = run 4's
  proofread train + batch 1 of the second fleet run (766 new episodes: 454 Dailymotion `rkelong` 2011–13 at 240p + 312
  华人街 YouTube 2016–19; 54,221 rows / 168.4 h after the single-caption < 5 s drop; 20b proofread touched 25%, all
  形近字 fixes of the TV font: 溫→温 繳→缴 淡→谈 汤→场 井→并) → 92,718 rows / 321.6 h / 1,478 episodes, the 35.8 h replay
  now 10% of the mix; 853 steps/epoch, 3 epochs, 5.5 s/step on the H200 (3.9 h). Same test set as before.
  Headline (no single-caption < 5 s) 34.1 → 32.5, ≥ 15 s 30.8 → 29.3, pooled 33.3 → 31.2, median 31.8 → 30.1, per-talk
  median gain 2.1 pt (worst run-4 episode vcY9Cbq4zog 36.9 → 30.7); Mandarin-interviewee clips (157 clips the base model
  reads < 30%) 14.8 → 11.9. "All" 44.5 → 39.4 because the short-clip hallucinations shrank (< 3 s bucket 164% → 110% mean
  CER, clips > 100% 57 → 45) — still needs the crate guard. Mandarin benches did **not** regress further with the extra
  168 h, they recovered a little: KeSpeech raw 14.42 → 13.17, digit-free 11.84 → 10.64 (Northeastern 22.3 → 20.0,
  Southwestern 17.3 → 14.9, Zhongyuan 9.1 → 8.2, Beijing 9.4 → 10.6, Mandarin 5.25 → 5.60); AISHELL raw 6.64 → 6.62,
  digit-free 3.91 → 3.80. GOSIM terms unchanged (recall seen 89.8 / held-out 83.2, EN-word err 21.1, pooled 3.31).
  Epoch 2 vs 3 are within 0.3 pt on every Wenzhou subset; epoch 3 is better on KeSpeech digit-free (10.23) but worse on
  AISHELL (4.16) and adds < 3 s hallucinations (45 → 49 clips > 100%), so ckpt-1706 is the export. Epoch-1 train loss is
  higher than run 4's (8.3 vs 6.9: 240p OCR labels are noisier) and again said nothing about the test result.
  Batch 2 (the 842 bot-blocked YouTube ids, 439 h raw) is still downloading at YouTube's pace (~65/h over 8 IPs, each IP
  blocked ~2 h after every 16–20 videos) and goes into run 6 = everything.
- **Run 6 (2026-11-05, 1.74× run 5's hours = everything downloaded): a smaller further gain on every speech subset.**
  Data = run 5's train + batch 2 of the second fleet run (the 832 bot-blocked YouTube ids that the retry run recovered:
  59,775 rows / 238.4 h after the single-caption < 5 s drop; 20b proofread touched 12.5%) → 152,493 rows / 560.1 h /
  2,307 episodes, the 35.8 h replay now 6% of the mix; 1,320 steps/epoch, 3 epochs, 5.4 s/step (5.9 h). Same test set.
  Headline (no single-caption < 5 s) 32.5 → 32.1 (epoch 2) / 31.5 (epoch 3), ≥ 15 s 29.3 → 28.5 / 28.5, pooled 31.2 →
  30.6 / 30.8, median 30.1 → 29.6 / 29.2. Per episode vs mixW5-1706: epoch 2 better on 25 of 30 (paired clips 743 better /
  556 worse / 668 identical), epoch 3 on 23 of 30 (775 / 550 / 642); epoch 3 vs epoch 2 directly: 404 / 354 / 1,209
  identical, mean −0.56 pt, median 0 — the two epochs differ on a fifth of the clips. Returns are diminishing: run 5's
  doubling bought 1.6 pt on the headline subset, this 1.74× bought 0.4–1.0. Mandarin-interviewee clips 11.9 → 12.0 /
  12.4 (flat). Short-clip hallucinations: epoch 2 like run 5 (< 3 s bucket 111% mean CER, 50 clips > 100%), epoch 3
  worse (139%, "all" 40.7, one 1.6 s phone-number caption becomes a list of 3-digit numbers) — still the crate guard's job.
  Mandarin benches improved again rather than regressing: KeSpeech raw 13.17 → 13.46 / 13.11, digit-free 10.64 → 10.46 /
  10.11 (Mandarin 5.60 → 5.58, Lan-Yin 12.7 → 12.9 / 12.6, Northeastern 20.0 → 28.6 / 24.2 — that group swings ±4 pt
  between checkpoints of the same run, it is noise); AISHELL raw 6.62 → 5.61 / 5.49, digit-free 3.80 → 3.02 / 3.05
  (base 2.82) — the clean-Mandarin regression is almost gone. GOSIM terms are the one loss: recall unchanged (seen 89.7 /
  89.8, held-out 82.5) but EN-word err 21.1 → 24.3 / 25.1 / 26.1 and pooled CER 3.31 → 3.79 / 3.96 / 4.08 across epochs
  1 / 2 / 3 — English inside Chinese speech is being diluted as the replay share falls (30% in run 2 → 6% now); more
  English/term replay if that matters for this model. Epoch-1 train loss ≈ run 5's (8.1–8.8), dev loss 0.560 vs 0.572.
  ckpt-2640 (epoch 2) is the export: on the Mac 8-bit path the two epochs tie on speech (next bullet) and epoch 3 only adds
  hallucinations and 1 pt of EN-word error.
- Self-consistency cleaning (score the train set with mixW2 ckpt-582, drop the 18% of clips with CER ≥ 50%, i.e. the
  clips whose subtitle is a rewrite of what is said) changed nothing: mixW3 matches mixW2 within ±0.5 pt on every
  subset although its train loss is lower (4.7 vs 5.3). The test labels carry the same rewrites, so the ceiling is
  the label mismatch, not noisy training clips.
- CER is against *edited* subtitles, not verbatim speech: at the median the content is right and the differences are the
  editor's rewording (字幕 "新冠疫情在未来也将逐渐被控制" vs model "新冠肺炎在将来也会慢慢被控制住"), so the usable quality is
  better than the number. Doshisha's wav2vec2-CTC on 10.8 h of the same show, manually corrected labels: 29.9%.
  **Measured** (`sub_vs_speech.py`, base dump `~/logs/wz_dump_base.jsonl`): on the 135 test clips (31 min) that the *base*
  model reads at < 30% CER (Mandarin interviewees; it never saw a subtitle) base vs subtitle = 18.0% = 10.3 insertions +
  5.6 substitutions + 2.1 deletions, and 57% of the inserted characters are fillers (的 个 呃 呢 啊 嘛 然后 就是说) or
  repeats (我们我们): the subtitler removes disfluencies and lightly rewords, nothing more (mixW2 ckpt-582 gets 10.9% on
  the same clips because it learned the editing). So ~10–13 of the 41 points are editing, the real recognition error is
  ~25–30%; Doshisha only corrected OCR errors, their 29.9% is against the same kind of labels. A verbatim-transcribed
  1 h test set would measure the true number; it is not needed for training (clean Mandarin is the wanted output).
- Per-episode CER (ckpt-582) ranges 29–68%; the worst episodes are street interviews. Clips the base model could
  already read (Mandarin interviewees, 197 clips) improved 20.7 → 13.7, so the Mandarin part of the show did not suffer.
- Mandarin benchmarks look like they doubled (KeSpeech 5.44 → 11.5–12.0, AISHELL-1 2.74 → 5.4–5.6) but that is **digit
  formatting**: the subtitles keep Arabic numerals, so the model writes 2014年12月31日 / 48% where the references spell
  二零一四年十二月三十一日 / 百分之四十八 (AISHELL replace errors 2.4 → 5.9%, insert/delete unchanged). On the 71% of AISHELL
  sentences without numbers mixW ckpt-642 is 2.40 vs base 2.64. `eval_bench.py --digit_free` scores that subset (71% of AISHELL): base 2.82, mixW ckpt-642 2.91, mixW2 ckpt-582 3.17 — a real but small
  regression at lr 2e-5. KeSpeech digit-free (64% of utterances): base 5.49, mixW ckpt-642 8.31, mixW2 ckpt-582 8.84 — accented Mandarin
  (Northeastern 12.8→16.6, Jiang-Huai 14.0→15.9) really does regress ~3 pt with the encoder unfrozen; clean Mandarin does not.
  In-domain Wenzhou-accented Mandarin improved, so this is acceptable for a per-dialect model; `AUDIO_LR_SCALE` < 1 is the
  knob if the general-accent number must be held.
- GOSIM term test: mixW ckpt-642 recall 89.1 seen / 85.0 held-out, EN-word err 18.9 (mixE 89.8 / 83.6 / 18.3): the replay
  kept the term training. mixW2 ckpt-291/582/873: recall seen 89.8/90.3/90.2, held-out 82.8/81.0/82.5, pooled CER 2.9/2.8/2.9
  (held-out recall −2.6 vs mixE, within the usual few-point noise of that 40-term set).
  mixW3 ckpt-262/524/786: recall seen 89.8/89.9/90.4, held-out 81.0/83.6/82.8 — same band.
- Mac, 8-bit MLX export (`export_mlx.sh` → `~/.OminiX/models/qwen3-asr-1.7b-wz-8bit`, crate loads it): on the first 300 test
  clips, box bf16 36.6 → Mac unquantized MLX 41.1 → Mac 8-bit **56.4 raw**, but 38.0 once degenerate repetition loops are
  collapsed (37.0 with repetition_penalty 1.05): quantization costs ~1 pt, the rest is 2 of 300 clips looping
  (牙龈肿痛，牙龈肿痛，…×20). The box path (vLLM) does not loop; the crate needs a loop guard / repetition penalty for this
  model (`eval_mac.py --collapse --rep_penalty`).
- Mac export of mixW4 ckpt-858 (`~/.OminiX/models/qwen3-asr-1.7b-wz4-8bit`, 2.3 GB, crate load test OK, 31× realtime).
  Same first 300 test clips, clip-mean all / no-single-caption / pooled: box bf16 mixW2-582 36.6 / 30.5 / 30.3 vs
  mixW4-858 39.3 / 29.7 / 29.8; Mac 8-bit raw wz-8bit 56.4 / 34.3 / 36.2 vs wz4-8bit **85.4** / 32.9 / 37.9 (3 of 300 clips
  loop); Mac 8-bit with loop collapse + repetition_penalty 1.05: wz-8bit 37.0 / 31.4 / 31.4 vs wz4-8bit 37.3 / **29.7 / 29.8**
  — with the guard the 8-bit run-4 export matches its own bf16 number on speech and beats the run-2 export by 1.7 pt;
  without it the raw 8-bit path is unusable for either. Ship wz4-8bit, but only together with the crate-side guard
  (repetition penalty 1.05 + max tokens ≈ 7 chars/s of audio).
- **Crate guards (2026-11-04, `SamplingConfig`, on by default):** `repetition_penalty` 1.05 over the last 100 generated
  tokens (mlx-lm formula, GPU mask) + `max_tokens_per_second` 6 × audio seconds + 12 (`token_budget`; subtitles run
  median 3.0, p99 5.6, p99.9 7.6 tokens/s — 6/s + 12 truncates 0.09% of real labels). The Rust crate on the same 300
  clips, wz4-8bit: clip-mean all **36.7** / no-single-caption **30.1** / pooled 30.2, 13 clips > 100% (mlx-audio with
  collapse + penalty: 37.3 / 29.7 / 29.8; raw 8-bit 85.4 / 32.9 / 37.9; box bf16 39.3 / 29.7 / 29.8) — the crate now
  matches the bf16 path on speech and beats it on "all" because the length guard trims the hallucinations. A looping
  1.6 s clip used to run 99 s (old default `max_tokens` 8192, every step a loop) and now takes 0.3 s. Cost on the base
  model: GOSIM 200 clips 2.81 → 2.89 with the penalty (mlx-audio). `--unguarded` / `SamplingConfig::unguarded()`
  restore the old behaviour; `--rep-penalty`, `--max-tokens-per-sec`, `--max-tokens` set each knob.
- Mac export of mixW5 ckpt-1706 (`~/.OminiX/models/qwen3-asr-1.7b-wz5-8bit`, 2.3 GB, crate load test OK, 30× realtime,
  2026-11-05). Same first 300 test clips, clip-mean all / no-single-caption / pooled: box bf16 mixW4-858 39.3 / 29.7 /
  29.8 vs mixW5-1706 35.9 / 26.7 / 27.3; Mac 8-bit with loop collapse + repetition_penalty 1.05: wz4-8bit 37.3 / 29.7 /
  29.8 vs wz5-8bit **36.3 / 27.4 / 28.0** (raw 8-bit 79.4 / 27.5 / 32.7, 2 of 300 clips loop — same story as wz4).
  Quantization again costs ~0.7 pt on speech; the run-5 export beats the run-4 export by 2.3 pt on the headline subset.
  Ship wz5-8bit with the crate guards on (default).
- Mac export of mixW6 ckpt-2640 (`~/.OminiX/models/qwen3-asr-1.7b-wz6-8bit`, 2.3 GB, crate load test OK, 31× realtime,
  2026-11-05); ckpt-3960 exported as well (`qwen3-asr-1.7b-wz6-3960-8bit`) to make the pick on the shipped path. Same
  first 300 test clips, clip-mean all / no-single-caption / pooled: box bf16 mixW5-1706 35.9 / 26.7 / 27.3 vs mixW6-2640
  33.9 / 26.3 / 26.4 vs mixW6-3960 34.2 / 25.8 / 26.2; Mac 8-bit with loop collapse + repetition_penalty 1.05: wz5-8bit
  36.3 / 27.4 / 28.0 vs wz6-8bit **34.7 / 26.8 / 27.0** vs wz6-3960-8bit 36.3 / 26.6 / 27.2 (raw 8-bit: 2640 64.6 / 27.1 /
  29.8 with 1 of 300 clips looping, 3960 36.7 / 26.5 / 27.1 with none — which clip loops is quantization luck, not a
  property of the epoch; the guards stay mandatory). Quantization costs ~0.5 pt on speech; the run-6 export beats the
  run-5 export by 0.6 pt on the headline subset and 1.6 on "all". After quantization epoch 2 and 3 tie on speech and
  epoch 2 hallucinates less, so ship wz6-8bit (epoch 2) with the crate guards on (default).
- **Whole-episode test through the crate (2026-11-05, `scratchpad/ep_test/`):** all 30 test episodes (12.8 h, 16 kHz
  mono from the mp4) fed whole to `examples/transcribe` with wz6-8bit, default guards, the crate's fixed 30 s chunking
  (`transcribe_samples_chunked`, independent chunks, no overlap, text joined without timestamps): 22.4 min = 34× realtime,
  no errors, no empty chunks. Naive episode-level CER against the time-ordered test-clip subtitles is **72.9%** (ins 50.7 /
  del 7.2 / sub 15.1, hyp/ref 1.43) and 64.5% against every OCR cue — but the test clips cover only 8.2 of the 12.8 h and the
  cue track only 9% more text, so the "insertions" are audio nobody subtitled. Re-running six episodes chunk by chunk
  (same 30 s boundaries, `score_chunks.py`, reference = OCR cues by midpoint) splits it: chunks ≥ 80% inside test clips
  (168 chunks, 84 min) **34.0% CER, hyp/ref 1.01** (ins 10.6 / del 9.4 / sub 14.1) vs 30.5% clip-level box bf16 on the
  same six — i.e. the production path costs ~3.5 pt over the clip benchmark (≈0.5 quantization, the rest fixed chunk
  boundaries and the anchor's unsubtitled link lines inside the chunk); mixed chunks hyp/ref 1.60 and the 35 chunks with
  no cue at all still produce 149 chars/min (subtitled speech runs 204) — inspected: this is real speech with no
  subtitle, the anchor's transitions (「我们继续说新闻」「接下来我们先来广告一下」), the Mandarin commercials (耳通 hearing aids,
  red-wood furniture sale, addresses and prices read aloud) and the closing weather (「接下来我们来说说天气，明天多云转阴…」),
  all transcribed correctly. Only real hallucination found: the opening-credits chunk over the theme music, where the
  model writes the sponsor caption it learned from caption-only training clips (主持人服饰：柔仕服饰… 41 chars); the
  government-notice crawl at the end is NOT read (doxzNlDFUo0: 2,981 dropped-cue chars, 53% deletions = good). Verdict:
  the long-form crate path works for whole 25-min episodes; next crate features for subtitle use are (1) per-chunk
  timestamps from `transcribe_samples_chunked` (it currently joins the text), (2) pause-aware chunk boundaries (split at
  the longest silence in the last ~5 s of each 30 s window) to recover the boundary loss, (3) an energy/VAD gate so a
  music-only chunk yields nothing. No further training run is needed for this.
- Scripts: `wz_ocr.sh`, `12_ocr_subtitles.py --left_max --y_min --rebuild`, `20_cues_to_segments.py`, `20b_clean_labels.py`,
  `21_build_mixW.py`, `run_wz.sh` (WZ/RUN/EPOCHS/LR/AUDIO_LR_SCALE/SKIP_BASE), `patch_sft.py` (AUDIO_LR_SCALE param group).
  Data: Mac `~/.OminiX/data/wz_video` (761 mp4, 130 GB, `meta.tsv`), `wz_subs` (761 cue files), `wz_sft` (11 GB wavs + jsonl),
  `wz_sft2` (all 761 episodes, `--keep_split wz_sft`); box `~/data/wz_sft{,_c}`, `~/data/wz_sft2{,_c}` (new wavs only +
  merged proofread jsonl), `~/runs/mixW{,2,3,4}`, `~/logs/wz_dump_{base,mixW,mixW2,mixW3,mixW4}.jsonl` (per-clip hyps); Mac
  `~/.OminiX/models/qwen3-asr-1.7b-wz4-bf16` (mixW4 ckpt-858 pulled 2026-11-04) → `qwen3-asr-1.7b-wz4-8bit`;
  `qwen3-asr-1.7b-wz5-bf16` (mixW5 ckpt-1706, 2026-11-05) → `qwen3-asr-1.7b-wz5-8bit`; box `~/data/wz_sft3{,_c}`,
  `~/runs/mixW5`, `~/logs/wz_dump_mixW5.jsonl`; `qwen3-asr-1.7b-wz6-bf16` (mixW6 ckpt-2640, 2026-11-05) →
  `qwen3-asr-1.7b-wz6-8bit` (+ `wz6-3960-{bf16,8bit}` for the epoch-3 comparison); box `~/runs/mixW6`,
  `~/logs/wz_dump_mixW6.jsonl`, `wz_*_mixW6.txt`, `wz_*_digitfree_mixW6.txt`.
  Mac cleanup 2026-11-05: `wz_sft2/wav`, `wz_sft3/wav`, the wz/wz4/wz5 bf16 dirs, `wz-8bit`, `wz4-8bit` and the
  `wz6-3960` pair were deleted (regenerable from `wz_video` + `wz_subs`; every checkpoint stays in the box `~/runs`);
  the Mac keeps `wz_sft` (eval clips), `wz6-bf16`, `wz6-8bit`, `wz5-8bit`.

## Artifacts
- Public: [`MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit`](https://huggingface.co/MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit) (mixA, 8-bit MLX) with the GOSIM
  eval kit under `eval/`.
- Mac: `~/.OminiX/data/gosim_labels/` (dual transcripts + merged labels for 146 h, splits, eval outputs),
  `~/.OminiX/data/gosim_test/` (held-out audio), `~/.OminiX/models/qwen3-asr-1.7b-8bit-rebuilt` (verified
  export path: `export_mlx.sh`).
- Mac: `~/.OminiX/data/termsynth/` (TTS manifest, 24 kHz wavs, augmented SFT rows), `~/.OminiX/data/termmix/` (mixA/mixB),
  `~/.OminiX/data/termtrain_logs/` (all term-training and prompt-sweep evals: `terms*/`, `ctx_*/`, `tts_verify/`, `bench_out/`),
  `~/.OminiX/data/gosim_meta/` (YouTube title + description per test talk).
- The first training box was deleted 2026-11-02; the second (a rented H200) holds
  `~/data/{gosim,gosim_test,ascend_sft,termsynth,termmix,bench}`, `~/runs/mix{A,A2,B}` (no checkpoint worth keeping), `~/logs`.
