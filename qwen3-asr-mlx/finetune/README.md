# Fine-tuning Qwen3-ASR on GOSIM Chinese talks

`RESULTS.md` has every experiment and number. The best model (mixA) is published as
[`MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit`](https://huggingface.co/MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit), with an `eval/` folder (clip timings, keyword
lists, OCR'd subtitles, transcripts) that `22_score_subs_clean.py` scores directly.

Pipeline from (talk audio + correct transcript) to a fine-tuned Qwen3-ASR-1.7B, with the
baseline CER measured along the way. Runs on one 80 GB+ GPU (tested target: Nebius H200,
`~/venv` with `qwen-asr[vllm]`, `trl`, `peft`, `jiwer`, `rapidfuzz`).

```
yt/*.wav (16 kHz mono) + transcripts/*.{srt,vtt,txt}
   │
   ├─ 01_rough_transcribe.py   30-s-chunk transcripts + language ID      (needed only for .txt transcripts)
   ├─ 02_align_segment.py      ForcedAligner → 6–28 s segments + segments.jsonl
   ├─ 03_filter_split.py       score with current model → baseline_report.json, drop misaligned,
   │                           split by TALK into train/dev/test.jsonl (Qwen SFT format, with context prompts)
   ├─ run_sft.sh               Qwen's official full fine-tune script
   └─ eval_cer.py              CER / loop rate per checkpoint on test.jsonl (held-out speakers)
```

Transcript matching: `<id>.wav` ↔ `<id>.srt|vtt|txt` by file stem, or `--map id,transcript_path`.
`.srt/.vtt` are preferred (cue times are used directly; the aligner only tightens boundaries).

Then convert the best checkpoint for the Mac: `mlx_lm.convert`-style 8-bit export of the
decoder (see the crate README's weight format) and re-run `eval_cer.py`-equivalent on device.
