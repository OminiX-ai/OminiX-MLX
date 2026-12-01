#!/usr/bin/env python3
"""Produce a patched copy of Qwen's finetuning/qwen3_asr_sft.py with a padding-side-aware label mask.

Upstream computes prefix_len = attention_mask.sum() and masks labels[:, :prefix_len]. The Qwen3-ASR
processor left-pads, so for every row shorter than the batch max that masks padding, leaving the
system/user prefix and hundreds of <|audio_pad|> tokens as targets (observed: starting loss ~48,
grad norm ~400). The patch keeps exactly the last (full_len - prefix_len) valid tokens as targets,
whichever side the padding is on, and asserts no audio/template token survives in the labels.

  python patch_sft.py <upstream qwen3_asr_sft.py> <patched output path>
"""
import sys

OLD = '''        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        for i, pl in enumerate(prefix_lens):
            labels[i, :pl] = -100
'''
NEW = '''        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        full_lens = full_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        am = full_inputs["attention_mask"]
        L = labels.shape[1]
        for i, (pl, fl) in enumerate(zip(prefix_lens, full_lens)):
            n_tgt = fl - pl
            if am[i, 0] == 0 and am[i, -1] == 1:      # left-padded row: targets are the last n_tgt tokens
                labels[i, : L - n_tgt] = -100
            else:                                     # right-padded: targets start right after the prefix
                labels[i, :pl] = -100
                labels[i, pl + n_tgt:] = -100
        # hard guarantee: no audio placeholder / chat-template token is ever a target
        bad_ids = [self.processor.tokenizer.convert_tokens_to_ids(t)
                   for t in ("<|audio_pad|>", "<|audio_start|>", "<|audio_end|>", "<|im_start|>")]
        for b in bad_ids:
            assert not ((labels == b)).any(), "label mask still covers audio/template tokens"
'''

# Optional: freeze the audio encoder + projector (everything under thinker.audio_tower) so a noisy
# pseudo-label fine-tune can only adapt the text decoder. Enabled with FREEZE_AUDIO=1 at run time.
OLD2 = "    model = asr_wrapper.model\n"
NEW2 = OLD2 + '''    if os.environ.get("FREEZE_AUDIO") == "1":
        n_frozen = n_train = 0
        for n, p in model.named_parameters():
            if "audio_tower" in n:
                p.requires_grad = False
                n_frozen += 1
            else:
                n_train += 1
        print(f"[patch] FREEZE_AUDIO=1: froze {n_frozen} audio_tower tensors, training {n_train} tensors", flush=True)
'''

# Optional: train the audio encoder with a smaller learning rate than the decoder (AUDIO_LR_SCALE=0.1 ->
# audio_tower params at lr*0.1). Full-rate encoder updates on dialect data doubled the Mandarin CER
# (mixW: KeSpeech 5.4 -> 11.5, AISHELL 2.7 -> 5.4); frozen encoder cannot learn new phonology.
OLD3 = "class CastFloatInputsTrainer(Trainer):\n"
NEW3 = OLD3 + '''    def create_optimizer(self):
        scale = float(os.environ.get("AUDIO_LR_SCALE", "1"))
        if self.optimizer is None and scale != 1.0:
            wd = self.args.weight_decay
            decay = set(self.get_decay_parameter_names(self.model)) if wd else set()
            buckets = {}
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    buckets.setdefault(("audio_tower" in n, n in decay), []).append(p)
            groups = [{"params": ps, "weight_decay": wd if dec else 0.0,
                       "lr": self.args.learning_rate * (scale if aud else 1.0)} for (aud, dec), ps in buckets.items()]
            opt_cls, opt_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, self.model)
            self.optimizer = opt_cls(groups, **opt_kwargs)
            n_aud = sum(len(g["params"]) for g in groups if g["lr"] != self.args.learning_rate)
            print(f"[patch] AUDIO_LR_SCALE={scale}: {n_aud} audio_tower tensors at lr {self.args.learning_rate * scale:g}", flush=True)
        return super().create_optimizer()

'''

src = open(sys.argv[1], encoding="utf-8").read()
assert OLD in src, "upstream collator text not found — script changed; inspect manually"
assert OLD2 in src, "model assignment line not found — script changed; inspect manually"
assert OLD3 in src, "trainer class not found — script changed; inspect manually"
open(sys.argv[2], "w", encoding="utf-8").write(src.replace(OLD, NEW).replace(OLD2, NEW2).replace(OLD3, NEW3))
print(f"patched -> {sys.argv[2]}")
