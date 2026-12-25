#!/Users/Shared/mlx-env/venv/bin/python3
"""Generate a synthetic native FP8 E4M3 [128,128] GlmMoeDsa test checkpoint (6 main layers
+ Layer 6 MTP, full + shared DSA indexers, L=48 > index_topk=32) and compute exact reference
prefill + 8-step decode logits using PipeNetwork/glm53-mlx (`/tmp/glm53_ref_runtime.py`).
"""

import importlib.util
import json
import os
import struct
import sys
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

OUT_DIR = Path("/tmp/glm53_parity_test")


def save_safetensors_raw(path: Path, tensors: dict) -> None:
    """Save dict[str, (dtype_str, shape, bytes)] as 64-byte aligned safetensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"__metadata__": {"format": "parity-test"}}
    offset = 0
    keys = sorted(tensors.keys())
    for k in keys:
        dt, sh, buf = tensors[k]
        header[k] = {"dtype": dt, "shape": list(sh), "data_offsets": [offset, offset + len(buf)]}
        offset += len(buf)
    hb = json.dumps(header, separators=(",", ":")).encode()
    pad = (64 - ((8 + len(hb)) % 64)) % 64
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in keys:
            f.write(tensors[k][2])


def arr_to_entry(a: mx.array):
    mx.eval(a)
    if a.dtype == mx.uint8:
        return ("U8", list(a.shape), np.array(a, dtype=np.uint8).tobytes())
    if a.dtype == mx.float32:
        return ("F32", list(a.shape), np.array(a, dtype=np.float32).tobytes())
    if a.dtype == mx.int32:
        return ("I32", list(a.shape), np.array(a, dtype=np.int32).tobytes())
    if a.dtype == mx.bfloat16:
        # View raw 16-bit pattern via uint16
        u16 = a.view(mx.uint16)
        mx.eval(u16)
        return ("BF16", list(a.shape), np.array(u16, dtype=np.uint16).tobytes())
    raise ValueError(f"Unsupported dtype {a.dtype}")


def make_fp8_pair(n: int, k: int, scale_mag: float = 0.0006):
    # Realistic Gaussian-magnitude FP8 E4M3 weights (std ~ 0.02, matching real GLM-5.3)
    # Valid non-NaN FP8 E4M3 bytes: low 7 bits in [0, 100], random sign bit
    mag = mx.random.randint(0, 96, (n, k), dtype=mx.uint8)
    sgn = mx.random.randint(0, 2, (n, k), dtype=mx.uint8) * mx.array(128, dtype=mx.uint8)
    w_u8 = mag + sgn
    n_blk = (n + 127) // 128
    k_blk = k // 128
    s_inv = mx.random.uniform(scale_mag * 0.5, scale_mag, (n_blk, k_blk), dtype=mx.float32)
    return w_u8, s_inv


def dequant_fp8_ref(w_u8: mx.array, s_inv: mx.array) -> mx.array:
    """Exact dequant matching PipeNetwork/glm53-mlx runtime.py lines 538-552."""
    w = mx.from_fp8(w_u8, dtype=mx.bfloat16)
    bs = 128
    m, n = w.shape
    pb = (-m) % bs
    ps = (-n) % bs
    if pb or ps:
        w = mx.pad(w, ((0, pb), (0, ps)))
    w = w.reshape(((m + pb) // bs, bs, (n + ps) // bs, bs))
    w = (w * s_inv[:, None, :, None]).reshape((m + pb, n + ps))
    return w[:m, :n].astype(mx.bfloat16)


def main():
    mx.random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rank0 = OUT_DIR / "rank0"
    rank0.mkdir(parents=True, exist_ok=True)

    # Synthetic GlmMoeDsa config exercising:
    # - 6 main layers: L0 dense+full, L1 dense+full, L2 MoE+full, L3 MoE+shared, L4 MoE+shared, L5 MoE+full
    # - Layer 6 MTP (eh_proj, enorm, hnorm, shared_head.norm + MoE + full indexer)
    # - index_topk=32 with prompt L=48 (>32!) so BOTH full & shared sparse indexers fire!
    cfg = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "vocab_size": 1024,
        "hidden_size": 512,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "intermediate_size": 512,
        "moe_intermediate_size": 256,
        "first_k_dense_replace": 2,
        "moe_layer_freq": 1,
        "n_routed_experts": 16,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 2.5,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "q_lora_rank": 256,
        "kv_lora_rank": 256,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "attention_bias": False,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 32,
        "index_topk_freq": 3,
        "index_skip_topk_offset": 2,
        "indexer_types": ["full", "full", "full", "shared", "shared", "full"],
        "indexer_rope_interleave": True,
        "index_share_for_mtp_iteration": True,
        "mlp_layer_types": ["dense", "dense", "sparse", "sparse", "sparse", "sparse"],
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "rope_interleave": True,
        "rope_parameters": {"rope_theta": 8000000.0, "rope_type": "default"},
        "num_nextn_predict_layers": 1,
        "eos_token_id": [1023],
        "pad_token_id": 1023,
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    (OUT_DIR / "generation_config.json").write_text(json.dumps({"eos_token_id": [1023], "temperature": 1.0}))

    H = cfg["hidden_size"]
    V = cfg["vocab_size"]
    nh = cfg["num_attention_heads"]
    ql = cfg["q_lora_rank"]
    kvl = cfg["kv_lora_rank"]
    qn = cfg["qk_nope_head_dim"]
    qr = cfg["qk_rope_head_dim"]
    vd = cfg["v_head_dim"]
    qhd = qn + qr
    inh = cfg["index_n_heads"]
    ihd = cfg["index_head_dim"]
    n_exp = cfg["n_routed_experts"]
    inter = cfg["intermediate_size"]
    moe_inter = cfg["moe_intermediate_size"]

    # Global weights
    embed = (mx.random.normal((V, H)) * 0.05).astype(mx.bfloat16)
    norm_w = (mx.ones((H,)) + mx.random.normal((H,)) * 0.05).astype(mx.bfloat16)
    lm_head = (mx.random.normal((V, H)) * 0.05).astype(mx.bfloat16)

    save_safetensors_raw(
        rank0 / "global.safetensors",
        {
            "model.embed_tokens.weight": arr_to_entry(embed),
            "model.norm.weight": arr_to_entry(norm_w),
            "lm_head.weight": arr_to_entry(lm_head),
        },
    )

    # Also build full dequantized BF16 dict for standalone exact Python reference
    ref_layers = []

    for l in range(7):  # 0..5 main + 6 MTP
        is_mtp = l == 6
        is_full_idx = True if is_mtp else (cfg["indexer_types"][l] == "full")
        is_moe = True if is_mtp else (cfg["mlp_layer_types"][l] == "sparse")

        lt = {}
        rd = {}

        def add_bf16(k, a):
            a = a.astype(mx.bfloat16)
            lt[k] = arr_to_entry(a)
            rd[k] = a

        def add_fp8(prefix, out_d, in_d, sc=0.001):
            w, s = make_fp8_pair(out_d, in_d, sc)
            lt[f"{prefix}.weight"] = arr_to_entry(w)
            lt[f"{prefix}.weight_scale_inv"] = arr_to_entry(s)
            rd[f"{prefix}.weight"] = dequant_fp8_ref(w, s)

        add_bf16("input_layernorm.weight", mx.ones((H,)) + mx.random.normal((H,)) * 0.05)
        add_bf16("post_attention_layernorm.weight", mx.ones((H,)) + mx.random.normal((H,)) * 0.05)
        add_fp8("self_attn.q_a_proj", ql, H, 0.001)
        add_bf16("self_attn.q_a_layernorm.weight", mx.ones((ql,)))
        add_fp8("self_attn.q_b_proj", nh * qhd, ql, 0.001)
        add_fp8("self_attn.kv_a_proj_with_mqa", kvl + qr, H, 0.001)
        add_bf16("self_attn.kv_a_layernorm.weight", mx.ones((kvl,)))
        add_fp8("self_attn.kv_b_proj", nh * (qn + vd), kvl, 0.001)
        add_fp8("self_attn.o_proj", H, nh * vd, 0.001)

        if is_full_idx:
            add_fp8("self_attn.indexer.wq_b", inh * ihd, ql, 0.001)
            add_fp8("self_attn.indexer.wk", ihd, H, 0.001)
            add_bf16("self_attn.indexer.k_norm.weight", mx.ones((ihd,)))
            add_bf16("self_attn.indexer.k_norm.bias", mx.zeros((ihd,)))
            add_bf16("self_attn.indexer.weights_proj.weight", mx.random.normal((inh, H)) * 0.05)

        if is_moe:
            add_bf16("mlp.gate.weight", mx.random.normal((n_exp, H)) * 0.05)
            bias = (mx.random.normal((n_exp,)) * 0.05).astype(mx.float32)
            lt["mlp.gate.e_score_correction_bias"] = arr_to_entry(bias)
            rd["mlp.gate.e_score_correction_bias"] = bias
            add_fp8("mlp.shared_experts.gate_proj", moe_inter, H, 0.0008)
            add_fp8("mlp.shared_experts.up_proj", moe_inter, H, 0.0008)
            add_fp8("mlp.shared_experts.down_proj", H, moe_inter, 0.0008)
            for proj, od, id_ in [("gate_proj", moe_inter, H), ("up_proj", moe_inter, H), ("down_proj", H, moe_inter)]:
                ws, ss, deqs = [], [], []
                for _ in range(n_exp):
                    w, s = make_fp8_pair(od, id_, 0.0008)
                    ws.append(w)
                    ss.append(s)
                    deqs.append(dequant_fp8_ref(w, s))
                w_st = mx.stack(ws)
                s_st = mx.stack(ss)
                lt[f"mlp.switch_mlp.{proj}.weight"] = arr_to_entry(w_st)
                lt[f"mlp.switch_mlp.{proj}.weight_scale_inv"] = arr_to_entry(s_st)
                rd[f"mlp.switch_mlp.{proj}.weight"] = mx.stack(deqs)
        else:
            add_fp8("mlp.gate_proj", inter, H, 0.0008)
            add_fp8("mlp.up_proj", inter, H, 0.0008)
            add_fp8("mlp.down_proj", H, inter, 0.0008)

        if is_mtp:
            add_bf16("enorm.weight", mx.ones((H,)))
            add_bf16("hnorm.weight", mx.ones((H,)))
            add_bf16("eh_proj.weight", mx.random.normal((H, 2 * H)) * 0.02)
            add_bf16("shared_head.norm.weight", mx.ones((H,)))

        save_safetensors_raw(rank0 / f"layer_{l:02d}.safetensors", lt)
        if not is_mtp:
            ref_layers.append(rd)

    # Exact reference forward matching PipeNetwork/glm53-mlx (`/tmp/glm53_ref_runtime.py`)
    def rms_norm(x, w, eps):
        return mx.fast.rms_norm(x, w, eps)

    def layer_norm(x, w, b, eps):
        return mx.fast.layer_norm(x, w, b, eps)

    def rope(x, dims, offset):
        return mx.fast.rope(x, dims=dims, traditional=True, base=8000000.0, scale=1.0, offset=offset)

    scale = (qhd) ** -0.5

    def ref_forward(tokens, caches):
        B, L = tokens.shape
        h = embed[tokens]
        prev_topk = None
        for l, rd in enumerate(ref_layers):
            c = caches[l]
            x = rms_norm(h, rd["input_layernorm.weight"], 1e-5)
            qr_v = rms_norm(x @ rd["self_attn.q_a_proj.weight"].T, rd["self_attn.q_a_layernorm.weight"], 1e-6)
            q = (qr_v @ rd["self_attn.q_b_proj.weight"].T).reshape(B, L, nh, qhd).transpose(0, 2, 1, 3)
            q_nope, q_pe = mx.split(q, [qn], axis=-1)
            ckv = x @ rd["self_attn.kv_a_proj_with_mqa.weight"].T
            ckv_lat, k_pe = mx.split(ckv, [kvl], axis=-1)
            k_pe = k_pe.reshape(B, L, 1, qr).transpose(0, 2, 1, 3)
            kv_lat = rms_norm(ckv_lat, rd["self_attn.kv_a_layernorm.weight"], 1e-6)[:, None, :, :]

            off = 0 if c["kv"] is None else c["kv"].shape[2]
            q_pe = rope(q_pe, qr, off)
            k_pe = rope(k_pe, qr, off)
            if c["kv"] is None:
                c["kv"], c["kpe"] = kv_lat, k_pe
            else:
                c["kv"] = mx.concatenate([c["kv"], kv_lat], axis=2)
                c["kpe"] = mx.concatenate([c["kpe"], k_pe], axis=2)
            all_kv, all_kpe = c["kv"], c["kpe"]
            S = all_kv.shape[2]

            # Causal bool mask [1, 1, L, S]
            q_pos = mx.arange(off, off + L)[:, None]
            k_pos = mx.arange(0, S)[None, :]
            causal = (k_pos <= q_pos)[None, None, :, :]

            if cfg["indexer_types"][l] == "full":
                iq = (qr_v @ rd["self_attn.indexer.wq_b.weight"].T).reshape(B, L, inh, ihd).transpose(0, 2, 1, 3)
                ik = layer_norm(x @ rd["self_attn.indexer.wk.weight"].T, rd["self_attn.indexer.k_norm.weight"], rd["self_attn.indexer.k_norm.bias"], 1e-6)[:, None, :, :]
                iq = rope(iq, qr, off)
                ik = rope(ik, qr, off)
                c["ik"] = ik if c["ik"] is None else mx.concatenate([c["ik"], ik], axis=2)
                if c["ik"].shape[2] <= cfg["index_topk"]:
                    topk = None
                else:
                    sc = mx.maximum(iq.astype(mx.float32) @ c["ik"].astype(mx.float32).swapaxes(-1, -2), 0.0)
                    iw = (x @ rd["self_attn.indexer.weights_proj.weight"].T).astype(mx.float32) * (inh**-0.5 * ihd**-0.5)
                    sc = (sc * iw.swapaxes(-1, -2)[:, :, :, None]).sum(axis=1, keepdims=True)
                    sc = mx.where(causal, sc, -float("inf"))
                    topk = mx.argpartition(-sc, kth=cfg["index_topk"] - 1, axis=-1)[..., : cfg["index_topk"]]
            else:
                topk = prev_topk
            prev_topk = topk

            kv_b = rd["self_attn.kv_b_proj.weight"].reshape(nh, qn + vd, kvl)
            wk = kv_b[:, :qn, :].swapaxes(-1, -2)  # [H, kvl, qn]
            wv = kv_b[:, qn:, :]                  # [H, vd, kvl]

            k_nope = all_kv @ wk                  # [B, H, S, qn]
            v_exp = all_kv @ wv.swapaxes(-1, -2)  # [B, H, S, vd]
            q_full = mx.concatenate([q_nope, q_pe], axis=-1)
            k_full = mx.concatenate([k_nope, mx.broadcast_to(all_kpe, (B, nh, S, qr))], axis=-1)
            logits_attn = (q_full.astype(mx.float32) @ k_full.astype(mx.float32).swapaxes(-1, -2)) * scale
            mask_use = causal
            if topk is not None:
                sm = mx.zeros((B, 1, L, S), dtype=mx.bool_)
                sm = mx.put_along_axis(sm, topk, mx.array(True), axis=-1)
                mask_use = sm & causal
            logits_attn = mx.where(mask_use, logits_attn, -1e30)
            probs = mx.softmax(logits_attn, axis=-1).astype(mx.bfloat16)
            out = (probs @ v_exp).transpose(0, 2, 1, 3).reshape(B, L, nh * vd)
            h = h + (out @ rd["self_attn.o_proj.weight"].T)

            post = rms_norm(h, rd["post_attention_layernorm.weight"], 1e-5)
            if cfg["mlp_layer_types"][l] == "dense":
                g = (post @ rd["mlp.gate_proj.weight"].T).astype(mx.float32)
                u = (post @ rd["mlp.up_proj.weight"].T).astype(mx.float32)
                act = (g * mx.sigmoid(g) * u).astype(mx.bfloat16)
                m_out = act @ rd["mlp.down_proj.weight"].T
            else:
                gates = post.astype(mx.float32) @ rd["mlp.gate.weight"].astype(mx.float32).T
                orig_sc = mx.sigmoid(gates)
                biased = orig_sc + rd["mlp.gate.e_score_correction_bias"]
                inds = mx.argpartition(-biased, kth=7, axis=-1)[..., :8]
                sel = mx.take_along_axis(orig_sc, inds, axis=-1)
                sel = (sel / sel.sum(axis=-1, keepdims=True)) * cfg["routed_scaling_factor"]
                # Shared
                sg = (post @ rd["mlp.shared_experts.gate_proj.weight"].T).astype(mx.float32)
                su = (post @ rd["mlp.shared_experts.up_proj.weight"].T).astype(mx.float32)
                m_out = ((sg * mx.sigmoid(sg) * su).astype(mx.bfloat16) @ rd["mlp.shared_experts.down_proj.weight"].T).astype(mx.float32)
                # Routed
                wg = rd["mlp.switch_mlp.gate_proj.weight"]
                wu = rd["mlp.switch_mlp.up_proj.weight"]
                wd = rd["mlp.switch_mlp.down_proj.weight"]
                mx.eval(inds, sel)
                for bi in range(B):
                    for ti in range(L):
                        xt = post[bi : bi + 1, ti : ti + 1, :]
                        acc = mx.zeros((1, 1, H), dtype=mx.float32)
                        for slot in range(8):
                            ei = int(inds[bi, ti, slot].item())
                            sc_v = float(sel[bi, ti, slot].item())
                            eg = (xt @ wg[ei].T).astype(mx.float32)
                            eu = (xt @ wu[ei].T).astype(mx.float32)
                            eact = (eg * mx.sigmoid(eg) * eu).astype(mx.bfloat16)
                            ed = (eact @ wd[ei].T).astype(mx.float32)
                            acc = acc + ed * sc_v
                        m_out = m_out.at[bi : bi + 1, ti : ti + 1, :].add(acc)
                m_out = m_out.astype(mx.bfloat16)
            h = h + m_out

        return rms_norm(h, norm_w, 1e-5) @ lm_head.T

    prompt_ids = mx.random.randint(0, V - 1, (1, 48), dtype=mx.int32)
    caches = [{"kv": None, "kpe": None, "ik": None} for _ in range(6)]
    prefill_logits = ref_forward(prompt_ids, caches)
    mx.eval(prefill_logits)

    cur = int(mx.argmax(prefill_logits[0, -1]).item())
    dec_list = []
    for _ in range(8):
        lg = ref_forward(mx.array([[cur]], dtype=mx.int32), caches)
        mx.eval(lg)
        dec_list.append(lg)
        cur = int(mx.argmax(lg[0, 0]).item())
    decode_logits = mx.concatenate(dec_list, axis=1)
    mx.eval(decode_logits)

    save_safetensors_raw(
        OUT_DIR / "ref_outputs.safetensors",
        {
            "prompt_ids": arr_to_entry(prompt_ids.reshape(-1)),
            "prefill_logits": arr_to_entry(prefill_logits),
            "decode_logits": arr_to_entry(decode_logits),
        },
    )
    print(f"Generated parity test fixture in {OUT_DIR} (prefill={prefill_logits.shape}, decode={decode_logits.shape})")


if __name__ == "__main__":
    main()
