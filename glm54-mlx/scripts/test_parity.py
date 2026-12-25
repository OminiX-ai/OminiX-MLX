#!/Users/Shared/mlx-env/venv/bin/python3
"""Generate a synthetic native FP8 E4M3 [128,128] GLM-5.4 (GlmLoopForConditionalGeneration)
checkpoint exercising EVERY architectural feature against direct textbook HuggingFace
`modeling_glm_loop.py` equations:
  - 2 prelude + 2 loop x 2 cycles (with loop_region_gate_1_{0,1}) + 2 coda = 8 effective layers
  - Interleaved 3-axis MRoPE (mrope_section=[8, 12, 12]) + 128-dim orthonormal WHT Indexer
  - Dual-Bank Cycle-1 Attention (Bank A Cycle-0 top-k + Bank B Cycle-1 SWA, single softmax)
  - Prompt L=40 > index_topk=20 and > loop_swa_window=12 + 8-step decode
  - Layer 6 MTP (eh_proj, enorm, hnorm, shared_head.norm, full WHT indexer, MoE)
  - 2-layer BF16 Vision Tower (axial 2D RoPE, q_norm/k_norm, downsample, GELU-SwiGLU merger)
  - Multimodal 3D MRoPE splice (L_mm=28) + 3 incremental text decode steps (testing rope_delta)
"""

import json
import math
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

OUT_DIR = Path("/tmp/glm54_parity_test")
BF16_FINFO_EPS = 1.0 / 128.0


def save_safetensors_raw(path: Path, tensors: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"__metadata__": {"format": "glm54-parity-test"}}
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
        u16 = a.view(mx.uint16)
        mx.eval(u16)
        return ("BF16", list(a.shape), np.array(u16, dtype=np.uint16).tobytes())
    raise ValueError(f"Unsupported dtype {a.dtype}")


def make_fp8_pair(n: int, k: int, scale_mag: float = 0.0008):
    mag = mx.random.randint(0, 96, (n, k), dtype=mx.uint8)
    sgn = mx.random.randint(0, 2, (n, k), dtype=mx.uint8) * mx.array(128, dtype=mx.uint8)
    w_u8 = mag + sgn
    n_blk = (n + 127) // 128
    k_blk = k // 128
    s_inv = mx.random.uniform(scale_mag * 0.5, scale_mag, (n_blk, k_blk), dtype=mx.float32)
    return w_u8, s_inv


def dequant_fp8_ref(w_u8: mx.array, s_inv: mx.array) -> mx.array:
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


# ==============================================================================
# Direct HuggingFace `modeling_glm_loop.py` reference equations (pure FP32/BF16)
# ==============================================================================

def compute_mrope_axes(mrope_section):
    rem = list(mrope_section)
    axes = []
    for pair in range(sum(rem)):
        ax = pair % 3
        while rem[ax] == 0:
            ax = (ax + 1) % 3
        axes.append(ax)
        rem[ax] -= 1
    return axes


def apply_mrope_interleave(x: mx.array, pos_ids_3l: np.ndarray, inv_freq: np.ndarray, axes: list):
    """Exact HF `apply_rotary_pos_emb_interleave`: x [B, H, L, rope_dim] -> [B, H, L, rope_dim]."""
    orig = x.dtype
    x32 = x.astype(mx.float32)
    L = pos_ids_3l.shape[1]
    half = len(inv_freq)
    angles = np.zeros((L, half), dtype=np.float32)
    for i, ax in enumerate(axes):
        angles[:, i] = pos_ids_3l[ax, :].astype(np.float32) * inv_freq[i]
    cos = mx.array(np.cos(angles))[None, None, :, :]
    sin = mx.array(np.sin(angles))[None, None, :, :]
    x1 = x32[..., 0::2]
    x2 = x32[..., 1::2]
    out = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return out.astype(orig)


def normalized_hadamard(x: mx.array) -> mx.array:
    """Exact HF `normalized_hadamard` (FP32 butterflies, scaled by width^-0.5)."""
    orig = x.dtype
    width = x.shape[-1]
    vals = x.astype(mx.float32)
    stride = 1
    while stride < width:
        pairs = vals.reshape(*x.shape[:-1], width // (2 * stride), 2, stride)
        left = pairs[..., 0, :]
        right = pairs[..., 1, :]
        vals = mx.stack([left + right, left - right], axis=-2).reshape(x.shape)
        stride *= 2
    return (vals * (width ** -0.5)).astype(orig)


def rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    orig = x.dtype
    x32 = x.astype(mx.float32)
    v = mx.mean(x32 * x32, axis=-1, keepdims=True)
    y = (x32 * mx.rsqrt(v + eps)).astype(orig)
    return y * w


def rms_norm_no_weight(x: mx.array, eps: float) -> mx.array:
    orig = x.dtype
    x32 = x.astype(mx.float32)
    v = mx.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 * mx.rsqrt(v + eps)).astype(orig)


def layer_norm_f32(x: mx.array, w: mx.array, b: mx.array, eps: float) -> mx.array:
    orig = x.dtype
    x32 = x.astype(mx.float32)
    m = mx.mean(x32, axis=-1, keepdims=True)
    d = x32 - m
    v = mx.mean(d * d, axis=-1, keepdims=True)
    y = d * mx.rsqrt(v + eps) * w.astype(mx.float32) + b.astype(mx.float32)
    return y.astype(orig)


def linear_bf(x: mx.array, w: mx.array, b=None) -> mx.array:
    y = mx.matmul(x.astype(mx.float32), w.astype(mx.float32).T)
    if b is not None:
        y = y + b.astype(mx.float32)
    return y.astype(mx.bfloat16)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def gelu_exact(x: mx.array) -> mx.array:
    x32 = x.astype(mx.float32)
    return (0.5 * x32 * (1.0 + mx.erf(x32 / math.sqrt(2.0)))).astype(mx.bfloat16)


def main():
    mx.random.seed(1234)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "eos_token_id": [1023],
        "image_start_token_id": 1018,
        "image_token_id": 1019,
        "image_end_token_id": 1020,
        "video_start_token_id": 1021,
        "video_token_id": 1022,
        "video_end_token_id": 1023,
        "text_config": {
            "model_type": "glm_loop_text",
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
            "index_topk": 20,
            "indexer_types": ["full", "full", "full", "shared", "shared", "full"],
            "indexer_rope_interleave": True,
            "index_share_for_mtp_iteration": True,
            "mlp_layer_types": ["dense", "dense", "sparse", "sparse", "sparse", "sparse"],
            "loop_prelude_layers": 2,
            "loop_layers": 2,
            "loop_cycles": 2,
            "loop_coda_layers": 2,
            "loop_swa_window": 12,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_interleave": True,
            "rope_parameters": {
                "mrope_section": [8, 12, 12],
                "partial_rotary_factor": 1.0,
                "rope_theta": 8000000.0,
                "rope_type": "default",
            },
            "num_nextn_predict_layers": 1,
            "eos_token_id": [1023],
            "pad_token_id": 1023,
        },
        "vision_config": {
            "model_type": "glm_loop_vision",
            "depth": 2,
            "hidden_size": 128,
            "num_heads": 4,
            "intermediate_size": 256,
            "out_hidden_size": 512,
            "projection_intermediate_size": 512,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "rms_norm_eps": 1e-5,
            "attention_bias": True,
            "hidden_act": "silu",
        },
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    (OUT_DIR / "generation_config.json").write_text(json.dumps({"eos_token_id": [1023], "temperature": 1.0}))

    tc = cfg["text_config"]
    vc = cfg["vision_config"]
    H = tc["hidden_size"]
    V = tc["vocab_size"]
    nh = tc["num_attention_heads"]
    ql = tc["q_lora_rank"]
    kvl = tc["kv_lora_rank"]
    qn = tc["qk_nope_head_dim"]
    qr = tc["qk_rope_head_dim"]
    vd = tc["v_head_dim"]
    qhd = qn + qr
    inh = tc["index_n_heads"]
    ihd = tc["index_head_dim"]
    n_exp = tc["n_routed_experts"]
    inter = tc["intermediate_size"]
    moe_inter = tc["moe_intermediate_size"]
    eps = tc["rms_norm_eps"]
    swa_win = tc["loop_swa_window"]
    index_topk = tc["index_topk"]
    scale = qhd ** -0.5

    inv_freq = np.array(
        [1.0 / (8000000.0 ** (2 * i / qr)) for i in range(qr // 2)], dtype=np.float32
    )
    mrope_axes = compute_mrope_axes(tc["rope_parameters"]["mrope_section"])

    all_tensors = {}
    embed = (mx.random.normal((V, H)) * 0.05).astype(mx.bfloat16)
    norm_w = (mx.ones((H,)) + mx.random.normal((H,)) * 0.05).astype(mx.bfloat16)
    lm_head = (mx.random.normal((V, H)) * 0.05).astype(mx.bfloat16)
    all_tensors["model.language_model.embed_tokens.weight"] = arr_to_entry(embed)
    all_tensors["model.language_model.norm.weight"] = arr_to_entry(norm_w)
    all_tensors["lm_head.weight"] = arr_to_entry(lm_head)

    damp_gates = []
    for c in range(tc["loop_cycles"]):
        gw = (mx.random.normal((1, H)) * 0.03).astype(mx.bfloat16)
        gb = (mx.array([0.2 - 0.5 * c], dtype=mx.float32)).astype(mx.bfloat16)
        all_tensors[f"loop_region_gate_1_{c}.weight"] = arr_to_entry(gw)
        all_tensors[f"loop_region_gate_1_{c}.bias"] = arr_to_entry(gb)
        damp_gates.append((gw, gb))

    ref_layers = []
    for l in range(7):
        is_mtp = l == 6
        is_full_idx = True if is_mtp else (tc["indexer_types"][l] == "full")
        is_moe = True if is_mtp else (tc["mlp_layer_types"][l] == "sparse")
        pfx = f"model.language_model.layers.{l}."
        rd = {}

        def add_bf(sub, a):
            a = a.astype(mx.bfloat16)
            all_tensors[pfx + sub] = arr_to_entry(a)
            rd[sub] = a

        def add_fp8(sub, od, id_, sc=0.001):
            w, s = make_fp8_pair(od, id_, sc)
            all_tensors[pfx + sub + ".weight"] = arr_to_entry(w)
            all_tensors[pfx + sub + ".weight_scale_inv"] = arr_to_entry(s)
            rd[sub + ".weight"] = dequant_fp8_ref(w, s)

        add_bf("input_layernorm.weight", mx.ones((H,)) + mx.random.normal((H,)) * 0.05)
        add_bf("post_attention_layernorm.weight", mx.ones((H,)) + mx.random.normal((H,)) * 0.05)
        add_fp8("self_attn.q_a_proj", ql, H, 0.001)
        add_bf("self_attn.q_a_layernorm.weight", mx.ones((ql,)))
        add_fp8("self_attn.q_b_proj", nh * qhd, ql, 0.001)
        add_fp8("self_attn.kv_a_proj_with_mqa", kvl + qr, H, 0.001)
        add_bf("self_attn.kv_a_layernorm.weight", mx.ones((kvl,)))
        add_fp8("self_attn.kv_b_proj", nh * (qn + vd), kvl, 0.001)
        add_fp8("self_attn.o_proj", H, nh * vd, 0.001)

        if is_full_idx:
            add_fp8("self_attn.indexer.wq_b", inh * ihd, ql, 0.001)
            add_fp8("self_attn.indexer.wk", ihd, H, 0.001)
            kn_w = (mx.ones((ihd,)) + mx.random.normal((ihd,)) * 0.05).astype(mx.float32)
            kn_b = (mx.random.normal((ihd,)) * 0.02).astype(mx.float32)
            all_tensors[pfx + "self_attn.indexer.k_norm.weight"] = arr_to_entry(kn_w)
            all_tensors[pfx + "self_attn.indexer.k_norm.bias"] = arr_to_entry(kn_b)
            rd["self_attn.indexer.k_norm.weight"] = kn_w
            rd["self_attn.indexer.k_norm.bias"] = kn_b
            add_bf("self_attn.indexer.weights_proj.weight", mx.random.normal((inh, H)) * 0.05)

        if is_moe:
            add_bf("mlp.gate.weight", mx.random.normal((n_exp, H)) * 0.05)
            bias = (mx.random.normal((n_exp,)) * 0.05).astype(mx.float32)
            all_tensors[pfx + "mlp.gate.e_score_correction_bias"] = arr_to_entry(bias)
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
                w_st, s_st = mx.stack(ws), mx.stack(ss)
                all_tensors[pfx + f"mlp.switch_mlp.{proj}.weight"] = arr_to_entry(w_st)
                all_tensors[pfx + f"mlp.switch_mlp.{proj}.weight_scale_inv"] = arr_to_entry(s_st)
                rd[f"mlp.switch_mlp.{proj}.weight"] = mx.stack(deqs)
        else:
            add_fp8("mlp.gate_proj", inter, H, 0.0008)
            add_fp8("mlp.up_proj", inter, H, 0.0008)
            add_fp8("mlp.down_proj", H, inter, 0.0008)

        if is_mtp:
            add_bf("enorm.weight", mx.ones((H,)))
            add_bf("hnorm.weight", mx.ones((H,)))
            add_bf("eh_proj.weight", mx.random.normal((H, 2 * H)) * 0.02)
            add_bf("shared_head.norm.weight", mx.ones((H,)))
        else:
            ref_layers.append(rd)

    # Vision Tower weights (2 blocks)
    vd_h = vc["hidden_size"]
    v_heads = vc["num_heads"]
    v_hd = vd_h // v_heads
    v_inter = vc["intermediate_size"]
    v_out = vc["out_hidden_size"]
    v_proj_i = vc["projection_intermediate_size"]
    v_ps = vc["patch_size"]
    v_m = vc["spatial_merge_size"]
    v_tp = vc["temporal_patch_size"]
    v_in_c = vc["in_channels"]
    vis_w = {}

    def add_vis(sub, a, f32=False):
        a = a.astype(mx.float32 if f32 else mx.bfloat16)
        all_tensors["model.visual." + sub] = arr_to_entry(a)
        vis_w[sub] = a

    add_vis("patch_embed.proj.weight", mx.random.normal((vd_h, v_in_c, v_tp, v_ps, v_ps)) * 0.04)
    add_vis("patch_embed.proj.bias", mx.random.normal((vd_h,)) * 0.02)
    for b_i in range(vc["depth"]):
        bp = f"blocks.{b_i}."
        add_vis(bp + "norm1.weight", mx.ones((vd_h,)) + mx.random.normal((vd_h,)) * 0.05)
        add_vis(bp + "norm2.weight", mx.ones((vd_h,)) + mx.random.normal((vd_h,)) * 0.05)
        add_vis(bp + "attn.qkv.weight", mx.random.normal((3 * vd_h, vd_h)) * 0.04)
        add_vis(bp + "attn.qkv.bias", mx.random.normal((3 * vd_h,)) * 0.02)
        add_vis(bp + "attn.proj.weight", mx.random.normal((vd_h, vd_h)) * 0.04)
        add_vis(bp + "attn.proj.bias", mx.random.normal((vd_h,)) * 0.02)
        add_vis(bp + "attn.q_norm.weight", mx.ones((v_hd,)) + mx.random.normal((v_hd,)) * 0.05)
        add_vis(bp + "attn.k_norm.weight", mx.ones((v_hd,)) + mx.random.normal((v_hd,)) * 0.05)
        add_vis(bp + "mlp.gate_proj.weight", mx.random.normal((v_inter, vd_h)) * 0.04)
        add_vis(bp + "mlp.gate_proj.bias", mx.random.normal((v_inter,)) * 0.02)
        add_vis(bp + "mlp.up_proj.weight", mx.random.normal((v_inter, vd_h)) * 0.04)
        add_vis(bp + "mlp.up_proj.bias", mx.random.normal((v_inter,)) * 0.02)
        add_vis(bp + "mlp.down_proj.weight", mx.random.normal((vd_h, v_inter)) * 0.04)
        add_vis(bp + "mlp.down_proj.bias", mx.random.normal((vd_h,)) * 0.02)
    add_vis("post_layernorm.weight", mx.ones((vd_h,)) + mx.random.normal((vd_h,)) * 0.05)
    add_vis("downsample.weight", mx.random.normal((v_out, vd_h, v_m, v_m)) * 0.03)
    add_vis("downsample.bias", mx.random.normal((v_out,)) * 0.02)
    add_vis("merger.proj.weight", mx.random.normal((v_out, v_out)) * 0.03)
    add_vis("merger.post_projection_norm.weight", mx.ones((v_out,)) + mx.random.normal((v_out,)) * 0.05)
    add_vis("merger.post_projection_norm.bias", mx.random.normal((v_out,)) * 0.02)
    add_vis("merger.gate_proj.weight", mx.random.normal((v_proj_i, v_out)) * 0.03)
    add_vis("merger.up_proj.weight", mx.random.normal((v_proj_i, v_out)) * 0.03)
    add_vis("merger.down_proj.weight", mx.random.normal((v_out, v_proj_i)) * 0.03)

    save_safetensors_raw(OUT_DIR / "model.safetensors", all_tensors)

    # ==========================================================================
    # Exact HF Reference Forward (Vision + 106->8-Slot Loop Transformer)
    # ==========================================================================
    def ref_vision_forward(pv: mx.array, grid_thw):
        # patch_embed Conv3d as matmul
        pe_w = vis_w["patch_embed.proj.weight"].reshape(vd_h, -1)
        h = linear_bf(pv, pe_w, vis_w["patch_embed.proj.bias"])
        N = h.shape[0]

        # Axial 2D RoPE (theta=10000.0, block-major)
        spatial_dim = v_hd // 2
        v_inv = np.array([1.0 / (10000.0 ** (2 * i / spatial_dim)) for i in range(spatial_dim // 2)], dtype=np.float32)
        coords = []
        for (t, gh, gw) in grid_thw:
            fc = []
            for bh in range(gh // v_m):
                for bw in range(gw // v_m):
                    for mh in range(v_m):
                        for mw in range(v_m):
                            fc.append((bh * v_m + mh, bw * v_m + mw))
            for _ in range(t):
                coords.extend(fc)
        cos_l, sin_l = [], []
        for hp, wp in coords:
            ch = np.concatenate([np.cos(hp * v_inv), np.cos(wp * v_inv)])
            sh = np.concatenate([np.sin(hp * v_inv), np.sin(wp * v_inv)])
            cos_l.append(np.concatenate([ch, ch]))
            sin_l.append(np.concatenate([sh, sh]))
        cos = mx.array(np.stack(cos_l, axis=0))[:, None, :]  # [N, 1, v_hd]
        sin = mx.array(np.stack(sin_l, axis=0))[:, None, :]

        def rot_vis(t_arr):
            t32 = t_arr.astype(mx.float32)
            x1, x2 = t32[..., : v_hd // 2], t32[..., v_hd // 2 :]
            rot = mx.concatenate([-x2, x1], axis=-1)
            return (t32 * cos + rot * sin).astype(mx.bfloat16)

        for b_i in range(vc["depth"]):
            bp = f"blocks.{b_i}."
            xn = rms_norm(h, vis_w[bp + "norm1.weight"], eps)
            qkv = linear_bf(xn, vis_w[bp + "attn.qkv.weight"], vis_w[bp + "attn.qkv.bias"]).reshape(N, 3, v_heads, v_hd)
            q = rot_vis(rms_norm(qkv[:, 0], vis_w[bp + "attn.q_norm.weight"], eps))
            k = rot_vis(rms_norm(qkv[:, 1], vis_w[bp + "attn.k_norm.weight"], eps))
            v = qkv[:, 2]
            # Eager non-causal attention (single image grid)
            q4 = q.transpose(1, 0, 2).astype(mx.float32)  # [H, N, D]
            k4 = k.transpose(1, 0, 2).astype(mx.float32)
            v4 = v.transpose(1, 0, 2).astype(mx.float32)
            aw = mx.softmax(mx.matmul(q4, k4.transpose(0, 2, 1)) * (v_hd ** -0.5), axis=-1)
            ao = mx.matmul(aw, v4).astype(mx.bfloat16).transpose(1, 0, 2).reshape(N, vd_h)
            h = h + linear_bf(ao, vis_w[bp + "attn.proj.weight"], vis_w[bp + "attn.proj.bias"])

            mn = rms_norm(h, vis_w[bp + "norm2.weight"], eps)
            g = linear_bf(mn, vis_w[bp + "mlp.gate_proj.weight"], vis_w[bp + "mlp.gate_proj.bias"]).astype(mx.float32)
            u = linear_bf(mn, vis_w[bp + "mlp.up_proj.weight"], vis_w[bp + "mlp.up_proj.bias"]).astype(mx.float32)
            h = h + linear_bf((silu(g) * u).astype(mx.bfloat16), vis_w[bp + "mlp.down_proj.weight"], vis_w[bp + "mlp.down_proj.bias"])

        h = rms_norm(h, vis_w["post_layernorm.weight"], eps)
        n_merged = N // (v_m * v_m)
        ds_in = h.reshape(n_merged, v_m, v_m, vd_h).transpose(0, 3, 1, 2).reshape(n_merged, vd_h * v_m * v_m)
        ds_w = vis_w["downsample.weight"].reshape(v_out, -1)
        ds = linear_bf(ds_in, ds_w, vis_w["downsample.bias"])

        mp = linear_bf(ds, vis_w["merger.proj.weight"])
        mn = layer_norm_f32(mp, vis_w["merger.post_projection_norm.weight"], vis_w["merger.post_projection_norm.bias"], eps)
        mg = gelu_exact(mn)
        g = linear_bf(mg, vis_w["merger.gate_proj.weight"]).astype(mx.float32)
        u = linear_bf(mg, vis_w["merger.up_proj.weight"]).astype(mx.float32)
        return linear_bf((silu(g) * u).astype(mx.bfloat16), vis_w["merger.down_proj.weight"])

    def expand_kv(rd, kv_lat, k_pe):
        # kv_lat: [1, 1, S, kvl], k_pe: [1, 1, S, qr]
        S = kv_lat.shape[2]
        kv_exp = linear_bf(kv_lat, rd["self_attn.kv_b_proj.weight"]).reshape(1, S, nh, qn + vd).transpose(0, 2, 1, 3)
        k_nope = kv_exp[..., :qn]
        v = kv_exp[..., qn:]
        k_pe_b = mx.broadcast_to(k_pe, (1, nh, S, qr))
        return mx.concatenate([k_nope, k_pe_b], axis=-1), v

    def run_layer_ref(l_idx, x, pos_ids_3l, full_cache, swa_cache, prev_topk, prefix_kv):
        rd = ref_layers[l_idx]
        L = x.shape[1]
        xn = rms_norm(x, rd["input_layernorm.weight"], eps)
        qr_h = rms_norm(linear_bf(xn, rd["self_attn.q_a_proj.weight"]), rd["self_attn.q_a_layernorm.weight"], eps)
        q_st = linear_bf(qr_h, rd["self_attn.q_b_proj.weight"]).reshape(1, L, nh, qhd).transpose(0, 2, 1, 3)
        q_nope, q_pe = q_st[..., :qn], q_st[..., qn:]
        kva = linear_bf(xn, rd["self_attn.kv_a_proj_with_mqa.weight"])
        k_lat = rms_norm(kva[..., :kvl], rd["self_attn.kv_a_layernorm.weight"], eps).reshape(1, 1, L, kvl)
        k_pe = kva[..., kvl:].reshape(1, 1, L, qr)
        q_pe = apply_mrope_interleave(q_pe, pos_ids_3l, inv_freq, mrope_axes)
        k_pe = apply_mrope_interleave(k_pe, pos_ids_3l, inv_freq, mrope_axes)
        q_full = mx.concatenate([q_nope, q_pe], axis=-1)

        is_dual = prefix_kv is not None
        if not is_dual:
            prev_off = 0 if full_cache["kv"] is None else full_cache["kv"].shape[2]
            if full_cache["kv"] is None:
                full_cache["kv"], full_cache["pe"] = k_lat, k_pe
            else:
                full_cache["kv"] = mx.concatenate([full_cache["kv"], k_lat], axis=2)
                full_cache["pe"] = mx.concatenate([full_cache["pe"], k_pe], axis=2)
            all_kv, all_pe = full_cache["kv"], full_cache["pe"]
            S = all_kv.shape[2]

            # Indexer
            if tc["indexer_types"][l_idx] == "full":
                iq = linear_bf(qr_h, rd["self_attn.indexer.wq_b.weight"]).reshape(1, L, inh, ihd).transpose(0, 2, 1, 3)
                iq_rot = apply_mrope_interleave(iq[..., :qr], pos_ids_3l, inv_freq, mrope_axes)
                iq = normalized_hadamard(mx.concatenate([iq_rot, iq[..., qr:]], axis=-1))

                ik_raw = layer_norm_f32(
                    linear_bf(xn, rd["self_attn.indexer.wk.weight"]),
                    rd["self_attn.indexer.k_norm.weight"],
                    rd["self_attn.indexer.k_norm.bias"],
                    1e-6,
                ).reshape(1, 1, L, ihd)
                ik_rot = apply_mrope_interleave(ik_raw[..., :qr], pos_ids_3l, inv_freq, mrope_axes)
                ik = normalized_hadamard(mx.concatenate([ik_rot, ik_raw[..., qr:]], axis=-1))
                if full_cache["ik"] is None:
                    full_cache["ik"] = ik
                else:
                    full_cache["ik"] = mx.concatenate([full_cache["ik"], ik], axis=2)
                all_ik = full_cache["ik"]
                # Score in FP32
                dots = mx.matmul(iq.astype(mx.float32), all_ik.astype(mx.float32).transpose(0, 1, 3, 2)) * (ihd ** -0.5)
                relu = mx.maximum(dots, 0.0)
                wts = mx.matmul(xn.astype(mx.float32), rd["self_attn.indexer.weights_proj.weight"].astype(mx.float32).T) * (inh ** -0.5)
                sc = mx.sum(relu * wts.transpose(0, 2, 1)[:, :, :, None], axis=1)  # [1, L, S]
                q_p = np.arange(prev_off, prev_off + L)[:, None]
                k_p = np.arange(S)[None, :]
                sc_np = np.array(sc[0], dtype=np.float32)
                sc_np = np.where(k_p <= q_p, sc_np, -1e30)
                k_sel = min(index_topk, S)
                topk_np = np.argsort(-sc_np, axis=-1, kind="stable")[:, :k_sel]
                topk_out = topk_np
            else:
                topk_out = prev_topk

            K, V_mat = expand_kv(rd, all_kv, all_pe)
            q_p = np.arange(prev_off, prev_off + L)[:, None]
            k_p = np.arange(S)[None, :]
            allow = k_p <= q_p
            if S > index_topk:
                sel = np.zeros((L, S), dtype=bool)
                for r_i in range(L):
                    sel[r_i, topk_out[r_i]] = True
                allow = allow & sel
            mask = mx.array(np.where(allow, 0.0, -1e30).astype(np.float32))[None, None, :, :]
            scores = mx.matmul(q_full.astype(mx.float32), K.astype(mx.float32).transpose(0, 1, 3, 2)) * scale + mask
            probs = mx.softmax(scores, axis=-1)
            ao = mx.matmul(probs, V_mat.astype(mx.float32)).astype(mx.bfloat16)
            kv_ret = (all_kv, all_pe)
        else:
            prev_off = 0 if swa_cache["kv"] is None else swa_cache["kv"].shape[2]
            if swa_cache["kv"] is None:
                swa_cache["kv"], swa_cache["pe"] = k_lat, k_pe
            else:
                swa_cache["kv"] = mx.concatenate([swa_cache["kv"], k_lat], axis=2)
                swa_cache["pe"] = mx.concatenate([swa_cache["pe"], k_pe], axis=2)
            all_kv_b, all_pe_b = swa_cache["kv"], swa_cache["pe"]
            all_kv_a, all_pe_a = prefix_kv
            S = all_kv_a.shape[2]
            K_a, V_a = expand_kv(rd, all_kv_a, all_pe_a)
            K_b, V_b = expand_kv(rd, all_kv_b, all_pe_b)
            K = mx.concatenate([K_a, K_b], axis=2)
            V_mat = mx.concatenate([V_a, V_b], axis=2)
            q_p = np.arange(prev_off, prev_off + L)[:, None]
            k_p = np.arange(S)[None, :]
            allow_a = k_p <= q_p
            if S > index_topk:
                sel = np.zeros((L, S), dtype=bool)
                for r_i in range(L):
                    sel[r_i, prev_topk[r_i]] = True
                allow_a = allow_a & sel
            allow_b = (k_p <= q_p) & ((q_p - k_p) < swa_win)
            allow = np.concatenate([allow_a, allow_b], axis=-1)
            mask = mx.array(np.where(allow, 0.0, -1e30).astype(np.float32))[None, None, :, :]
            scores = mx.matmul(q_full.astype(mx.float32), K.astype(mx.float32).transpose(0, 1, 3, 2)) * scale + mask
            probs = mx.softmax(scores, axis=-1)
            ao = mx.matmul(probs, V_mat.astype(mx.float32)).astype(mx.bfloat16)
            topk_out = prev_topk
            kv_ret = (all_kv_b, all_pe_b)

        ao_flat = ao.transpose(0, 2, 1, 3).reshape(1, L, nh * vd)
        h = x + linear_bf(ao_flat, rd["self_attn.o_proj.weight"])

        post = rms_norm(h, rd["post_attention_layernorm.weight"], eps)
        if tc["mlp_layer_types"][l_idx] == "dense":
            g = linear_bf(post, rd["mlp.gate_proj.weight"]).astype(mx.float32)
            u = linear_bf(post, rd["mlp.up_proj.weight"]).astype(mx.float32)
            m_out = linear_bf((silu(g) * u).astype(mx.bfloat16), rd["mlp.down_proj.weight"])
        else:
            # Shared + 8-of-16 MoE (exact FP32 noaux_tc sigmoid)
            sg = linear_bf(post, rd["mlp.shared_experts.gate_proj.weight"]).astype(mx.float32)
            su = linear_bf(post, rd["mlp.shared_experts.up_proj.weight"]).astype(mx.float32)
            sh = linear_bf((silu(sg) * su).astype(mx.bfloat16), rd["mlp.shared_experts.down_proj.weight"])

            post32 = post[0].astype(mx.float32)
            gw32 = rd["mlp.gate.weight"].astype(mx.float32)
            orig_s = mx.sigmoid(mx.matmul(post32, gw32.T))
            bias_s = orig_s + rd["mlp.gate.e_score_correction_bias"]
            bs_np = np.array(bias_s, dtype=np.float32)
            os_np = np.array(orig_s, dtype=np.float32)
            wg = rd["mlp.switch_mlp.gate_proj.weight"]
            wu = rd["mlp.switch_mlp.up_proj.weight"]
            wd = rd["mlp.switch_mlp.down_proj.weight"]
            rows_out = []
            for t_i in range(L):
                idx = np.argsort(-bs_np[t_i], kind="stable")[: tc["num_experts_per_tok"]]
                sc_e = os_np[t_i, idx]
                sc_e = (sc_e / np.sum(sc_e)) * tc["routed_scaling_factor"]
                xt = post[:, t_i : t_i + 1, :]
                acc = mx.zeros((1, 1, H), dtype=mx.float32)
                for e_id, w_e in zip(idx, sc_e):
                    g = linear_bf(xt, wg[int(e_id)]).astype(mx.float32)
                    u = linear_bf(xt, wu[int(e_id)]).astype(mx.float32)
                    d = linear_bf((silu(g) * u).astype(mx.bfloat16), wd[int(e_id)]).astype(mx.float32)
                    acc = acc + d * float(w_e)
                rows_out.append(acc.astype(mx.bfloat16))
            routed = mx.concatenate(rows_out, axis=1)
            m_out = routed + sh

        return h + m_out, topk_out, kv_ret

    def run_model_ref(embeds, pos_ids_3l, full_caches, swa_caches):
        h = embeds
        prev_topk = None
        # Prelude (0..2)
        for l_i in range(2):
            h, prev_topk, _ = run_layer_ref(l_i, h, pos_ids_3l, full_caches[l_i], None, prev_topk, None)
        # Loop (2..4 x 2 cycles)
        first_topk, first_kv = [], []
        for cyc in range(2):
            ci = h
            gw, gb = damp_gates[cyc]
            gn = rms_norm_no_weight(ci, BF16_FINFO_EPS)
            beta = mx.sigmoid(linear_bf(gn, gw, gb).astype(mx.float32)).astype(mx.bfloat16)
            for off, l_i in enumerate(range(2, 4)):
                if cyc == 0:
                    h, cur_tk, kv = run_layer_ref(l_i, h, pos_ids_3l, full_caches[l_i], None, prev_topk, None)
                    prev_topk = cur_tk
                    first_topk.append(cur_tk)
                    first_kv.append(kv)
                else:
                    h, _, _ = run_layer_ref(l_i, h, pos_ids_3l, None, swa_caches[off], first_topk[off], first_kv[off])
            h = ci + beta * (h - ci)
        # Coda (4..6)
        for l_i in range(4, 6):
            h, prev_topk, _ = run_layer_ref(l_i, h, pos_ids_3l, full_caches[l_i], None, prev_topk, None)
        h = rms_norm(h, norm_w, eps)
        return linear_bf(h, lm_head)

    # 1. Text-only prefill (L=40 > topk=20 and > swa=12) + 8-step decode
    prompt_ids = mx.random.randint(1, 1000, (40,), dtype=mx.int32)
    mx.eval(prompt_ids)
    p_np = np.array(prompt_ids, dtype=np.int32)
    fc = [{"kv": None, "pe": None, "ik": None} for _ in range(6)]
    sc = [{"kv": None, "pe": None} for _ in range(2)]
    pos_p = np.broadcast_to(np.arange(40, dtype=np.int32)[None, :], (3, 40)).copy()
    prefill_logits = run_model_ref(embed[prompt_ids][None, :, :], pos_p, fc, sc)
    mx.eval(prefill_logits)

    dec_list = []
    cur_tok = int(mx.argmax(prefill_logits[0, -1]).item())
    for step in range(8):
        pos_d = np.full((3, 1), 40 + step, dtype=np.int32)
        lg = run_model_ref(embed[mx.array([cur_tok])][None, :, :], pos_d, fc, sc)
        mx.eval(lg)
        dec_list.append(lg)
        cur_tok = int(mx.argmax(lg[0, -1]).item())
    decode_logits = mx.concatenate(dec_list, axis=1)

    # 2. Vision Tower + Multimodal 3D MRoPE Splice (grid=[1, 4, 4] -> 16 patches -> 4 merged tokens!)
    grid_thw = [[1, 4, 4]]
    pv = (mx.random.normal((16, v_in_c * v_tp * v_ps * v_ps)) * 0.5).astype(mx.bfloat16)
    vis_out = ref_vision_forward(pv, grid_thw)
    mx.eval(vis_out)

    # Multimodal prompt: 10 text + <img_start> + 4 * <img_tok> + <img_end> + 12 text = 28 tokens (> topk=20, > swa=12!)
    mm_pre = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1018], dtype=np.int32)
    mm_img = np.array([1019, 1019, 1019, 1019], dtype=np.int32)
    mm_post = np.array([1020, 11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 222, 333], dtype=np.int32)
    mm_ids_np = np.concatenate([mm_pre, mm_img, mm_post])  # len = 28
    mm_ids = mx.array(mm_ids_np, dtype=mx.int32)

    # Exact HF 3D MRoPE positions for [11 text (0..10), 2x2 image (T=11, H=11..12, W=11..12), 13 text (13..25)] -> delta = 26 - 28 = -2!
    pos_mm = np.zeros((3, 28), dtype=np.int32)
    pos_mm[:, :11] = np.arange(11, dtype=np.int32)[None, :]
    # 2x2 image at start=11: (t,h,w) = (11,11,11), (11,11,12), (11,12,11), (11,12,12) -> max=12, next=13
    pos_mm[:, 11:15] = np.array([[11, 11, 11, 11], [11, 11, 12, 12], [11, 12, 11, 12]], dtype=np.int32)
    pos_mm[:, 15:] = np.arange(13, 26, dtype=np.int32)[None, :]
    rope_delta = 26 - 28  # -2

    mm_emb_parts = [
        embed[mx.array(mm_pre)][None, :, :],
        vis_out[None, :, :],
        embed[mx.array(mm_post)][None, :, :],
    ]
    mm_emb = mx.concatenate(mm_emb_parts, axis=1)
    fc_m = [{"kv": None, "pe": None, "ik": None} for _ in range(6)]
    sc_m = [{"kv": None, "pe": None} for _ in range(2)]
    mm_prefill_logits = run_model_ref(mm_emb, pos_mm, fc_m, sc_m)
    mx.eval(mm_prefill_logits)

    mm_dec_list = []
    m_tok = int(mx.argmax(mm_prefill_logits[0, -1]).item())
    for step in range(3):
        p_val = 28 + step + rope_delta  # 26, 27, 28!
        pos_md = np.full((3, 1), p_val, dtype=np.int32)
        lg = run_model_ref(embed[mx.array([m_tok])][None, :, :], pos_md, fc_m, sc_m)
        mx.eval(lg)
        mm_dec_list.append(lg)
        m_tok = int(mx.argmax(lg[0, -1]).item())
    mm_decode_logits = mx.concatenate(mm_dec_list, axis=1)

    save_safetensors_raw(
        OUT_DIR / "ref_outputs.safetensors",
        {
            "prompt_ids": arr_to_entry(prompt_ids),
            "prefill_logits": arr_to_entry(prefill_logits),
            "decode_logits": arr_to_entry(decode_logits),
            "pixel_values": arr_to_entry(pv),
            "image_grid_thw": arr_to_entry(mx.array(grid_thw, dtype=mx.int32)),
            "vision_pooler_output": arr_to_entry(vis_out),
            "mm_prompt_ids": arr_to_entry(mm_ids),
            "mm_prefill_logits": arr_to_entry(mm_prefill_logits),
            "mm_decode_logits": arr_to_entry(mm_decode_logits),
        },
    )
    print(f"Generated synthetic GLM-5.4 parity fixture at {OUT_DIR} cleanly!")


if __name__ == "__main__":
    main()
