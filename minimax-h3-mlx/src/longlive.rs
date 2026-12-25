//! Native OminiX-MLX 4-Mac Sequence-Parallel (`SP=4`) `LongLive-1.3B` (Causal KV-Cached Wan2.1-1.3B).
//!
//! Track 2 — True Interactive Sub-Second Real-Time Streaming (`<500 ms` TTFF, `24-45+ FPS`):
//!   - 30 causal Wan2.1 transformer blocks (`dim=1536`, `12 heads x 128`, `ffn=8960` GELU-tanh)
//!   - **4-Mac Sequence Parallel (`SP=4`)**: each Mac holds 1/4 of spatial tokens (`S_local = S/4`)
//!     and full 12 heads (`~1.4 GB` W8A8 / `~2.7 GB` BF16 — 0.5% of 256 GB RAM!).
//!     - ZERO communication on `LayerNorm`, `Q/K/V`, exact full-dim `WanRMSNorm(1536)`, `RoPE`,
//!       `sa_o`, `Cross-Attention`, `FFN0`, `GELU`, `FFN2`, and `head`!
//!     - ONLY **1 single TB5 RDMA `all_gather`** per block (on `[S_local, 2, 12, 128]` K+V = 4-7 MB),
//!       **6x fewer RDMA barriers** than TP=4 (30 comms/pass instead of 180)!
//!   - Local rolling KV cache with **3-frame Global Attention Sink + 9-frame Local Window**
//!   - 4-step warped rectified-flow DMD (`[1000, 750, 500, 250]` shift=5.0) + clean context KV commit
//!   - Live interactive prompt steering via **LongLive KV-Recache**!

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use mlx_rs::{
    error::Exception,
    fast::{layer_norm, rms_norm, scaled_dot_product_attention},
    nn::{gelu_approximate, silu},
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype,
};

use crate::{
    dist::Dist,
    dit::LinearT,
    fastk::{Launch, MetalKernel},
};

const WAN_DIM: i32 = 1536;
const WAN_HEADS: i32 = 12;
const WAN_HEAD_DIM: i32 = 128;
const WAN_LAYERS: usize = 30;
const WAN_EPS: f32 = 1e-6;
const WAN_FREQ_DIM: usize = 256;

// Fused LayerNorm(no affine, eps=1e-6) + AdaLN(e1, e0) + per-row INT8 quantize + zero-pad to M_pad!
// K = 1536 (k4 = 384 -> at most 2 float4 loads per thread, 100% register-resident, single global read!)
const WAN_LN_ADALN_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint M = params[0];
    constexpr uint K4 = 384; // 1536 / 4
    device char4* q4 = (device char4*)q_out;
    ulong base4 = ulong(row) * ulong(K4);

    if (row >= M) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        q4[base4 + tid] = char4(0);
        if (tid + 256 < K4) q4[base4 + tid + 256] = char4(0);
        return;
    }

    const device bfloat4* x4  = (const device bfloat4*)x;
    const device bfloat4* e04 = (const device bfloat4*)e0;
    const device bfloat4* e14 = (const device bfloat4*)e1;

    float4 v0 = float4(x4[base4 + tid]);
    float4 v1 = (tid + 256 < K4) ? float4(x4[base4 + tid + 256]) : float4(0.0f);

    float ls = (v0.x + v0.y + v0.z + v0.w) + ((tid + 256 < K4) ? (v1.x + v1.y + v1.z + v1.w) : 0.0f);
    float lq = dot(v0, v0) + ((tid + 256 < K4) ? dot(v1, v1) : 0.0f);
    float ss = simd_sum(ls);
    float sq = simd_sum(lq);
    threadgroup float sh_s[8];
    threadgroup float sh_q[8];
    if (lane == 0) { sh_s[sg_id] = ss; sh_q[sg_id] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_s = (sh_s[0]+sh_s[1]+sh_s[2]+sh_s[3]) + (sh_s[4]+sh_s[5]+sh_s[6]+sh_s[7]);
    float tot_q = (sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]) + (sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]);
    float mean = tot_s * (1.0f / 1536.0f);
    float var = max(tot_q * (1.0f / 1536.0f) - mean * mean, 0.0f);
    float inv_std = rsqrt(var + 1e-6f);

    float4 y0 = ((v0 - mean) * inv_std) * float4(e14[tid]) + float4(e04[tid]);
    float4 a0 = abs(y0);
    float lmax = max(max(a0.x, a0.y), max(a0.z, a0.w));
    float4 y1 = float4(0.0f);
    if (tid + 256 < K4) {
        y1 = ((v1 - mean) * inv_std) * float4(e14[tid + 256]) + float4(e04[tid + 256]);
        float4 a1 = abs(y1);
        lmax = max(lmax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }

    float sg_m = simd_max(lmax);
    if (lane == 0) sh_s[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh_s[0], sh_s[1]), max(sh_s[2], sh_s[3])),
                     max(max(sh_s[4], sh_s[5]), max(sh_s[6], sh_s[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    q4[base4 + tid] = char4(int4(clamp(rint(y0 * inv_sc), -127.0f, 127.0f)));
    if (tid + 256 < K4) {
        q4[base4 + tid + 256] = char4(int4(clamp(rint(y1 * inv_sc), -127.0f, 127.0f)));
    }
"#;

// Fused bias + GELU-tanh + per-row INT8 quantize + zero-pad to M_pad on [M, 8960]!
// Eliminates writing & re-reading 22-35 MB of [M, 8960] BF16 per block!
const WAN_BIAS_GELU_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint M = params[0];
    constexpr uint K4 = 2240; // 8960 / 4
    device char4* q4 = (device char4*)q_out;
    ulong base4 = ulong(row) * ulong(K4);

    if (row >= M) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        for (uint i = tid; i < K4; i += 256) q4[base4 + i] = char4(0);
        return;
    }

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* b4 = (const device bfloat4*)bias;
    float4 vals[9];
    float lmax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 9; ++j) {
        uint i = tid + j * 256;
        if (i < K4) {
            float4 z = float4(x4[base4 + i]) + float4(b4[i]);
            float4 inner = 0.7978845608f * (z + 0.044715f * z * z * z);
            float4 g = 0.5f * z * (1.0f + tanh(inner));
            vals[j] = g;
            float4 ag = abs(g);
            lmax = max(lmax, max(max(ag.x, ag.y), max(ag.z, ag.w)));
        }
    }

    float sg_m = simd_max(lmax);
    threadgroup float sh[8];
    if (lane == 0) sh[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh[0], sh[1]), max(sh[2], sh[3])),
                     max(max(sh[4], sh[5]), max(sh[6], sh[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    #pragma clang loop unroll(full)
    for (uint j = 0; j < 9; ++j) {
        uint i = tid + j * 256;
        if (i < K4) {
            q4[base4 + i] = char4(int4(clamp(rint(vals[j] * inv_sc), -127.0f, 127.0f)));
        }
    }
"#;

// Fused KV pack + per-head INT8 quantize: K, V [1, 12, S, 128] bf16 -> kv_q [S, 2, 12, 128] i8 + kv_s [S, 2, 12] bf16!
// Cuts SP=4 TB5 RDMA AllGather bandwidth IN HALF and removes 4 transpose/concat ops per block!
const WAN_KV_PACK_Q8_SRC: &str = r#"
    uint lane = thread_position_in_threadgroup.x; // 0..31 (4 elems/lane -> 128 dims!)
    uint hk   = threadgroup_position_in_grid.y;   // 0..23 (0..11 = K, 12..23 = V)
    uint s    = threadgroup_position_in_grid.z;   // 0..S-1
    uint S    = params[0];
    if (s >= S || hk >= 24) return;
    uint is_v = hk / 12;
    uint h    = hk - is_v * 12;

    const device bfloat4* src4 = (const device bfloat4*)(is_v ? V : K);
    device char4* dst4 = (device char4*)kv_q;
    ulong in_base4  = (ulong(h) * ulong(S) + ulong(s)) * 32 + ulong(lane);
    ulong out_base4 = ((ulong(s) * 2 + ulong(is_v)) * 12 + ulong(h)) * 32 + ulong(lane);

    float4 v = float4(src4[in_base4]);
    float4 av = abs(v);
    float lmax = max(max(av.x, av.y), max(av.z, av.w));
    float rmax = simd_max(lmax);
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (lane == 0) {
        kv_s[(ulong(s) * 2 + ulong(is_v)) * 12 + ulong(h)] = sc_bf;
    }
    dst4[out_base4] = char4(int4(clamp(rint(v * inv_sc), -127.0f, 127.0f)));
"#;

// Fused KV unpack + dequantize: kv_q [S_pad, 2, 12, 128] i8 + kv_s [S_pad, 2, 12] bf16 -> K_out, V_out [1, 12, S_full, 128] bf16!
const WAN_KV_UNPACK_Q8_SRC: &str = r#"
    uint lane = thread_position_in_grid.x; // 0..31
    uint s    = thread_position_in_grid.y; // 0..S_full-1
    uint h    = thread_position_in_grid.z; // 0..11
    uint S    = params[0];
    if (lane >= 32 || s >= S || h >= 12) return;

    const device char4* q4 = (const device char4*)kv_q;
    device bfloat4* ko4 = (device bfloat4*)K_out;
    device bfloat4* vo4 = (device bfloat4*)V_out;

    ulong k_in4 = ((ulong(s) * 2 + 0) * 12 + ulong(h)) * 32 + ulong(lane);
    ulong v_in4 = ((ulong(s) * 2 + 1) * 12 + ulong(h)) * 32 + ulong(lane);
    float ks = float(kv_s[(ulong(s) * 2 + 0) * 12 + ulong(h)]);
    float vs = float(kv_s[(ulong(s) * 2 + 1) * 12 + ulong(h)]);

    ulong out4 = (ulong(h) * ulong(S) + ulong(s)) * 32 + ulong(lane);
    ko4[out4] = bfloat4(float4(q4[k_in4]) * ks);
    vo4[out4] = bfloat4(float4(q4[v_in4]) * vs);
"#;

fn fused_wan_ln_adaln_q8(x: &Array, e0: &Array, e1: &Array) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_ln_adaln_q8",
            &["x", "e0", "e1", "params"],
            &["q_out", "s_out"],
            WAN_LN_ADALN_Q8_SRC,
            "",
        )
        .expect("create wan_ln_adaln_q8")
    });
    let m = x.shape()[0];
    let pad_m = ((m + 63) / 64) * 64;
    let params = Array::from_slice(&[m as u32], &[1]);
    let mut outs = kern.apply(
        &[x, e0, e1, &params],
        &Launch {
            outputs: &[(&[pad_m, WAN_DIM], Dtype::Int8), (&[pad_m], Dtype::Bfloat16)],
            grid: [256, pad_m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let s = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, s))
}

fn fused_wan_bias_gelu_q8(x: &Array, bias: &Array) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_bias_gelu_q8",
            &["x", "bias", "params"],
            &["q_out", "s_out"],
            WAN_BIAS_GELU_Q8_SRC,
            "",
        )
        .expect("create wan_bias_gelu_q8")
    });
    let m = x.shape()[0];
    let pad_m = ((m + 63) / 64) * 64;
    let params = Array::from_slice(&[m as u32], &[1]);
    let mut outs = kern.apply(
        &[x, bias, &params],
        &Launch {
            outputs: &[(&[pad_m, 8960], Dtype::Int8), (&[pad_m], Dtype::Bfloat16)],
            grid: [256, pad_m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let s = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, s))
}

fn fused_wan_kv_pack_q8(k: &Array, v: &Array) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_kv_pack_q8",
            &["K", "V", "params"],
            &["kv_q", "kv_s"],
            WAN_KV_PACK_Q8_SRC,
            "",
        )
        .expect("create wan_kv_pack_q8")
    });
    let s = k.shape()[2];
    let params = Array::from_slice(&[s as u32], &[1]);
    let mut outs = kern.apply(
        &[k, v, &params],
        &Launch {
            outputs: &[
                (&[s, 2, WAN_HEADS, WAN_HEAD_DIM], Dtype::Int8),
                (&[s, 2, WAN_HEADS], Dtype::Bfloat16),
            ],
            grid: [32, 24, s],
            threadgroup: [32, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sc = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, sc))
}

fn fused_wan_kv_unpack_q8(kv_q: &Array, kv_s: &Array, s_full: i32) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_kv_unpack_q8",
            &["kv_q", "kv_s", "params"],
            &["K_out", "V_out"],
            WAN_KV_UNPACK_Q8_SRC,
            "",
        )
        .expect("create wan_kv_unpack_q8")
    });
    let params = Array::from_slice(&[s_full as u32], &[1]);
    let mut outs = kern.apply(
        &[kv_q, kv_s, &params],
        &Launch {
            outputs: &[
                (&[1, WAN_HEADS, s_full, WAN_HEAD_DIM], Dtype::Bfloat16),
                (&[1, WAN_HEADS, s_full, WAN_HEAD_DIM], Dtype::Bfloat16),
            ],
            grid: [32, s_full, WAN_HEADS],
            threadgroup: [32, 4, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v_out = outs.pop().unwrap();
    let k_out = outs.pop().unwrap();
    Ok((k_out, v_out))
}

// Fused QKV split + exact full-dim WanRMSNorm(1536) on Q,K + 3D interleaved RoPE + direct Q INT8 quantize + transpose!
// Uses 12 simdgroups (384 threads, 1 simdgroup = 1 complete 128-dim head!) so Q quantization completes
// in-register via `simd_max` with ZERO extra barriers, eliminating 14.4 MB BF16 `q_r` + 150 `quant_q` launches/chunk!
const WAN_QKV_RMSNORM_ROPE_Q8_SRC: &str = r#"
    uint s     = threadgroup_position_in_grid.y;
    uint h     = simdgroup_index_in_threadgroup;   // 0..11 (1 simdgroup = 1 full 128-dim head!)
    uint lane  = thread_index_in_simdgroup;        // 0..31 (2 bfloat2 pairs = 4 floats/lane)
    uint S     = params[0];
    uint sq_pad = params[1];
    float scale_l2 = as_type<float>(params[2]);

    ulong out_q_row = ulong(h) * ulong(sq_pad) + ulong(s);
    if (s >= S) {
        device char4* qi4 = (device char4*)(q_i8 + out_q_row * 128ul);
        qi4[lane] = char4(0);
        if (lane == 0) q_scale[out_q_row] = 0.0f;
        return;
    }

    const device bfloat2* qkv2 = (const device bfloat2*)qkv;
    const device bfloat2* qw2  = (const device bfloat2*)qw;
    const device bfloat2* kw2  = (const device bfloat2*)kw;
    device bfloat2* K2 = (device bfloat2*)K_out;
    device bfloat2* V2 = (device bfloat2*)V_out;

    ulong row_base2 = ulong(s) * 2304ul; // 4608 / 2
    uint pg0 = h * 64u + lane;
    uint pg1 = pg0 + 32u;

    float2 qv0 = float2(qkv2[row_base2 + pg0]);
    float2 qv1 = float2(qkv2[row_base2 + pg1]);
    float2 kv0 = float2(qkv2[row_base2 + 768u + pg0]);
    float2 kv1 = float2(qkv2[row_base2 + 768u + pg1]);
    float2 vv0 = float2(qkv2[row_base2 + 1536u + pg0]);
    float2 vv1 = float2(qkv2[row_base2 + 1536u + pg1]);

    float sq = simd_sum(dot(qv0, qv0) + dot(qv1, qv1));
    float sk = simd_sum(dot(kv0, kv0) + dot(kv1, kv1));
    threadgroup float sh_q[12];
    threadgroup float sh_k[12];
    if (lane == 0) { sh_q[h] = sq; sh_k[h] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_q = (sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]) + (sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]) + (sh_q[8]+sh_q[9]+sh_q[10]+sh_q[11]);
    float tot_k = (sh_k[0]+sh_k[1]+sh_k[2]+sh_k[3]) + (sh_k[4]+sh_k[5]+sh_k[6]+sh_k[7]) + (sh_k[8]+sh_k[9]+sh_k[10]+sh_k[11]);
    float inv_q = rsqrt(tot_q * (1.0f / 1536.0f) + 1e-6f);
    float inv_k = rsqrt(tot_k * (1.0f / 1536.0f) + 1e-6f);

    ulong cs_base = ulong(s) * 64ul;
    float c0  = cos_buf[cs_base + ulong(lane)];
    float sn0 = sin_buf[cs_base + ulong(lane)];
    float c1  = cos_buf[cs_base + ulong(lane + 32u)];
    float sn1 = sin_buf[cs_base + ulong(lane + 32u)];

    float2 qn0 = qv0 * inv_q * float2(qw2[pg0]);
    float2 qn1 = qv1 * inv_q * float2(qw2[pg1]);
    float2 kn0 = kv0 * inv_k * float2(kw2[pg0]);
    float2 kn1 = kv1 * inv_k * float2(kw2[pg1]);

    float2 qr0 = float2(qn0.x * c0 - qn0.y * sn0, qn0.x * sn0 + qn0.y * c0);
    float2 qr1 = float2(qn1.x * c1 - qn1.y * sn1, qn1.x * sn1 + qn1.y * c1);
    float2 kr0 = float2(kn0.x * c0 - kn0.y * sn0, kn0.x * sn0 + kn0.y * c0);
    float2 kr1 = float2(kn1.x * c1 - kn1.y * sn1, kn1.x * sn1 + kn1.y * c1);

    ulong out2_base = (ulong(h) * ulong(S) + ulong(s)) * 64ul;
    K2[out2_base + ulong(lane)]       = bfloat2(kr0);
    K2[out2_base + ulong(lane + 32u)] = bfloat2(kr1);
    V2[out2_base + ulong(lane)]       = bfloat2(vv0);
    V2[out2_base + ulong(lane + 32u)] = bfloat2(vv1);

    // Per-head Q INT8 quantize in-register inside simdgroup `h` (ZERO barriers!)
    float amax = max(max(abs(qr0.x), abs(qr0.y)), max(abs(qr1.x), abs(qr1.y)));
    float rmax = simd_max(amax);
    float sc = max(rmax * (1.0f / 127.0f), 1e-8f);
    float inv_sc = 1.0f / sc;
    device char2* qi2 = (device char2*)(q_i8 + out_q_row * 128ul);
    qi2[lane]       = char2(int2(clamp(rint(qr0 * inv_sc), -127.0f, 127.0f)));
    qi2[lane + 32u] = char2(int2(clamp(rint(qr1 * inv_sc), -127.0f, 127.0f)));
    if (lane == 0) q_scale[out_q_row] = sc * scale_l2;
"#;

// Fused QKV split + exact full-dim WanRMSNorm(1536) on Q,K + 3D interleaved RoPE + transpose `[S_pad, 4608] -> 3 x [1, 12, S, 128]`!
// Replaces 8 separate launches (3 slices + 2 RMSNorms + 2 RoPE kernels + V transpose) with ONE register-resident pass!
const WAN_QKV_RMSNORM_ROPE_TRANSPOSE_SRC: &str = r#"
    uint s     = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x; // 0..255
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint S     = params[0];
    if (s >= S) return;

    const device bfloat2* qkv2 = (const device bfloat2*)qkv;
    const device bfloat2* qw2  = (const device bfloat2*)qw;
    const device bfloat2* kw2  = (const device bfloat2*)kw;
    device bfloat2* Q2 = (device bfloat2*)Q_out;
    device bfloat2* K2 = (device bfloat2*)K_out;
    device bfloat2* V2 = (device bfloat2*)V_out;

    ulong row_base2 = ulong(s) * 2304; // 4608 / 2
    float2 qv[3], kv[3], vv[3];
    float lq = 0.0f, lk = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 3; ++j) {
        uint pg = tid + j * 256; // 0..767 (exact 3 * 256!)
        qv[j] = float2(qkv2[row_base2 + pg]);
        kv[j] = float2(qkv2[row_base2 + 768 + pg]);
        vv[j] = float2(qkv2[row_base2 + 1536 + pg]);
        lq += dot(qv[j], qv[j]);
        lk += dot(kv[j], kv[j]);
    }
    float sq = simd_sum(lq);
    float sk = simd_sum(lk);
    threadgroup float sh_q[8];
    threadgroup float sh_k[8];
    if (lane == 0) { sh_q[sg_id] = sq; sh_k[sg_id] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_q = (sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]) + (sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]);
    float tot_k = (sh_k[0]+sh_k[1]+sh_k[2]+sh_k[3]) + (sh_k[4]+sh_k[5]+sh_k[6]+sh_k[7]);
    float inv_q = rsqrt(tot_q * (1.0f / 1536.0f) + 1e-6f);
    float inv_k = rsqrt(tot_k * (1.0f / 1536.0f) + 1e-6f);

    #pragma clang loop unroll(full)
    for (uint j = 0; j < 3; ++j) {
        uint pg = tid + j * 256;
        uint h  = pg >> 6;     // / 64 (0..11)
        uint p  = pg & 63u;    // % 64 (0..63)
        ulong cs_off = ulong(s) * 64 + ulong(p);
        float c  = cos_buf[cs_off];
        float sn = sin_buf[cs_off];

        float2 qn = qv[j] * inv_q * float2(qw2[pg]);
        float2 kn = kv[j] * inv_k * float2(kw2[pg]);
        ulong out2 = (ulong(h) * ulong(S) + ulong(s)) * 64 + ulong(p);
        Q2[out2] = bfloat2(float2(qn.x * c - qn.y * sn, qn.x * sn + qn.y * c));
        K2[out2] = bfloat2(float2(kn.x * c - kn.y * sn, kn.x * sn + kn.y * c));
        V2[out2] = bfloat2(vv[j]);
    }
"#;

// Fused WanRMSNorm(1536) + transpose `[S_pad, 1536] -> [1, 12, S, 128]` for Cross-Attention Q!
const WAN_RMSNORM_TRANSPOSE_SRC: &str = r#"
    uint s     = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x;
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint S     = params[0];
    if (s >= S) return;

    const device bfloat2* x2 = (const device bfloat2*)x;
    const device bfloat2* w2 = (const device bfloat2*)w;
    device bfloat2* O2 = (device bfloat2*)out;
    ulong row_base2 = ulong(s) * 768;

    float2 xv[3];
    float lq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 3; ++j) {
        uint pg = tid + j * 256;
        xv[j] = float2(x2[row_base2 + pg]);
        lq += dot(xv[j], xv[j]);
    }
    float sq = simd_sum(lq);
    threadgroup float sh[8];
    if (lane == 0) sh[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sh[0]+sh[1]+sh[2]+sh[3]) + (sh[4]+sh[5]+sh[6]+sh[7]);
    float inv = rsqrt(tot * (1.0f / 1536.0f) + 1e-6f);

    #pragma clang loop unroll(full)
    for (uint j = 0; j < 3; ++j) {
        uint pg = tid + j * 256;
        uint h  = pg >> 6;
        uint p  = pg & 63u;
        ulong out2 = (ulong(h) * ulong(S) + ulong(s)) * 64 + ulong(p);
        O2[out2] = bfloat2(xv[j] * inv * float2(w2[pg]));
    }
"#;

// Fused SDPA transpose + per-row INT8 quantize + zero-pad: `[1, 12, S, 128] bf16 -> [S_pad, 1536] i8 + [S_pad] bf16`!
const WAN_ATTN_OUT_Q8_PAD_SRC: &str = r#"
    uint row   = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x;
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint S     = params[0];
    constexpr uint K4 = 384;
    device char4* q4 = (device char4*)q_out;
    ulong out_base4 = ulong(row) * ulong(K4);

    if (row >= S) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        q4[out_base4 + tid] = char4(0);
        if (tid + 256 < K4) q4[out_base4 + tid + 256] = char4(0);
        return;
    }

    const device bfloat4* a4 = (const device bfloat4*)attn;
    uint h0 = tid >> 5; uint d0 = tid & 31u;
    float4 v0 = float4(a4[(ulong(h0) * ulong(S) + ulong(row)) * 32 + ulong(d0)]);
    float4 a0 = abs(v0);
    float lmax = max(max(a0.x, a0.y), max(a0.z, a0.w));

    float4 v1 = float4(0.0f);
    if (tid + 256 < K4) {
        uint i1 = tid + 256;
        uint h1 = i1 >> 5; uint d1 = i1 & 31u;
        v1 = float4(a4[(ulong(h1) * ulong(S) + ulong(row)) * 32 + ulong(d1)]);
        float4 a1 = abs(v1);
        lmax = max(lmax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    float sg_m = simd_max(lmax);
    threadgroup float sh[8];
    if (lane == 0) sh[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh[0], sh[1]), max(sh[2], sh[3])),
                     max(max(sh[4], sh[5]), max(sh[6], sh[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    q4[out_base4 + tid] = char4(int4(clamp(rint(v0 * inv_sc), -127.0f, 127.0f)));
    if (tid + 256 < K4) {
        q4[out_base4 + tid + 256] = char4(int4(clamp(rint(v1 * inv_sc), -127.0f, 127.0f)));
    }
"#;

// Fused Gate-Residual + Affine LayerNorm(norm3_w, norm3_b) + INT8 quantize + zero-pad!
// Replaces 7 separate memory passes (`slice + mul + add + f32 + layernorm + bf16 + pad + quant`) with ONE pass!
const WAN_GATE_RES_LN_AFFINE_Q8_SRC: &str = r#"
    uint row   = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x;
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint M     = params[0];
    constexpr uint K4 = 384;
    device char4* q4 = (device char4*)q_out;
    ulong base4 = ulong(row) * ulong(K4);

    if (row >= M) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        q4[base4 + tid] = char4(0);
        if (tid + 256 < K4) q4[base4 + tid + 256] = char4(0);
        return;
    }

    const device bfloat4* x4   = (const device bfloat4*)x;
    const device bfloat4* o4   = (const device bfloat4*)sa_o;
    const device bfloat4* g4   = (const device bfloat4*)e2;
    const device float4*  nw4  = (const device float4*)nw;
    const device float4*  nb4  = (const device float4*)nb;
    device bfloat4* xm4 = (device bfloat4*)x_mid;

    float4 v0 = float4(x4[base4 + tid]) + float4(o4[base4 + tid]) * float4(g4[tid]);
    xm4[base4 + tid] = bfloat4(v0);
    v0 = float4(bfloat4(v0)); // match exact bf16 residual value

    float4 v1 = float4(0.0f);
    if (tid + 256 < K4) {
        v1 = float4(x4[base4 + tid + 256]) + float4(o4[base4 + tid + 256]) * float4(g4[tid + 256]);
        xm4[base4 + tid + 256] = bfloat4(v1);
        v1 = float4(bfloat4(v1));
    }

    float ls = (v0.x + v0.y + v0.z + v0.w) + ((tid + 256 < K4) ? (v1.x + v1.y + v1.z + v1.w) : 0.0f);
    float lq = dot(v0, v0) + ((tid + 256 < K4) ? dot(v1, v1) : 0.0f);
    float ss = simd_sum(ls);
    float sq = simd_sum(lq);
    threadgroup float sh_s[8];
    threadgroup float sh_q[8];
    if (lane == 0) { sh_s[sg_id] = ss; sh_q[sg_id] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_s = (sh_s[0]+sh_s[1]+sh_s[2]+sh_s[3]) + (sh_s[4]+sh_s[5]+sh_s[6]+sh_s[7]);
    float tot_q = (sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]) + (sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]);
    float mean = tot_s * (1.0f / 1536.0f);
    float var = max(tot_q * (1.0f / 1536.0f) - mean * mean, 0.0f);
    float inv_std = rsqrt(var + 1e-6f);

    float4 y0 = ((v0 - mean) * inv_std) * nw4[tid] + nb4[tid];
    float4 a0 = abs(y0);
    float lmax = max(max(a0.x, a0.y), max(a0.z, a0.w));
    float4 y1 = float4(0.0f);
    if (tid + 256 < K4) {
        y1 = ((v1 - mean) * inv_std) * nw4[tid + 256] + nb4[tid + 256];
        float4 a1 = abs(y1);
        lmax = max(lmax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    float sg_m = simd_max(lmax);
    if (lane == 0) sh_s[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh_s[0], sh_s[1]), max(sh_s[2], sh_s[3])),
                     max(max(sh_s[4], sh_s[5]), max(sh_s[6], sh_s[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    q4[base4 + tid] = char4(int4(clamp(rint(y0 * inv_sc), -127.0f, 127.0f)));
    if (tid + 256 < K4) {
        q4[base4 + tid + 256] = char4(int4(clamp(rint(y1 * inv_sc), -127.0f, 127.0f)));
    }
"#;

// Fused Cross-Attn Residual + LayerNorm(no affine) + AdaLN(e4, e3) + INT8 quantize + zero-pad!
const WAN_RES_LN_ADALN_Q8_SRC: &str = r#"
    uint row   = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x;
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint M     = params[0];
    constexpr uint K4 = 384;
    device char4* q4 = (device char4*)q_out;
    ulong base4 = ulong(row) * ulong(K4);

    if (row >= M) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        q4[base4 + tid] = char4(0);
        if (tid + 256 < K4) q4[base4 + tid + 256] = char4(0);
        return;
    }

    const device bfloat4* x4  = (const device bfloat4*)x;
    const device bfloat4* o4  = (const device bfloat4*)ca_o;
    const device bfloat4* e34 = (const device bfloat4*)e3;
    const device bfloat4* e44 = (const device bfloat4*)e4;
    device bfloat4* xo4 = (device bfloat4*)x_out;

    float4 v0 = float4(x4[base4 + tid]) + float4(o4[base4 + tid]);
    xo4[base4 + tid] = bfloat4(v0);
    v0 = float4(bfloat4(v0));

    float4 v1 = float4(0.0f);
    if (tid + 256 < K4) {
        v1 = float4(x4[base4 + tid + 256]) + float4(o4[base4 + tid + 256]);
        xo4[base4 + tid + 256] = bfloat4(v1);
        v1 = float4(bfloat4(v1));
    }

    float ls = (v0.x + v0.y + v0.z + v0.w) + ((tid + 256 < K4) ? (v1.x + v1.y + v1.z + v1.w) : 0.0f);
    float lq = dot(v0, v0) + ((tid + 256 < K4) ? dot(v1, v1) : 0.0f);
    float ss = simd_sum(ls);
    float sq = simd_sum(lq);
    threadgroup float sh_s[8];
    threadgroup float sh_q[8];
    if (lane == 0) { sh_s[sg_id] = ss; sh_q[sg_id] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_s = (sh_s[0]+sh_s[1]+sh_s[2]+sh_s[3]) + (sh_s[4]+sh_s[5]+sh_s[6]+sh_s[7]);
    float tot_q = (sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]) + (sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]);
    float mean = tot_s * (1.0f / 1536.0f);
    float var = max(tot_q * (1.0f / 1536.0f) - mean * mean, 0.0f);
    float inv_std = rsqrt(var + 1e-6f);

    float4 y0 = ((v0 - mean) * inv_std) * float4(e44[tid]) + float4(e34[tid]);
    float4 a0 = abs(y0);
    float lmax = max(max(a0.x, a0.y), max(a0.z, a0.w));
    float4 y1 = float4(0.0f);
    if (tid + 256 < K4) {
        y1 = ((v1 - mean) * inv_std) * float4(e44[tid + 256]) + float4(e34[tid + 256]);
        float4 a1 = abs(y1);
        lmax = max(lmax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    float sg_m = simd_max(lmax);
    if (lane == 0) sh_s[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh_s[0], sh_s[1]), max(sh_s[2], sh_s[3])),
                     max(max(sh_s[4], sh_s[5]), max(sh_s[6], sh_s[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    q4[base4 + tid] = char4(int4(clamp(rint(y0 * inv_sc), -127.0f, 127.0f)));
    if (tid + 256 < K4) {
        q4[base4 + tid + 256] = char4(int4(clamp(rint(y1 * inv_sc), -127.0f, 127.0f)));
    }
"#;

// Fused FFN Gate-Residual (`x2 + ff_out * e5`) + NEXT Block LayerNorm(no affine) + AdaLN(ne1, ne0) + INT8 quantize + zero-pad!
// Eliminates 5 launches & 2 full BF16 tensor passes between every pair of consecutive blocks!
const WAN_FFN_GATE_RES_NEXT_LN_Q8_SRC: &str = r#"
    uint row   = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x;
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint M     = params[0];
    constexpr uint K4 = 384;
    device char4* q4 = (device char4*)q_out;
    ulong base4 = ulong(row) * ulong(K4);

    if (row >= M) {
        if (tid == 0) s_out[row] = bfloat(1e-8f);
        q4[base4 + tid] = char4(0);
        if (tid + 256 < K4) q4[base4 + tid + 256] = char4(0);
        return;
    }

    const device bfloat4* x4   = (const device bfloat4*)x2;
    const device bfloat4* f4   = (const device bfloat4*)ff_out;
    const device bfloat4* e54  = (const device bfloat4*)e5;
    const device bfloat4* ne04 = (const device bfloat4*)ne0;
    const device bfloat4* ne14 = (const device bfloat4*)ne1;
    device bfloat4* xo4 = (device bfloat4*)x_next;

    float4 v0 = float4(x4[base4 + tid]) + float4(f4[base4 + tid]) * float4(e54[tid]);
    xo4[base4 + tid] = bfloat4(v0);
    v0 = float4(bfloat4(v0));

    float4 v1 = float4(0.0f);
    if (tid + 256 < K4) {
        v1 = float4(x4[base4 + tid + 256]) + float4(f4[base4 + tid + 256]) * float4(e54[tid + 256]);
        xo4[base4 + tid + 256] = bfloat4(v1);
        v1 = float4(bfloat4(v1));
    }

    float ls = (v0.x + v0.y + v0.z + v0.w) + ((tid + 256 < K4) ? (v1.x + v1.y + v1.z + v1.w) : 0.0f);
    float lq = dot(v0, v0) + ((tid + 256 < K4) ? dot(v1, v1) : 0.0f);
    float ss = simd_sum(ls);
    float sq = simd_sum(lq);
    threadgroup float sh_s[8];
    threadgroup float sh_q[8];
    if (lane == 0) { sh_s[sg_id] = ss; sh_q[sg_id] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_s = (sh_s[0]+sh_s[1]+sh_s[2]+sh_s[3]) + (sh_s[4]+sh_s[5]+sh_s[6]+sh_s[7]);
    float tot_q = (sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]) + (sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]);
    float mean = tot_s * (1.0f / 1536.0f);
    float var = max(tot_q * (1.0f / 1536.0f) - mean * mean, 0.0f);
    float inv_std = rsqrt(var + 1e-6f);

    float4 y0 = ((v0 - mean) * inv_std) * float4(ne14[tid]) + float4(ne04[tid]);
    float4 a0 = abs(y0);
    float lmax = max(max(a0.x, a0.y), max(a0.z, a0.w));
    float4 y1 = float4(0.0f);
    if (tid + 256 < K4) {
        y1 = ((v1 - mean) * inv_std) * float4(ne14[tid + 256]) + float4(ne04[tid + 256]);
        float4 a1 = abs(y1);
        lmax = max(lmax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    float sg_m = simd_max(lmax);
    if (lane == 0) sh_s[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh_s[0], sh_s[1]), max(sh_s[2], sh_s[3])),
                     max(max(sh_s[4], sh_s[5]), max(sh_s[6], sh_s[7])));
    bfloat sc_bf = bfloat(max(rmax / 127.0f, 1e-8f));
    float inv_sc = 1.0f / float(sc_bf);
    if (tid == 0) s_out[row] = sc_bf;

    q4[base4 + tid] = char4(int4(clamp(rint(y0 * inv_sc), -127.0f, 127.0f)));
    if (tid + 256 < K4) {
        q4[base4 + tid + 256] = char4(int4(clamp(rint(y1 * inv_sc), -127.0f, 127.0f)));
    }
"#;

// Fused FFN Gate-Residual ONLY (`x2 + ff_out * e5`, 1 launch instead of slice+mul+add+cast!).
const WAN_FFN_GATE_RES_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint M   = params[0];
    if (row >= M) return;
    constexpr uint K4 = 384;
    ulong base4 = ulong(row) * ulong(K4);
    const device bfloat4* x4  = (const device bfloat4*)x2;
    const device bfloat4* f4  = (const device bfloat4*)ff_out;
    const device bfloat4* e54 = (const device bfloat4*)e5;
    device bfloat4* xo4 = (device bfloat4*)x_out;
    xo4[base4 + tid] = bfloat4(float4(x4[base4 + tid]) + float4(f4[base4 + tid]) * float4(e54[tid]));
    if (tid + 256 < K4) {
        xo4[base4 + tid + 256] = bfloat4(float4(x4[base4 + tid + 256]) + float4(f4[base4 + tid + 256]) * float4(e54[tid + 256]));
    }
"#;

// Pack `[S, 1536] bf16` -> `[S, 1540] int8` (last 4 bytes hold f32/bf16 row scale -> HALF-BANDWIDTH 1-call RDMA!).
const WAN_PACK_ACT_I8_SRC: &str = r#"
    uint row   = threadgroup_position_in_grid.y;
    uint tid   = thread_position_in_threadgroup.x;
    uint lane  = thread_index_in_simdgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    constexpr uint K4 = 384;
    constexpr uint P4 = 385; // 1540 / 4
    const device bfloat4* x4 = (const device bfloat4*)x;
    device char4* p4 = (device char4*)packed;
    ulong in_base4  = ulong(row) * ulong(K4);
    ulong out_base4 = ulong(row) * ulong(P4);

    float4 v0 = float4(x4[in_base4 + tid]);
    float4 a0 = abs(v0);
    float lmax = max(max(a0.x, a0.y), max(a0.z, a0.w));
    float4 v1 = float4(0.0f);
    if (tid + 256 < K4) {
        v1 = float4(x4[in_base4 + tid + 256]);
        float4 a1 = abs(v1);
        lmax = max(lmax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    float sg_m = simd_max(lmax);
    threadgroup float sh[8];
    if (lane == 0) sh[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(max(sh[0], sh[1]), max(sh[2], sh[3])),
                     max(max(sh[4], sh[5]), max(sh[6], sh[7])));
    float sc = max(rmax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) {
        *(device float*)(p4 + out_base4 + K4) = sc;
    }
    p4[out_base4 + tid] = char4(int4(clamp(rint(v0 * inv_sc), -127.0f, 127.0f)));
    if (tid + 256 < K4) {
        p4[out_base4 + tid + 256] = char4(int4(clamp(rint(v1 * inv_sc), -127.0f, 127.0f)));
    }
"#;

// Unpack `[S, 1540] int8` -> `[S, 1536] bf16` on receiving PP=4 rank!
const WAN_UNPACK_ACT_I8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    constexpr uint K4 = 384;
    constexpr uint P4 = 385;
    const device char4* p4 = (const device char4*)packed;
    device bfloat4* x4 = (device bfloat4*)x_out;
    ulong in_base4  = ulong(row) * ulong(P4);
    ulong out_base4 = ulong(row) * ulong(K4);
    float sc = *(const device float*)(p4 + in_base4 + K4);
    x4[out_base4 + tid] = bfloat4(float4(p4[in_base4 + tid]) * sc);
    if (tid + 256 < K4) {
        x4[out_base4 + tid + 256] = bfloat4(float4(p4[in_base4 + tid + 256]) * sc);
    }
"#;

fn fused_wan_qkv_rmsnorm_rope_q8(
    qkv: &Array,
    qw: &Array,
    kw: &Array,
    cos: &Array,
    sin: &Array,
    s: i32,
    attn_scale: f32,
) -> Result<(Array, Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_qkv_rmsnorm_rope_q8_v1",
            &["qkv", "qw", "kw", "cos_buf", "sin_buf", "params"],
            &["q_i8", "q_scale", "K_out", "V_out"],
            WAN_QKV_RMSNORM_ROPE_Q8_SRC,
            "",
        )
        .expect("create wan_qkv_rmsnorm_rope_q8_v1")
    });
    let sq_pad = ((s + 31) / 32) * 32;
    let scale_l2_bits = (attn_scale * 1.4426950408889634f32).to_bits();
    let params = Array::from_slice(&[s as u32, sq_pad as u32, scale_l2_bits], &[3]);
    let mut outs = kern.apply(
        &[qkv, qw, kw, cos, sin, &params],
        &Launch {
            outputs: &[
                (&[WAN_HEADS, sq_pad, WAN_HEAD_DIM], Dtype::Int8),
                (&[WAN_HEADS, sq_pad], Dtype::Float32),
                (&[1, WAN_HEADS, s, WAN_HEAD_DIM], Dtype::Bfloat16),
                (&[1, WAN_HEADS, s, WAN_HEAD_DIM], Dtype::Bfloat16),
            ],
            grid: [384, sq_pad, 1],
            threadgroup: [384, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v_out = outs.pop().unwrap();
    let k_out = outs.pop().unwrap();
    let q_scale = outs.pop().unwrap();
    let q_i8 = outs.pop().unwrap();
    Ok((q_i8, q_scale, k_out, v_out))
}

fn fused_wan_ffn_gate_res_next_ln_q8(
    x2: &Array,
    ff_out: &Array,
    e5: &Array,
    ne0: &Array,
    ne1: &Array,
) -> Result<(Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_ffn_gate_res_next_ln_q8",
            &["x2", "ff_out", "e5", "ne0", "ne1", "params"],
            &["x_next", "q_out", "s_out"],
            WAN_FFN_GATE_RES_NEXT_LN_Q8_SRC,
            "",
        )
        .expect("create wan_ffn_gate_res_next_ln_q8")
    });
    let m = x2.shape()[0];
    let pad_m = ((m + 63) / 64) * 64;
    let params = Array::from_slice(&[m as u32], &[1]);
    let mut outs = kern.apply(
        &[x2, ff_out, e5, ne0, ne1, &params],
        &Launch {
            outputs: &[
                (&[m, WAN_DIM], Dtype::Bfloat16),
                (&[pad_m, WAN_DIM], Dtype::Int8),
                (&[pad_m], Dtype::Bfloat16),
            ],
            grid: [256, pad_m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sc = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    let xn = outs.pop().unwrap();
    Ok((xn, q, sc))
}

fn fused_wan_ffn_gate_res(x2: &Array, ff_out: &Array, e5: &Array) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_ffn_gate_res",
            &["x2", "ff_out", "e5", "params"],
            &["x_out"],
            WAN_FFN_GATE_RES_SRC,
            "",
        )
        .expect("create wan_ffn_gate_res")
    });
    let m = x2.shape()[0];
    let params = Array::from_slice(&[m as u32], &[1]);
    let outs = kern.apply(
        &[x2, ff_out, e5, &params],
        &Launch {
            outputs: &[(&[m, WAN_DIM], Dtype::Bfloat16)],
            grid: [256, m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

fn fused_wan_pack_act_i8(x: &Array) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new("wan_pack_act_i8", &["x"], &["packed"], WAN_PACK_ACT_I8_SRC, "")
            .expect("create wan_pack_act_i8")
    });
    let m = x.shape()[0];
    let outs = kern.apply(
        &[x],
        &Launch {
            outputs: &[(&[m, WAN_DIM + 4], Dtype::Int8)],
            grid: [256, m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

fn fused_wan_unpack_act_i8(packed: &Array) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new("wan_unpack_act_i8", &["packed"], &["x_out"], WAN_UNPACK_ACT_I8_SRC, "")
            .expect("create wan_unpack_act_i8")
    });
    let m = packed.shape()[0];
    let outs = kern.apply(
        &[packed],
        &Launch {
            outputs: &[(&[m, WAN_DIM], Dtype::Bfloat16)],
            grid: [256, m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

fn pp_i8_rdma_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OMINIX_PP_I8_RDMA")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

fn fused_wan_qkv_rmsnorm_rope_transpose(
    qkv: &Array,
    qw: &Array,
    kw: &Array,
    cos: &Array,
    sin: &Array,
    s: i32,
) -> Result<(Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_qkv_rmsnorm_rope_transpose",
            &["qkv", "qw", "kw", "cos_buf", "sin_buf", "params"],
            &["Q_out", "K_out", "V_out"],
            WAN_QKV_RMSNORM_ROPE_TRANSPOSE_SRC,
            "",
        )
        .expect("create wan_qkv_rmsnorm_rope_transpose")
    });
    let params = Array::from_slice(&[s as u32], &[1]);
    let mut outs = kern.apply(
        &[qkv, qw, kw, cos, sin, &params],
        &Launch {
            outputs: &[
                (&[1, WAN_HEADS, s, WAN_HEAD_DIM], Dtype::Bfloat16),
                (&[1, WAN_HEADS, s, WAN_HEAD_DIM], Dtype::Bfloat16),
                (&[1, WAN_HEADS, s, WAN_HEAD_DIM], Dtype::Bfloat16),
            ],
            grid: [256, s, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v = outs.pop().unwrap();
    let k = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, k, v))
}

fn fused_wan_rmsnorm_transpose(x: &Array, w: &Array, s: i32) -> Result<Array, Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_rmsnorm_transpose",
            &["x", "w", "params"],
            &["out"],
            WAN_RMSNORM_TRANSPOSE_SRC,
            "",
        )
        .expect("create wan_rmsnorm_transpose")
    });
    let params = Array::from_slice(&[s as u32], &[1]);
    let outs = kern.apply(
        &[x, w, &params],
        &Launch {
            outputs: &[(&[1, WAN_HEADS, s, WAN_HEAD_DIM], Dtype::Bfloat16)],
            grid: [256, s, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    Ok(outs.into_iter().next().unwrap())
}

fn fused_wan_attn_out_q8_pad(attn: &Array, s: i32) -> Result<(Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_attn_out_q8_pad",
            &["attn", "params"],
            &["q_out", "s_out"],
            WAN_ATTN_OUT_Q8_PAD_SRC,
            "",
        )
        .expect("create wan_attn_out_q8_pad")
    });
    let pad_s = ((s + 63) / 64) * 64;
    let params = Array::from_slice(&[s as u32], &[1]);
    let mut outs = kern.apply(
        &[attn, &params],
        &Launch {
            outputs: &[(&[pad_s, WAN_DIM], Dtype::Int8), (&[pad_s], Dtype::Bfloat16)],
            grid: [256, pad_s, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sc = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, sc))
}

fn fused_wan_gate_res_ln_affine_q8(
    x: &Array,
    sa_o: &Array,
    e2: &Array,
    nw: &Array,
    nb: &Array,
) -> Result<(Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_gate_res_ln_affine_q8",
            &["x", "sa_o", "e2", "nw", "nb", "params"],
            &["x_mid", "q_out", "s_out"],
            WAN_GATE_RES_LN_AFFINE_Q8_SRC,
            "",
        )
        .expect("create wan_gate_res_ln_affine_q8")
    });
    let m = x.shape()[0];
    let pad_m = ((m + 63) / 64) * 64;
    let params = Array::from_slice(&[m as u32], &[1]);
    let mut outs = kern.apply(
        &[x, sa_o, e2, nw, nb, &params],
        &Launch {
            outputs: &[
                (&[m, WAN_DIM], Dtype::Bfloat16),
                (&[pad_m, WAN_DIM], Dtype::Int8),
                (&[pad_m], Dtype::Bfloat16),
            ],
            grid: [256, pad_m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sc = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    let xm = outs.pop().unwrap();
    Ok((xm, q, sc))
}

fn fused_wan_res_ln_adaln_q8(
    x: &Array,
    ca_o: &Array,
    e3: &Array,
    e4: &Array,
) -> Result<(Array, Array, Array), Exception> {
    static K: OnceLock<MetalKernel> = OnceLock::new();
    let kern = K.get_or_init(|| {
        MetalKernel::new(
            "wan_res_ln_adaln_q8",
            &["x", "ca_o", "e3", "e4", "params"],
            &["x_out", "q_out", "s_out"],
            WAN_RES_LN_ADALN_Q8_SRC,
            "",
        )
        .expect("create wan_res_ln_adaln_q8")
    });
    let m = x.shape()[0];
    let pad_m = ((m + 63) / 64) * 64;
    let params = Array::from_slice(&[m as u32], &[1]);
    let mut outs = kern.apply(
        &[x, ca_o, e3, e4, &params],
        &Launch {
            outputs: &[
                (&[m, WAN_DIM], Dtype::Bfloat16),
                (&[pad_m, WAN_DIM], Dtype::Int8),
                (&[pad_m], Dtype::Bfloat16),
            ],
            grid: [256, pad_m, 1],
            threadgroup: [256, 1, 1],
            ints: &[],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let sc = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    let xo = outs.pop().unwrap();
    Ok((xo, q, sc))
}

/// Precomputed Wan2.1 3D interleaved complex RoPE tables (`theta = 10000`, `22(t) + 21(h) + 21(w) = 64` pairs).
pub struct WanRopeTable {
    t_cos: Vec<f32>,
    t_sin: Vec<f32>,
    h_cos: Vec<f32>,
    h_sin: Vec<f32>,
    w_cos: Vec<f32>,
    w_sin: Vec<f32>,
}

impl WanRopeTable {
    pub fn new(max_t: usize, max_hw: usize) -> Self {
        let make = |max_n: usize, dim: usize| -> (Vec<f32>, Vec<f32>) {
            let half = dim / 2;
            let mut cs = Vec::with_capacity(max_n * half);
            let mut sn = Vec::with_capacity(max_n * half);
            for pos in 0..max_n {
                for i in 0..half {
                    let freq = 1.0f64 / 10000.0f64.powf((2 * i) as f64 / (dim as f64));
                    let ang = (pos as f64) * freq;
                    cs.push(ang.cos() as f32);
                    sn.push(ang.sin() as f32);
                }
            }
            (cs, sn)
        };
        let (t_cos, t_sin) = make(max_t, 44);
        let (h_cos, h_sin) = make(max_hw, 42);
        let (w_cos, w_sin) = make(max_hw, 42);
        Self { t_cos, t_sin, h_cos, h_sin, w_cos, w_sin }
    }

    /// Build `(cos, sin)` each `[S, 64]` f32 for latent frame range `start_frame..start_frame+f`.
    pub fn slice_chunk(&self, start_frame: usize, f: usize, h: usize, w: usize) -> (Array, Array) {
        let n = f * h * w;
        let mut cs = Vec::with_capacity(n * 64);
        let mut sn = Vec::with_capacity(n * 64);
        for fi in 0..f {
            let tf = (start_frame + fi).min((self.t_cos.len() / 22) - 1);
            let tc = &self.t_cos[tf * 22..(tf + 1) * 22];
            let ts = &self.t_sin[tf * 22..(tf + 1) * 22];
            for hi in 0..h {
                let hc = &self.h_cos[hi * 21..(hi + 1) * 21];
                let hs = &self.h_sin[hi * 21..(hi + 1) * 21];
                for wi in 0..w {
                    let wc = &self.w_cos[wi * 21..(wi + 1) * 21];
                    let ws = &self.w_sin[wi * 21..(wi + 1) * 21];
                    cs.extend_from_slice(tc);
                    cs.extend_from_slice(hc);
                    cs.extend_from_slice(wc);
                    sn.extend_from_slice(ts);
                    sn.extend_from_slice(hs);
                    sn.extend_from_slice(ws);
                }
            }
        }
        (
            Array::from_slice(&cs, &[n as i32, 64]),
            Array::from_slice(&sn, &[n as i32, 64]),
        )
    }
}

fn sinusoidal_1d(timesteps: &[f32], dim: usize) -> Array {
    let half = dim / 2;
    let mut out = Vec::with_capacity(timesteps.len() * dim);
    for &t in timesteps {
        let tf = t as f64;
        for i in 0..half {
            let w = 10000.0f64.powf(-(i as f64) / (half as f64));
            out.push((tf * w).cos() as f32);
        }
        for i in 0..half {
            let w = 10000.0f64.powf(-(i as f64) / (half as f64));
            out.push((tf * w).sin() as f32);
        }
    }
    Array::from_slice(&out, &[timesteps.len() as i32, dim as i32])
}

/// Per-block rolling KV cache with Global Attention Sink (`sink_tokens`) + Local Window (`max_tokens`).
pub struct BlockKvCache {
    pub k: Option<Array>, // [1, 12, cur_len, 128]
    pub v: Option<Array>,
    pub past_sage: Option<crate::nax_sage::SageKvPast>, // Pre-quantized frozen past INT8 KV (zero requantize!)
    pub global_end_frame: usize,
    pub cross_k: Option<Array>, // [1, 12, 512, 128]
    pub cross_v: Option<Array>,
}

impl BlockKvCache {
    pub fn new() -> Self {
        Self { k: None, v: None, past_sage: None, global_end_frame: 0, cross_k: None, cross_v: None }
    }
    pub fn clear_cross(&mut self) {
        self.cross_k = None;
        self.cross_v = None;
    }
    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
        self.past_sage = None;
        self.global_end_frame = 0;
        self.cross_k = None;
        self.cross_v = None;
    }
}

struct CausalWanBlock {
    // Full 12-head weights (~45 MB/block in W8A8, ~90 MB in BF16!)
    sa_qkv: LinearT,       // Fused [4608, 1536] Q+K+V for 1 single 194 TOP/s NAX call!
    sa_o: LinearT,
    sa_norm_q_w: Array,
    sa_norm_k_w: Array,
    norm3_w: Array,
    norm3_b: Array,
    ca_q: LinearT,
    ca_k: LinearT,
    ca_v: LinearT,
    ca_o: LinearT,
    ca_norm_q_w: Array,
    ca_norm_k_w: Array,
    ffn0: LinearT,         // bias fused into wan_bias_gelu_q8 when per-channel W8A8!
    ffn0_bias: Array,
    ffn2: LinearT,
    modulation: Array,     // [6, 1536] f32
    use_q8_fast: bool,
}

impl CausalWanBlock {
    fn load(
        raw: &HashMap<String, Array>,
        idx: usize,
        nax_group: Option<i32>,
    ) -> Result<Self, Exception> {
        let p = format!("blocks.{idx}");
        let get = |k: &str| -> Result<Array, Exception> {
            raw.get(&format!("{p}.{k}"))
                .cloned()
                .ok_or_else(|| Exception::custom(format!("longlive missing {p}.{k}")))
        };
        let lin = |name: &str| -> Result<LinearT, Exception> {
            let w = get(&format!("{name}.weight"))?.as_dtype(Dtype::Bfloat16)?;
            let b = get(&format!("{name}.bias"))?.as_dtype(Dtype::Bfloat16)?;
            LinearT::from_weight_nax(w, Some(b), None, nax_group, true)
        };
        let use_q8_fast = nax_group == Some(0);
        // Fused QKV [4608, 1536]
        let q_w = get("self_attn.q.weight")?.as_dtype(Dtype::Bfloat16)?;
        let k_w = get("self_attn.k.weight")?.as_dtype(Dtype::Bfloat16)?;
        let v_w = get("self_attn.v.weight")?.as_dtype(Dtype::Bfloat16)?;
        let q_b = get("self_attn.q.bias")?.as_dtype(Dtype::Bfloat16)?;
        let k_b = get("self_attn.k.bias")?.as_dtype(Dtype::Bfloat16)?;
        let v_b = get("self_attn.v.bias")?.as_dtype(Dtype::Bfloat16)?;
        let qkv_w = concatenate_axis(&[&q_w, &k_w, &v_w], 0)?.contiguous()?;
        let qkv_b = concatenate_axis(&[&q_b, &k_b, &v_b], 0)?.contiguous()?;
        let sa_qkv = LinearT::from_weight_nax(qkv_w, Some(qkv_b), None, nax_group, true)?;

        let ffn0_w = get("ffn.0.weight")?.as_dtype(Dtype::Bfloat16)?;
        let ffn0_b = get("ffn.0.bias")?.as_dtype(Dtype::Bfloat16)?;
        // In Q8 fast path, omit bias on ffn0 LinearT because wan_bias_gelu_q8 fuses bias+GELU+Q8 in 1 pass!
        let ffn0 = LinearT::from_weight_nax(
            ffn0_w,
            if use_q8_fast { None } else { Some(ffn0_b.clone()) },
            None,
            nax_group,
            true,
        )?;

        Ok(Self {
            sa_qkv,
            sa_o: lin("self_attn.o")?,
            sa_norm_q_w: get("self_attn.norm_q.weight")?.as_dtype(Dtype::Bfloat16)?,
            sa_norm_k_w: get("self_attn.norm_k.weight")?.as_dtype(Dtype::Bfloat16)?,
            norm3_w: get("norm3.weight")?.as_dtype(Dtype::Float32)?,
            norm3_b: get("norm3.bias")?.as_dtype(Dtype::Float32)?,
            ca_q: lin("cross_attn.q")?,
            ca_k: lin("cross_attn.k")?,
            ca_v: lin("cross_attn.v")?,
            ca_o: lin("cross_attn.o")?,
            ca_norm_q_w: get("cross_attn.norm_q.weight")?.as_dtype(Dtype::Bfloat16)?,
            ca_norm_k_w: get("cross_attn.norm_k.weight")?.as_dtype(Dtype::Bfloat16)?,
            ffn0,
            ffn0_bias: ffn0_b,
            ffn2: lin("ffn.2")?,
            modulation: get("modulation")?.as_dtype(Dtype::Float32)?.reshape(&[6, WAN_DIM])?,
            use_q8_fast,
        })
    }

    /// Ultra-fast PP=4 block pass with:
    /// - Precomputed `e0..e5` BF16 modulations (zero per-tick modulation launches!)
    /// - Zero-requantize pre-quantized rolling INT8 `SageKvPast` (zero `concatenate_axis` on p=0..3!)
    /// - Optional Sol-Sage2 sparse history (`past_keep_frac`) with 100% dense sink + current chunk!
    /// - Fused inter-block `ffn_gate_res + next_ln_adaln_q8` (eliminates 5 launches between blocks!)
    fn forward_pp_fast(
        &self,
        x_local: &Array,
        pre_q8: Option<(&Array, &Array)>,
        e_vec: &[Array; 6],
        next_e01: Option<(&Array, &Array)>,
        context: &Array,
        cos_local: &Array,
        sin_local: &Array,
        s_full: i32,
        kv: &mut BlockKvCache,
        commit_kv: bool,
        commit_kv_only: bool,
        sink_tokens: i32,
        max_kv_tokens: i32,
        frame_seqlen: i32,
        past_keep_frac: Option<f32>,
    ) -> Result<(Array, Option<(Array, Array)>), Exception> {
        let s_local = x_local.shape()[0];
        let dtype = Dtype::Bfloat16;
        let (e0, e1, e2, e3, e4, e5) = (&e_vec[0], &e_vec[1], &e_vec[2], &e_vec[3], &e_vec[4], &e_vec[5]);

        // 1. Fused QKV (reuses pre-quantized `(q1, s1)` fused from previous block's FFN epilogue!)
        let qkv_raw = if self.use_q8_fast {
            if let Some((q1, s1)) = pre_q8 {
                self.sa_qkv.forward_prescaled_i8(q1, s1)?
            } else {
                let (q1, s1) = fused_wan_ln_adaln_q8(x_local, e0, e1)?;
                self.sa_qkv.forward_prescaled_i8(&q1, &s1)?
            }
        } else {
            let h1 = layer_norm(&x_local.as_dtype(Dtype::Float32)?, None, None, WAN_EPS)?
                .as_dtype(dtype)?
                .multiply(e1)?
                .add(e0)?;
            self.sa_qkv.forward(&h1)?
        };
        let attn_scale = (WAN_HEAD_DIM as f32).powf(-0.5);
        let use_preq = crate::nax_sage::sage_attn_enabled() && s_local >= 128 && !(commit_kv && commit_kv_only);

        // 2. Fused QKV RMSNorm + RoPE + Direct Q INT8 Quantize -> Zero-requantize Split-KV Self-Attention!
        let (k_r, v_h, sa_sdpa_opt) = if use_preq {
            let (q_i8, q_scale, k_r, v_h) = fused_wan_qkv_rmsnorm_rope_q8(
                &qkv_raw,
                &self.sa_norm_q_w,
                &self.sa_norm_k_w,
                cos_local,
                sin_local,
                s_local,
                attn_scale,
            )?;
            let sa = crate::nax_sage::sage2_attention_split_kv_preq(
                &q_i8,
                &q_scale,
                s_local,
                kv.past_sage.as_ref(),
                &k_r,
                &v_h,
                sink_tokens,
                frame_seqlen,
                past_keep_frac,
            )?;
            (k_r, v_h, Some(sa))
        } else {
            let (q_r, k_r, v_h) = fused_wan_qkv_rmsnorm_rope_transpose(
                &qkv_raw,
                &self.sa_norm_q_w,
                &self.sa_norm_k_w,
                cos_local,
                sin_local,
                s_local,
            )?;
            let sa_opt = if commit_kv && commit_kv_only {
                None
            } else {
                Some(crate::nax_sage::sage2_attention_split_kv(
                    &q_r,
                    kv.past_sage.as_ref(),
                    &k_r,
                    &v_h,
                    attn_scale,
                    sink_tokens,
                    frame_seqlen,
                    past_keep_frac,
                )?)
            };
            (k_r, v_h, sa_opt)
        };

        // 3. On `commit_kv` (p == 4 ONLY!), advance rolling BF16 window trimmed to `max_past = max_kv_tokens - s_full`
        //    and quantize `SageKvPast` ONCE for all 5 passes of the next chunk (skipping centroids in Dense mode)!
        if commit_kv {
            let max_past = (max_kv_tokens - s_full).max(sink_tokens);
            let (k_next, v_next) = if let (Some(ck), Some(cv)) = (&kv.k, &kv.v) {
                let cur_len = ck.shape()[2];
                if cur_len + s_full <= max_past {
                    (concatenate_axis(&[ck, &k_r], 2)?, concatenate_axis(&[cv, &v_h], 2)?)
                } else {
                    let keep_recent = (max_past - sink_tokens - s_full).max(0);
                    let rec_lo = (cur_len - keep_recent).max(sink_tokens);
                    if sink_tokens > 0 && keep_recent > 0 {
                        let ks = ck.index((.., .., ..sink_tokens, ..));
                        let kr = ck.index((.., .., rec_lo..cur_len, ..));
                        let vs = cv.index((.., .., ..sink_tokens, ..));
                        let vr = cv.index((.., .., rec_lo..cur_len, ..));
                        (concatenate_axis(&[&ks, &kr, &k_r], 2)?, concatenate_axis(&[&vs, &vr, &v_h], 2)?)
                    } else if sink_tokens > 0 {
                        let ks = ck.index((.., .., ..sink_tokens, ..));
                        let vs = cv.index((.., .., ..sink_tokens, ..));
                        (concatenate_axis(&[&ks, &k_r], 2)?, concatenate_axis(&[&vs, &v_h], 2)?)
                    } else {
                        let kr = ck.index((.., .., rec_lo..cur_len, ..));
                        let vr = cv.index((.., .., rec_lo..cur_len, ..));
                        (concatenate_axis(&[&kr, &k_r], 2)?, concatenate_axis(&[&vr, &v_h], 2)?)
                    }
                }
            } else {
                (k_r.clone(), v_h.clone())
            };
            let k_c = k_next.contiguous()?;
            let v_c = v_next.contiguous()?;
            let need_centroids = past_keep_frac.map_or(false, |kf| kf < 0.99);
            let sage_past = crate::nax_sage::SageKvPast::from_bf16_opt(&k_c, &v_c, need_centroids)?;
            kv.k = Some(k_c);
            kv.v = Some(v_c);
            kv.past_sage = Some(sage_past);
            if commit_kv_only {
                return Ok((x_local.clone(), None));
            }
        }
        let sa_sdpa = sa_sdpa_opt.unwrap();

        // 4. Local Cross-Attention (cached prompt K, V!)
        if kv.cross_k.is_none() {
            let ctx_l = context.shape()[0];
            let ck = rms_norm(&self.ca_k.forward(context)?, &self.ca_norm_k_w, WAN_EPS)?
                .reshape(&[1, ctx_l, WAN_HEADS, WAN_HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?
                .contiguous()?;
            let cv = self
                .ca_v
                .forward(context)?
                .reshape(&[1, ctx_l, WAN_HEADS, WAN_HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?
                .contiguous()?;
            mlx_rs::transforms::eval([&ck, &cv])?;
            kv.cross_k = Some(ck);
            kv.cross_v = Some(cv);
        }

        if self.use_q8_fast {
            let (sao_q, sao_s) = fused_wan_attn_out_q8_pad(&sa_sdpa, s_local)?;
            let sa_o_pad = self.sa_o.forward_prescaled_i8(&sao_q, &sao_s)?;
            let (x_mid, caq_q, caq_s) = fused_wan_gate_res_ln_affine_q8(
                x_local,
                &sa_o_pad,
                e2,
                &self.norm3_w,
                &self.norm3_b,
            )?;
            let ca_q_pad = self.ca_q.forward_prescaled_i8(&caq_q, &caq_s)?;
            let cq = fused_wan_rmsnorm_transpose(&ca_q_pad, &self.ca_norm_q_w, s_local)?;
            let ca_sdpa = scaled_dot_product_attention(
                &cq,
                kv.cross_k.as_ref().unwrap(),
                kv.cross_v.as_ref().unwrap(),
                attn_scale,
                None,
            )?;
            let (cao_q, cao_s) = fused_wan_attn_out_q8_pad(&ca_sdpa, s_local)?;
            let ca_o_pad = self.ca_o.forward_prescaled_i8(&cao_q, &cao_s)?;
            let (x2, f0_q, f0_s) = fused_wan_res_ln_adaln_q8(&x_mid, &ca_o_pad, e3, e4)?;
            let f0_pad = self.ffn0.forward_prescaled_i8(&f0_q, &f0_s)?;
            let f0 = if f0_pad.shape()[0] > s_local { f0_pad.index(..s_local) } else { f0_pad };
            let (fq, fs) = fused_wan_bias_gelu_q8(&f0, &self.ffn0_bias)?;
            let f2_pad = self.ffn2.forward_prescaled_i8(&fq, &fs)?;
            if let Some((ne0, ne1)) = next_e01 {
                let (xn, qn, sn) = fused_wan_ffn_gate_res_next_ln_q8(&x2, &f2_pad, e5, ne0, ne1)?;
                Ok((xn, Some((qn, sn))))
            } else {
                let xn = fused_wan_ffn_gate_res(&x2, &f2_pad, e5)?;
                Ok((xn, None))
            }
        } else {
            let sa_out = sa_sdpa.transpose_axes(&[0, 2, 1, 3])?.reshape(&[s_local, WAN_DIM])?;
            let x = x_local.add(&self.sa_o.forward(&sa_out)?.multiply(e2)?)?;
            let h_ca = layer_norm(&x.as_dtype(Dtype::Float32)?, Some(&self.norm3_w), Some(&self.norm3_b), WAN_EPS)?.as_dtype(dtype)?;
            let cq = fused_wan_rmsnorm_transpose(&self.ca_q.forward(&h_ca)?, &self.ca_norm_q_w, s_local)?;
            let ca_out = scaled_dot_product_attention(&cq, kv.cross_k.as_ref().unwrap(), kv.cross_v.as_ref().unwrap(), attn_scale, None)?
                .transpose_axes(&[0, 2, 1, 3])?.reshape(&[s_local, WAN_DIM])?;
            let x = x.add(&self.ca_o.forward(&ca_out)?)?;
            let h2 = layer_norm(&x.as_dtype(Dtype::Float32)?, None, None, WAN_EPS)?.as_dtype(dtype)?.multiply(e4)?.add(e3)?;
            let ff_h = gelu_approximate(&self.ffn0.forward(&h2)?)?.as_dtype(dtype)?;
            let ff_out = self.ffn2.forward(&ff_h)?;
            Ok((x.add(&ff_out.multiply(e5)?)?.as_dtype(dtype)?, None))
        }
    }

    /// Fused W8A8 NAX / BF16 forward pass on `x_local: [S_local, 1536]`!
    /// Uses 1-comm INT8 KV `all_gather` in SP=4 and ZERO comms in PP=4 (`dist.world() == 1`).
    fn forward_sp(
        &self,
        x_local: &Array,   // [S_local, 1536] bf16
        e_chunk: &Array,   // [6, 1536] f32
        context: &Array,   // [512, 1536] bf16
        cos_local: &Array, // [S_local, 64] f32
        sin_local: &Array, // [S_local, 64] f32
        s_full: i32,
        kv: &mut BlockKvCache,
        commit_kv: bool,
        sink_tokens: i32,
        max_kv_tokens: i32,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        self.forward_sp_opt(x_local, e_chunk, context, cos_local, sin_local, s_full, kv, commit_kv, false, sink_tokens, max_kv_tokens, dist)
    }

    fn forward_sp_opt(
        &self,
        x_local: &Array,   // [S_local, 1536] bf16
        e_chunk: &Array,   // [6, 1536] f32
        context: &Array,   // [512, 1536] bf16
        cos_local: &Array, // [S_local, 64] f32
        sin_local: &Array, // [S_local, 64] f32
        s_full: i32,
        kv: &mut BlockKvCache,
        commit_kv: bool,
        commit_kv_only: bool,
        sink_tokens: i32,
        max_kv_tokens: i32,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let s_local = x_local.shape()[0];
        let dtype = Dtype::Bfloat16;
        let e = self.modulation.add(e_chunk)?;
        let e0 = e.index(0).as_dtype(dtype)?;
        let e1 = e.index(1).add(Array::from_f32(1.0))?.as_dtype(dtype)?;
        let e2 = e.index(2).as_dtype(dtype)?;
        let e3 = e.index(3).as_dtype(dtype)?;
        let e4 = e.index(4).add(Array::from_f32(1.0))?.as_dtype(dtype)?;
        let e5 = e.index(5).as_dtype(dtype)?;

        // 1. Fused LN+AdaLN+Q8 -> SINGLE fused QKV 194 TOP/s NAX -> SINGLE fused QKV RMSNorm+RoPE+Transpose!
        let qkv_raw = if self.use_q8_fast {
            let (q1, s1) = fused_wan_ln_adaln_q8(x_local, &e0, &e1)?;
            self.sa_qkv.forward_prescaled_i8(&q1, &s1)?
        } else {
            let h1 = layer_norm(&x_local.as_dtype(Dtype::Float32)?, None, None, WAN_EPS)?
                .as_dtype(dtype)?
                .multiply(&e1)?
                .add(&e0)?;
            self.sa_qkv.forward(&h1)?
        };
        let (q_r, k_r_local, v_local) = fused_wan_qkv_rmsnorm_rope_transpose(
            &qkv_raw,
            &self.sa_norm_q_w,
            &self.sa_norm_k_w,
            cos_local,
            sin_local,
            s_local,
        )?;

        // 2. HALF-BANDWIDTH INT8 RDMA AllGather in SP=4 (14.3 MB instead of 28.7 MB, ZERO transposes!)
        let (k_r, v_h) = if dist.world() > 1 {
            let (kv_q_loc, kv_s_loc) = fused_wan_kv_pack_q8(&k_r_local, &v_local)?;
            let kv_q_all = dist.all_gather(&kv_q_loc)?;
            let kv_s_all = dist.all_gather(&kv_s_loc)?;
            fused_wan_kv_unpack_q8(&kv_q_all, &kv_s_all, s_full)?
        } else {
            (k_r_local, v_local)
        };

        // 3. Rolling KV Cache + Global Attention Sink (100% local SDPA on S_local queries!)
        let (k_eff, v_eff) = if let (Some(ck), Some(cv)) = (&kv.k, &kv.v) {
            let cur_len = ck.shape()[2];
            if cur_len + s_full <= max_kv_tokens {
                (concatenate_axis(&[ck, &k_r], 2)?, concatenate_axis(&[cv, &v_h], 2)?)
            } else {
                let keep_recent = (max_kv_tokens - sink_tokens - s_full).max(0);
                let rec_lo = (cur_len - keep_recent).max(sink_tokens);
                if sink_tokens > 0 && keep_recent > 0 {
                    let ks = ck.index((.., .., ..sink_tokens, ..));
                    let kr = ck.index((.., .., rec_lo..cur_len, ..));
                    let vs = cv.index((.., .., ..sink_tokens, ..));
                    let vr = cv.index((.., .., rec_lo..cur_len, ..));
                    (
                        concatenate_axis(&[&ks, &kr, &k_r], 2)?,
                        concatenate_axis(&[&vs, &vr, &v_h], 2)?,
                    )
                } else if sink_tokens > 0 {
                    let ks = ck.index((.., .., ..sink_tokens, ..));
                    let vs = cv.index((.., .., ..sink_tokens, ..));
                    (concatenate_axis(&[&ks, &k_r], 2)?, concatenate_axis(&[&vs, &v_h], 2)?)
                } else {
                    let kr = ck.index((.., .., rec_lo..cur_len, ..));
                    let vr = cv.index((.., .., rec_lo..cur_len, ..));
                    (concatenate_axis(&[&kr, &k_r], 2)?, concatenate_axis(&[&vr, &v_h], 2)?)
                }
            }
        } else {
            (k_r, v_h)
        };

        if commit_kv {
            kv.k = Some(k_eff.contiguous()?);
            kv.v = Some(v_eff.contiguous()?);
            if commit_kv_only {
                // Final block 29 on commit pass (p == 4): nobody reads x_out after KV is stored!
                return Ok(x_local.clone());
            }
        }

        let attn_scale = (WAN_HEAD_DIM as f32).powf(-0.5);
        let sa_sdpa = crate::nax_sage::sage2_attention(&q_r, &k_eff, &v_eff, attn_scale, None)?;

        // 4. Local Cross-Attention (ZERO comm! Cached prompt K, V! Fully fused Q8 fast path!)
        if kv.cross_k.is_none() {
            let ctx_l = context.shape()[0];
            let ck = rms_norm(&self.ca_k.forward(context)?, &self.ca_norm_k_w, WAN_EPS)?
                .reshape(&[1, ctx_l, WAN_HEADS, WAN_HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?
                .contiguous()?;
            let cv = self
                .ca_v
                .forward(context)?
                .reshape(&[1, ctx_l, WAN_HEADS, WAN_HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?
                .contiguous()?;
            mlx_rs::transforms::eval([&ck, &cv])?;
            kv.cross_k = Some(ck);
            kv.cross_v = Some(cv);
        }

        if self.use_q8_fast {
            let (sao_q, sao_s) = fused_wan_attn_out_q8_pad(&sa_sdpa, s_local)?;
            let sa_o_pad = self.sa_o.forward_prescaled_i8(&sao_q, &sao_s)?;
            let (x_mid, caq_q, caq_s) = fused_wan_gate_res_ln_affine_q8(
                x_local,
                &sa_o_pad,
                &e2,
                &self.norm3_w,
                &self.norm3_b,
            )?;
            let ca_q_pad = self.ca_q.forward_prescaled_i8(&caq_q, &caq_s)?;
            let cq = fused_wan_rmsnorm_transpose(&ca_q_pad, &self.ca_norm_q_w, s_local)?;
            let ca_sdpa = scaled_dot_product_attention(
                &cq,
                kv.cross_k.as_ref().unwrap(),
                kv.cross_v.as_ref().unwrap(),
                attn_scale,
                None,
            )?;
            let (cao_q, cao_s) = fused_wan_attn_out_q8_pad(&ca_sdpa, s_local)?;
            let ca_o_pad = self.ca_o.forward_prescaled_i8(&cao_q, &cao_s)?;
            let (x2, f0_q, f0_s) = fused_wan_res_ln_adaln_q8(&x_mid, &ca_o_pad, &e3, &e4)?;
            let f0_pad = self.ffn0.forward_prescaled_i8(&f0_q, &f0_s)?;
            let f0 = if f0_pad.shape()[0] > s_local { f0_pad.index(..s_local) } else { f0_pad };
            let (fq, fs) = fused_wan_bias_gelu_q8(&f0, &self.ffn0_bias)?;
            let f2_pad = self.ffn2.forward_prescaled_i8(&fq, &fs)?;
            let ff_out = if f2_pad.shape()[0] > s_local { f2_pad.index(..s_local) } else { f2_pad };
            x2.add(&ff_out.multiply(&e5)?)?.as_dtype(dtype)
        } else {
            let sa_out = sa_sdpa.transpose_axes(&[0, 2, 1, 3])?.reshape(&[s_local, WAN_DIM])?;
            let x = x_local.add(&self.sa_o.forward(&sa_out)?.multiply(&e2)?)?;
            let h_ca = layer_norm(
                &x.as_dtype(Dtype::Float32)?,
                Some(&self.norm3_w),
                Some(&self.norm3_b),
                WAN_EPS,
            )?
            .as_dtype(dtype)?;
            let cq = fused_wan_rmsnorm_transpose(&self.ca_q.forward(&h_ca)?, &self.ca_norm_q_w, s_local)?;
            let ca_out = scaled_dot_product_attention(
                &cq,
                kv.cross_k.as_ref().unwrap(),
                kv.cross_v.as_ref().unwrap(),
                attn_scale,
                None,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[s_local, WAN_DIM])?;
            let x = x.add(&self.ca_o.forward(&ca_out)?)?;
            let h2 = layer_norm(&x.as_dtype(Dtype::Float32)?, None, None, WAN_EPS)?
                .as_dtype(dtype)?
                .multiply(&e4)?
                .add(&e3)?;
            let ff_h = gelu_approximate(&self.ffn0.forward(&h2)?)?.as_dtype(dtype)?;
            let ff_out = self.ffn2.forward(&ff_h)?;
            x.add(&ff_out.multiply(&e5)?)?.as_dtype(dtype)
        }
    }
}

/// LongLive-1.3B 4-step warped FlowMatch scheduler (`shift = 5.0`, `[1000, 750, 500, 250]`).
pub struct LongLiveScheduler {
    pub timesteps: Vec<f32>,
    pub sigmas: Vec<f32>,
}

impl LongLiveScheduler {
    pub fn new_default(shift: f64, steps: &[usize]) -> Self {
        let mut all_sigmas = Vec::with_capacity(1001);
        for k in 0..1000 {
            let raw = (1000 - k) as f64 / 1000.0;
            let s = shift * raw / (1.0 + (shift - 1.0) * raw);
            all_sigmas.push(s as f32);
        }
        all_sigmas.push(0.0f32);

        let mut timesteps = Vec::with_capacity(steps.len());
        let mut sigmas = Vec::with_capacity(steps.len());
        for &raw_step in steps {
            let idx = (1000usize).saturating_sub(raw_step).min(1000);
            let s = all_sigmas[idx];
            sigmas.push(s);
            timesteps.push(s * 1000.0);
        }
        Self { timesteps, sigmas }
    }
}

pub struct CausalWan13B {
    patch_w_t: Array,
    patch_b: Array,
    text_fc0: LinearT,
    text_fc2: LinearT,
    time_fc0: LinearT,
    time_fc2: LinearT,
    time_proj: LinearT,
    blocks: Vec<CausalWanBlock>,
    head_mod: Array,
    head_out: LinearT,
    rope: WanRopeTable,
}

impl CausalWan13B {
    pub fn load(
        safetensors_path: impl AsRef<Path>,
        _dist: &Dist,
        nax_group: Option<i32>,
    ) -> Result<Self, Exception> {
        let raw = Array::load_safetensors(safetensors_path.as_ref())
            .map_err(|e| Exception::custom(format!("load longlive safetensors: {e:?}")))?;
        let get = |k: &str| -> Result<Array, Exception> {
            raw.get(k)
                .cloned()
                .ok_or_else(|| Exception::custom(format!("longlive missing {k}")))
        };
        let patch_w_t = get("patch_embedding.weight")?
            .as_dtype(Dtype::Float32)?
            .reshape(&[WAN_DIM, 64])?
            .t()
            .contiguous()?;
        let patch_b = get("patch_embedding.bias")?.as_dtype(Dtype::Float32)?;

        let text_fc0 = LinearT::from_weight_bias(
            get("text_embedding.0.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("text_embedding.0.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let text_fc2 = LinearT::from_weight_bias(
            get("text_embedding.2.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("text_embedding.2.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let time_fc0 = LinearT::from_weight_bias(
            get("time_embedding.0.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("time_embedding.0.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let time_fc2 = LinearT::from_weight_bias(
            get("time_embedding.2.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("time_embedding.2.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let time_proj = LinearT::from_weight_bias(
            get("time_projection.1.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("time_projection.1.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let head_mod = get("head.modulation")?.as_dtype(Dtype::Float32)?.reshape(&[2, WAN_DIM])?;
        let head_out = LinearT::from_weight_bias(
            get("head.head.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("head.head.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;

        let mut blocks = Vec::with_capacity(WAN_LAYERS);
        for i in 0..WAN_LAYERS {
            blocks.push(CausalWanBlock::load(&raw, i, nax_group)?);
        }
        Ok(Self {
            patch_w_t,
            patch_b,
            text_fc0,
            text_fc2,
            time_fc0,
            time_fc2,
            time_proj,
            blocks,
            head_mod,
            head_out,
            rope: WanRopeTable::new(1024, 128),
        })
    }

    pub fn new_caches(&self) -> Vec<BlockKvCache> {
        (0..self.blocks.len()).map(|_| BlockKvCache::new()).collect()
    }

    pub fn project_context(&self, umt5_embeds: &Array) -> Result<Array, Exception> {
        let h = gelu_approximate(&self.text_fc0.forward(&umt5_embeds.as_dtype(Dtype::Float32)?)?)?;
        let ctx = self.text_fc2.forward(&h)?.as_dtype(Dtype::Bfloat16)?;
        ctx.eval()?;
        Ok(ctx)
    }

    /// One 30-block 4-Mac Sequence-Parallel forward pass on `[F_c, 16, H_lat, W_lat]`.
    pub fn forward_chunk(
        &self,
        latents_fchw: &Array,
        timestep: f32,
        context: &Array,
        start_frame: usize,
        caches: &mut [BlockKvCache],
        commit_kv: bool,
        sink_frames: usize,
        local_window_frames: usize,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let sh = latents_fchw.shape();
        let f = sh[0] as usize;
        let hl = sh[2] as usize;
        let wl = sh[3] as usize;
        let ph = hl / 2;
        let pw = wl / 2;
        let frame_seqlen = (ph * pw) as i32;
        let s_full = (f as i32) * frame_seqlen;
        let world = dist.world() as i32;
        let rank = dist.rank() as i32;

        // Align S_local to multiple of 64 when world > 1 so Metal 4 NAX W8A8/BF16 hits peak 194 TOP/s!
        let s_local = if world > 1 {
            (((s_full + world - 1) / world + 63) / 64) * 64
        } else {
            s_full
        };
        let s_pad = s_local * world;
        let pad = s_pad - s_full;

        let patches = latents_fchw
            .as_dtype(Dtype::Float32)?
            .reshape(&[f as i32, 16, ph as i32, 2, pw as i32, 2])?
            .transpose_axes(&[0, 2, 4, 1, 3, 5])?
            .reshape(&[s_full, 64])?;
        let x_full = patches
            .matmul(&self.patch_w_t)?
            .add(&self.patch_b)?
            .as_dtype(Dtype::Bfloat16)?;

        let (cos_full, sin_full) = self.rope.slice_chunk(start_frame, f, ph, pw);

        let (mut x_local, cos_local, sin_local) = if world > 1 {
            let x_p = if pad > 0 {
                let z = mlx_rs::ops::zeros::<f32>(&[pad, WAN_DIM])?.as_dtype(Dtype::Bfloat16)?;
                concatenate_axis(&[&x_full, &z], 0)?
            } else {
                x_full
            };
            let c_p = if pad > 0 {
                let z = mlx_rs::ops::zeros::<f32>(&[pad, 64])?;
                concatenate_axis(&[&cos_full, &z], 0)?
            } else {
                cos_full
            };
            let s_p = if pad > 0 {
                let z = mlx_rs::ops::zeros::<f32>(&[pad, 64])?;
                concatenate_axis(&[&sin_full, &z], 0)?
            } else {
                sin_full
            };
            let lo = rank * s_local;
            let hi = lo + s_local;
            (
                x_p.index(lo..hi).contiguous()?,
                c_p.index(lo..hi).contiguous()?,
                s_p.index(lo..hi).contiguous()?,
            )
        } else {
            (x_full, cos_full, sin_full)
        };

        let sin_t = sinusoidal_1d(&[timestep], WAN_FREQ_DIM);
        let e = self.time_fc2.forward(&silu(&self.time_fc0.forward(&sin_t)?)?)?;
        let e_proj = self.time_proj.forward(&silu(&e)?)?.reshape(&[6, WAN_DIM])?;

        let sink_tokens = (sink_frames as i32) * frame_seqlen;
        let max_kv_tokens = (local_window_frames as i32) * frame_seqlen;

        for (i, blk) in self.blocks.iter().enumerate() {
            x_local = blk.forward_sp(
                &x_local,
                &e_proj,
                context,
                &cos_local,
                &sin_local,
                s_full,
                &mut caches[i],
                commit_kv,
                sink_tokens,
                max_kv_tokens,
                dist,
            )?;
            if (i + 1) % 6 == 0 {
                mlx_rs::transforms::async_eval([&x_local])?;
            }
        }
        if commit_kv {
            for kv in caches.iter_mut() {
                if let (Some(ref k), Some(ref v)) = (&kv.k, &kv.v) {
                    mlx_rs::transforms::async_eval([k, v])?;
                }
                kv.global_end_frame = start_frame + f;
            }
        }

        // Local head projection -> ONE tiny 300 KB all_gather!
        let hm = self.head_mod.add(&e)?;
        let hm0 = hm.index(0);
        let hm1 = hm.index(1).add(Array::from_f32(1.0))?;
        let x_head = layer_norm(&x_local.as_dtype(Dtype::Float32)?, None, None, WAN_EPS)?
            .multiply(&hm1)?
            .add(&hm0)?;
        let out_local = self.head_out.forward(&x_head)?; // [S_local, 64] f32

        let out_p = if world > 1 {
            let gathered = dist.all_gather(&out_local)?;
            if pad > 0 { gathered.index(..s_full) } else { gathered }
        } else {
            out_local
        };

        let flow = out_p
            .reshape(&[f as i32, ph as i32, pw as i32, 2, 2, 16])?
            .transpose_axes(&[0, 5, 1, 3, 2, 4])?
            .reshape(&[f as i32, 16, hl as i32, wl as i32])?;
        flow.eval()?;
        Ok(flow)
    }

    pub fn generate_chunk(
        &self,
        init_noise: &Array,
        context: &Array,
        start_frame: usize,
        sched: &LongLiveScheduler,
        caches: &mut [BlockKvCache],
        sink_frames: usize,
        local_window_frames: usize,
        dist: &Dist,
    ) -> Result<Array, Exception> {
        let mut xt = init_noise.as_dtype(Dtype::Float32)?;
        let mut x0_pred = xt.clone();
        let n_steps = sched.timesteps.len();

        for s in 0..n_steps {
            let t = sched.timesteps[s];
            let sigma = sched.sigmas[s];
            let flow = self.forward_chunk(
                &xt,
                t,
                context,
                start_frame,
                caches,
                false,
                sink_frames,
                local_window_frames,
                dist,
            )?;
            x0_pred = xt.subtract(&flow.multiply(Array::from_f32(sigma))?)?;
            if s + 1 < n_steps {
                let sigma_next = sched.sigmas[s + 1];
                let eps = mlx_rs::random::normal::<f32>(xt.shape(), None, None, None)?;
                xt = x0_pred
                    .multiply(Array::from_f32(1.0 - sigma_next))?
                    .add(&eps.multiply(Array::from_f32(sigma_next))?)?;
            }
        }
        x0_pred.eval()?;

        // Commit clean denoised chunk into rolling KV cache (`t = 0.0`)
        let _ = self.forward_chunk(
            &x0_pred,
            0.0,
            context,
            start_frame,
            caches,
            true,
            sink_frames,
            local_window_frames,
            dist,
        )?;
        Ok(x0_pred)
    }

    pub fn recache_prompt_switch(
        &self,
        recent_clean_latents: &Array,
        recache_start_frame: usize,
        new_context: &Array,
        caches: &mut [BlockKvCache],
        sink_frames: usize,
        local_window_frames: usize,
        dist: &Dist,
    ) -> Result<(), Exception> {
        let sh = recent_clean_latents.shape();
        let f_rec = sh[0] as usize;
        let hl = sh[2] as usize;
        let wl = sh[3] as usize;
        let frame_seqlen = ((hl / 2) * (wl / 2)) as i32;
        let sink_tokens = (sink_frames as i32) * frame_seqlen;

        for kv in caches.iter_mut() {
            kv.clear_cross();
            if let (Some(k), Some(v)) = (&kv.k, &kv.v) {
                let keep = sink_tokens.min(k.shape()[2]);
                kv.k = Some(k.index((.., .., ..keep, ..)).contiguous()?);
                kv.v = Some(v.index((.., .., ..keep, ..)).contiguous()?);
            }
        }

        let mut off = 0usize;
        while off < f_rec {
            let step = 3.min(f_rec - off);
            let sub = recent_clean_latents.index(off as i32..(off + step) as i32);
            let _ = self.forward_chunk(
                &sub,
                0.0,
                new_context,
                recache_start_frame + off,
                caches,
                true,
                sink_frames,
                local_window_frames,
                dist,
            )?;
            off += step;
        }
        Ok(())
    }
}

/// Deterministic Sink-Primed 4-stage zero-bubble ring pipeline schedule:
/// - Chunk 0 runs first (`L(0, p) = 4*p`, committing the 3-frame Global Attention Sink at `L(0, 4) = 16`).
/// - Chunks `c >= 1` launch at `L(c, p) = 17 + 5*(c - 1) + 4*p` so EVERY chunk `c >= 1` attends to
///   Chunk 0's pinned Global Attention Sink from Step 0 (eliminating fill-phase double exposure!)
///   AND Commit `(c-1, 4)` completes 1 tick before Step 3 `(c, 3)` on all 4 ranks!
#[inline]
pub fn pp4_slot(rank: usize, tick: usize, num_chunks: usize) -> Option<(usize, usize)> {
    if num_chunks == 0 || tick < rank {
        return None;
    }
    let launch = tick - rank;
    if launch <= 16 {
        if launch % 4 == 0 {
            Some((0, launch / 4))
        } else {
            None
        }
    } else {
        let l2 = launch - 17;
        let p = (5 - (l2 % 5)) % 5; // 0, 4, 3, 2, 1
        if l2 < 4 * p {
            return None;
        }
        let c = 1 + (l2 - 4 * p) / 5;
        if c < num_chunks {
            Some((c, p))
        } else {
            None
        }
    }
}

/// 4-Stage Layer-Split Micro-Chunk Ring Pipeline (`PP=4`) for `LongLive-1.3B`.
///
/// Splits the 30 Wan2.1 causal blocks across 4 Macs (`7, 8, 8, 7` blocks/Mac = ~350 MB/Mac W8A8 NAX!)
/// with **ZERO per-block RDMA collectives** — only 1 point-to-point TB5 transfer per tick (`~0.35 ms`)!
pub struct CausalWan13BPP {
    rank: usize,
    world: usize,
    layer_lo: usize,
    patch_w_t: Option<Array>,
    patch_b: Option<Array>,
    text_fc0: Option<LinearT>,
    text_fc2: Option<LinearT>,
    time_fc0: LinearT,
    time_fc2: LinearT,
    time_proj: LinearT,
    blocks: Vec<CausalWanBlock>,
    head_mod: Option<Array>,
    head_out: Option<LinearT>,
    rope: WanRopeTable,
}

impl CausalWan13BPP {
    pub fn load(
        safetensors_path: impl AsRef<Path>,
        dist: &Dist,
        nax_group: Option<i32>,
    ) -> Result<Self, Exception> {
        let rank = dist.rank();
        let world = dist.world();
        assert_eq!(world, 4, "CausalWan13BPP requires world == 4, got {world}");
        // Balanced 7 / 8 / 8 / 7 split so Rank 0 absorbs StreamingTAEW21+2xSR and Rank 3 absorbs head_out!
        let (layer_lo, layer_hi) = match rank {
            0 => (0usize, 7usize),
            1 => (7usize, 15usize),
            2 => (15usize, 23usize),
            3 => (23usize, 30usize),
            _ => unreachable!(),
        };

        let raw = Array::load_safetensors(safetensors_path.as_ref())
            .map_err(|e| Exception::custom(format!("load longlive pp safetensors: {e:?}")))?;
        let get = |k: &str| -> Result<Array, Exception> {
            raw.get(k)
                .cloned()
                .ok_or_else(|| Exception::custom(format!("longlive pp missing {k}")))
        };

        let (patch_w_t, patch_b, text_fc0, text_fc2) = if rank == 0 {
            let pw = get("patch_embedding.weight")?
                .as_dtype(Dtype::Float32)?
                .reshape(&[WAN_DIM, 64])?
                .t()
                .contiguous()?;
            let pb = get("patch_embedding.bias")?.as_dtype(Dtype::Float32)?;
            let tf0 = LinearT::from_weight_bias(
                get("text_embedding.0.weight")?.as_dtype(Dtype::Float32)?,
                Some(get("text_embedding.0.bias")?.as_dtype(Dtype::Float32)?),
                None,
            )?;
            let tf2 = LinearT::from_weight_bias(
                get("text_embedding.2.weight")?.as_dtype(Dtype::Float32)?,
                Some(get("text_embedding.2.bias")?.as_dtype(Dtype::Float32)?),
                None,
            )?;
            (Some(pw), Some(pb), Some(tf0), Some(tf2))
        } else {
            (None, None, None, None)
        };

        let time_fc0 = LinearT::from_weight_bias(
            get("time_embedding.0.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("time_embedding.0.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let time_fc2 = LinearT::from_weight_bias(
            get("time_embedding.2.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("time_embedding.2.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;
        let time_proj = LinearT::from_weight_bias(
            get("time_projection.1.weight")?.as_dtype(Dtype::Float32)?,
            Some(get("time_projection.1.bias")?.as_dtype(Dtype::Float32)?),
            None,
        )?;

        let (head_mod, head_out) = if rank == 3 {
            let hm = get("head.modulation")?.as_dtype(Dtype::Float32)?.reshape(&[2, WAN_DIM])?;
            let ho = LinearT::from_weight_bias(
                get("head.head.weight")?.as_dtype(Dtype::Float32)?,
                Some(get("head.head.bias")?.as_dtype(Dtype::Float32)?),
                None,
            )?;
            (Some(hm), Some(ho))
        } else {
            (None, None)
        };

        let mut blocks = Vec::with_capacity(layer_hi - layer_lo);
        for i in layer_lo..layer_hi {
            blocks.push(CausalWanBlock::load(&raw, i, nax_group)?);
        }

        Ok(Self {
            rank,
            world,
            layer_lo,
            patch_w_t,
            patch_b,
            text_fc0,
            text_fc2,
            time_fc0,
            time_fc2,
            time_proj,
            blocks,
            head_mod,
            head_out,
            rope: WanRopeTable::new(1024, 128),
        })
    }

    pub fn layer_range(&self) -> (usize, usize) {
        (self.layer_lo, self.layer_lo + self.blocks.len())
    }

    pub fn project_context(&self, umt5_embeds: &Array) -> Result<Array, Exception> {
        let h = gelu_approximate(
            &self.text_fc0.as_ref().unwrap().forward(&umt5_embeds.as_dtype(Dtype::Float32)?)?,
        )?;
        let ctx = self.text_fc2.as_ref().unwrap().forward(&h)?.as_dtype(Dtype::Bfloat16)?;
        ctx.eval()?;
        Ok(ctx)
    }

    /// Stream `num_chunks` causal 3-latent-frame chunks through the 4-stage zero-bubble ring pipeline!
    /// Invokes `on_clean_chunk(chunk_idx, &x0_pred)` on Rank 0 the instant each clean chunk arrives
    /// (allowing StreamingTAEW21 + 2x Metal SR to run overlapped inside Rank 0's 7-block stage!).
    pub fn stream_chunks_pp4<F>(
        &self,
        num_chunks: usize,
        hl: usize,
        wl: usize,
        contexts: &[Array],
        switch_chunks: &[usize],
        sched: &LongLiveScheduler,
        sink_frames: usize,
        local_window_frames: usize,
        seed: u64,
        past_keep_frac: Option<f32>,
        dist: &Dist,
        mut on_clean_chunk: F,
    ) -> Result<(Vec<f64>, f64), Exception>
    where
        F: FnMut(usize, &Array) -> Result<(), Exception>,
    {
        let f = 3usize;
        let ph = hl / 2;
        let pw = wl / 2;
        let frame_seqlen = (ph * pw) as i32;
        let s_full = (f as i32) * frame_seqlen;
        let sink_tokens = (sink_frames as i32) * frame_seqlen;
        let max_kv_tokens = (local_window_frames as i32) * frame_seqlen;

        // Precompute `(e, e_proj)` for all 5 timesteps (`t_0..t_3` + `t = 0.0`) AND per-block BF16 `(e0..e5)` ONCE!
        let mut e_table: Vec<Array> = Vec::with_capacity(5);
        let mut eproj_table: Vec<Array> = Vec::with_capacity(5);
        for p in 0..5 {
            let t_val = if p < 4 { sched.timesteps[p] } else { 0.0 };
            let sin_t = sinusoidal_1d(&[t_val], WAN_FREQ_DIM);
            let e = self.time_fc2.forward(&silu(&self.time_fc0.forward(&sin_t)?)?)?;
            let ep = self.time_proj.forward(&silu(&e)?)?.reshape(&[6, WAN_DIM])?;
            mlx_rs::transforms::eval([&e, &ep])?;
            e_table.push(e);
            eproj_table.push(ep);
        }
        let mut blk_e_table: Vec<Vec<[Array; 6]>> = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mut per_p: Vec<[Array; 6]> = Vec::with_capacity(5);
            for p in 0..5 {
                let e = blk.modulation.add(&eproj_table[p])?;
                let e0 = e.index(0).as_dtype(Dtype::Bfloat16)?.contiguous()?;
                let e1 = e.index(1).add(Array::from_f32(1.0))?.as_dtype(Dtype::Bfloat16)?.contiguous()?;
                let e2 = e.index(2).as_dtype(Dtype::Bfloat16)?.contiguous()?;
                let e3 = e.index(3).as_dtype(Dtype::Bfloat16)?.contiguous()?;
                let e4 = e.index(4).add(Array::from_f32(1.0))?.as_dtype(Dtype::Bfloat16)?.contiguous()?;
                let e5 = e.index(5).as_dtype(Dtype::Bfloat16)?.contiguous()?;
                mlx_rs::transforms::eval([&e0, &e1, &e2, &e3, &e4, &e5])?;
                per_p.push([e0, e1, e2, e3, e4, e5]);
            }
            blk_e_table.push(per_p);
        }
        let use_i8_rdma = pp_i8_rdma_enabled();

        // Precompute RoPE slices for each chunk `0..num_chunks`
        let mut rope_cos: Vec<Array> = Vec::with_capacity(num_chunks);
        let mut rope_sin: Vec<Array> = Vec::with_capacity(num_chunks);
        for c in 0..num_chunks {
            let (cs, sn) = self.rope.slice_chunk(c * f, f, ph, pw);
            mlx_rs::transforms::eval([&cs, &sn])?;
            rope_cos.push(cs);
            rope_sin.push(sn);
        }

        // Deterministic per-chunk prompt segment index
        let prompt_seg_for = |c: usize| -> usize {
            let mut seg = 0usize;
            for &sw in switch_chunks {
                if c >= sw {
                    seg += 1;
                }
            }
            seg.min(contexts.len().saturating_sub(1))
        };

        let mut caches: Vec<BlockKvCache> = (0..self.blocks.len()).map(|_| BlockKvCache::new()).collect();
        let mut cur_ctx_seg: Option<usize> = None;

        // Track latent states cleanly at Rank 0 (input) and Rank 3 (denoising state `xt` per active chunk)
        let mut rank3_xt: HashMap<usize, Array> = HashMap::new();
        let mut rank0_in_lat: Option<Array> = None;
        let mut stage_in_act: Option<Array> = None;

        // Deterministic RNG on Rank 0 (initial noise) and Rank 3 (intermediate re-noising)
        mlx_rs::random::seed(seed + (self.rank as u64) * 1009)?;

        // Rank 3 needs initial noise copy for `x0_pred = xt - sigma * flow` at `p == 0`!
        // Generate identical initial noise for every chunk on Rank 0 & Rank 3 via chunk-indexed seed.
        let make_init_noise = |c: usize| -> Result<Array, Exception> {
            mlx_rs::random::seed(seed.wrapping_add((c as u64).wrapping_mul(7919)))?;
            let n = mlx_rs::random::normal::<f32>(&[f as i32, 16, hl as i32, wl as i32], None, None, None)?;
            n.eval()?;
            Ok(n)
        };

        let total_ticks = if num_chunks <= 1 {
            20
        } else {
            17 + 5 * (num_chunks - 2) + 20
        };
        let mut chunk_emit_ms: Vec<f64> = Vec::with_capacity(num_chunks);
        let t_stream_start = std::time::Instant::now();
        let mut t_last_emit = t_stream_start;
        let mut ttff_chunk_ms = 0.0f64;

        for tick in 0..total_ticks {
            let my_slot = pp4_slot(self.rank, tick, num_chunks);

            // 1. Run local stage compute if this rank has an active slot on this tick
            let mut tx_act: Option<Array> = None;
            let mut tx_lat_r3: Option<Array> = None;

            if let Some((c, p)) = my_slot {
                let seg = prompt_seg_for(c);
                if cur_ctx_seg != Some(seg) {
                    for kv in caches.iter_mut() {
                        kv.clear_cross();
                    }
                    cur_ctx_seg = Some(seg);
                }
                let ctx = &contexts[seg];
                let commit_kv = p == 4;

                let mut x = if self.rank == 0 {
                    let lat = if p == 0 {
                        make_init_noise(c)?
                    } else {
                        rank0_in_lat.take().expect("rank 0 missing feedback latent from rank 3")
                    };
                    // If p == 4, `lat` is the finalized clean `x0_pred` of chunk `c`!
                    // Decode & stream on Rank 0 immediately (overlaps inside Rank 0's 7-block budget)!
                    if p == 4 {
                        on_clean_chunk(c, &lat)?;
                        let now = std::time::Instant::now();
                        let dt = now.duration_since(t_last_emit).as_secs_f64() * 1000.0;
                        if chunk_emit_ms.is_empty() {
                            ttff_chunk_ms = now.duration_since(t_stream_start).as_secs_f64() * 1000.0;
                        }
                        chunk_emit_ms.push(dt);
                        t_last_emit = now;
                    }
                    let patches = lat
                        .as_dtype(Dtype::Float32)?
                        .reshape(&[f as i32, 16, ph as i32, 2, pw as i32, 2])?
                        .transpose_axes(&[0, 2, 4, 1, 3, 5])?
                        .reshape(&[s_full, 64])?;
                    patches
                        .matmul(self.patch_w_t.as_ref().unwrap())?
                        .add(self.patch_b.as_ref().unwrap())?
                        .as_dtype(Dtype::Bfloat16)?
                } else {
                    stage_in_act.take().expect("stage missing input activation from prev rank")
                };

                let n_blk = self.blocks.len();
                let mut cur_q8: Option<(Array, Array)> = None;
                for (bi, blk) in self.blocks.iter().enumerate() {
                    let commit_only = commit_kv && self.rank == 3 && bi + 1 == n_blk;
                    let next_e01 = if bi + 1 < n_blk {
                        let ne = &blk_e_table[bi + 1][p];
                        Some((&ne[0], &ne[1]))
                    } else {
                        None
                    };
                    let (x_new, next_q8) = blk.forward_pp_fast(
                        &x,
                        cur_q8.as_ref().map(|(q, s)| (q, s)),
                        &blk_e_table[bi][p],
                        next_e01,
                        ctx,
                        &rope_cos[c],
                        &rope_sin[c],
                        s_full,
                        &mut caches[bi],
                        commit_kv,
                        commit_only,
                        sink_tokens,
                        max_kv_tokens,
                        frame_seqlen,
                        past_keep_frac,
                    )?;
                    x = x_new;
                    cur_q8 = next_q8;
                }

                if commit_kv {
                    for kv in caches.iter_mut() {
                        if let (Some(ref k), Some(ref v)) = (&kv.k, &kv.v) {
                            mlx_rs::transforms::async_eval([k, v])?;
                        }
                        if let Some(ref sp) = kv.past_sage {
                            sp.async_eval_all()?;
                        }
                        kv.global_end_frame = (c + 1) * f;
                    }
                }

                if self.rank < 3 {
                    let out_c = if use_i8_rdma {
                        fused_wan_pack_act_i8(&x)?
                    } else {
                        x.contiguous()?
                    };
                    out_c.eval()?;
                    tx_act = Some(out_c);
                } else if p < 4 {
                    // Rank 3 head_out -> flow -> x0_pred -> re-noise (or clean x0 for p==3) -> send to Rank 0!
                    let hm = self.head_mod.as_ref().unwrap().add(&e_table[p])?;
                    let hm0 = hm.index(0);
                    let hm1 = hm.index(1).add(Array::from_f32(1.0))?;
                    let x_head = layer_norm(&x.as_dtype(Dtype::Float32)?, None, None, WAN_EPS)?
                        .multiply(&hm1)?
                        .add(&hm0)?;
                    let out_p = self.head_out.as_ref().unwrap().forward(&x_head)?;
                    let flow = out_p
                        .reshape(&[f as i32, ph as i32, pw as i32, 2, 2, 16])?
                        .transpose_axes(&[0, 5, 1, 3, 2, 4])?
                        .reshape(&[f as i32, 16, hl as i32, wl as i32])?;

                    let xt = if p == 0 {
                        make_init_noise(c)?
                    } else {
                        rank3_xt.remove(&c).expect("rank 3 missing xt state")
                    };
                    let sigma = sched.sigmas[p];
                    let x0_pred = xt.subtract(&flow.multiply(Array::from_f32(sigma))?)?;
                    let next_lat = if p < 3 {
                        let sigma_next = sched.sigmas[p + 1];
                        mlx_rs::random::seed(
                            seed.wrapping_add(((c * 16 + p + 1) as u64).wrapping_mul(104729)),
                        )?;
                        let eps = mlx_rs::random::normal::<f32>(xt.shape(), None, None, None)?;
                        let x_next = x0_pred
                            .multiply(Array::from_f32(1.0 - sigma_next))?
                            .add(&eps.multiply(Array::from_f32(sigma_next))?)?
                            .contiguous()?;
                        x_next.eval()?;
                        rank3_xt.insert(c, x_next.clone());
                        x_next
                    } else {
                        let clean = x0_pred.contiguous()?;
                        clean.eval()?;
                        clean
                    };
                    tx_lat_r3 = Some(next_lat);
                } else {
                    // Rank 3 commit pass (p == 4): ensure KV eval finished
                    x.eval()?;
                }
            }

            // 2. Deadlock-free checkerboard ring exchange across dual-wire TB5 RDMA (half-BW INT8 when enabled!):
            //    Phase A: Even ranks (0 -> 1, 2 -> 3) send while Odd ranks (1, 3) recv!
            //    Phase B: Odd ranks (1 -> 2, 3 -> 0) send while Even ranks (2, 0) recv!
            let act_shape = if use_i8_rdma { [s_full, WAN_DIM + 4] } else { [s_full, WAN_DIM] };
            let act_dtype = if use_i8_rdma { Dtype::Int8 } else { Dtype::Bfloat16 };
            let lat_shape = [f as i32, 16, hl as i32, wl as i32];

            // Phase A: links 0->1 and 2->3
            match self.rank {
                0 => {
                    if let Some(ref a) = tx_act {
                        dist.send(a, 1)?.eval()?;
                    }
                }
                1 => {
                    if pp4_slot(0, tick, num_chunks).is_some() {
                        let rx = dist.recv(&act_shape, act_dtype, 0)?;
                        rx.eval()?;
                        stage_in_act = Some(if use_i8_rdma { fused_wan_unpack_act_i8(&rx)? } else { rx });
                    }
                }
                2 => {
                    if let Some(ref a) = tx_act {
                        dist.send(a, 3)?.eval()?;
                    }
                }
                3 => {
                    if pp4_slot(2, tick, num_chunks).is_some() {
                        let rx = dist.recv(&act_shape, act_dtype, 2)?;
                        rx.eval()?;
                        stage_in_act = Some(if use_i8_rdma { fused_wan_unpack_act_i8(&rx)? } else { rx });
                    }
                }
                _ => unreachable!(),
            }

            // Phase B: links 1->2 and 3->0
            match self.rank {
                1 => {
                    if let Some(ref a) = tx_act {
                        dist.send(a, 2)?.eval()?;
                    }
                }
                2 => {
                    if pp4_slot(1, tick, num_chunks).is_some() {
                        let rx = dist.recv(&act_shape, act_dtype, 1)?;
                        rx.eval()?;
                        stage_in_act = Some(if use_i8_rdma { fused_wan_unpack_act_i8(&rx)? } else { rx });
                    }
                }
                3 => {
                    if let Some(ref lat) = tx_lat_r3 {
                        dist.send(lat, 0)?.eval()?;
                    }
                }
                0 => {
                    if let Some((_, p_r3)) = pp4_slot(3, tick, num_chunks) {
                        if p_r3 < 4 {
                            let rx = dist.recv(&lat_shape, Dtype::Float32, 3)?;
                            rx.eval()?;
                            rank0_in_lat = Some(rx);
                        }
                    }
                }
                _ => unreachable!(),
            }
        }

        let _ = self.world;
        Ok((chunk_emit_ms, ttff_chunk_ms))
    }
}
