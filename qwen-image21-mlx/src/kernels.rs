//! Custom Metal kernels for `Qwen-Image-2.1` on Apple Silicon (M5 Ultra Metal 4).
//!
//! Covers:
//! - `fused_adaln_mod_q8`: optional gated residual add + no-affine LayerNorm * (1 + scale) + per-row INT8 quant
//! - `fused_adaln_mod_bf16`: final `norm_out` no-affine LayerNorm * (1 + scale) -> BF16
//! - `fused_qkv_qknorm_rope3d_bnsd`: single-Mac zero-barrier QKV split + Q/K RMSNorm + 3D complex-pair RoPE -> BNSD
//! - `fused_qkv_qknorm_rope3d_pack_ulysses_i8` + `fused_ulysses_unpack_qkv_i8`: half-BW INT8 Ulysses A2A #1
//! - `fused_ulysses_pack_out_i8` + `fused_ulysses_unpack_out_i8_q8`: half-BW INT8 Ulysses A2A #2 -> direct W8A8 input
//! - `fused_swiglu_q8`: fused `SiLU(gate) * up` + per-row dynamic INT8 quant for NAX W8A8 `down` GEMM
//! - `fused_vae_rmsnorm_silu` & `fused_vae_dupup_add`: NHWC native VAE kernels

use std::sync::OnceLock;

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const ADALN_MOD_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg  = simdgroup_index_in_threadgroup;
    uint ln  = thread_index_in_simdgroup;
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;

    int l_txt = params[0];
    int do_res = params[1];
    int mod_row = (int(row) < l_txt) ? 1 : 0;
    uint base = row * (uint)D;
    uint mbase = (uint)mod_row * (uint)D;

    float lsum = 0.0f;
    float lsq  = 0.0f;
    for (uint i = tid; i < (uint)D; i += THREADS) {
        float hv = float(h[base + i]);
        if (do_res != 0) {
            hv += float(gate_th[mbase + i]) * float(delta[base + i]);
        }
        h_out[base + i] = bfloat16_t(hv);
        lsum += hv;
        lsq  += hv * hv;
    }

    threadgroup float sh_sum[NSG];
    threadgroup float sh_sq[NSG];
    float s_sum = simd_sum(lsum);
    float s_sq  = simd_sum(lsq);
    if (ln == 0) { sh_sum[sg] = s_sum; sh_sq[sg] = s_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float vs = (ln < NSG) ? sh_sum[ln] : 0.0f;
        float vq = (ln < NSG) ? sh_sq[ln]  : 0.0f;
        vs = simd_sum(vs);
        vq = simd_sum(vq);
        if (ln == 0) { sh_sum[0] = vs; sh_sq[0] = vq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = sh_sum[0] / float(D);
    float var  = max(sh_sq[0] / float(D) - mean * mean, 0.0f);
    float inv_std = metal::rsqrt(var + 1e-6f);

    float lmax = 0.0f;
    for (uint i = tid; i < (uint)D; i += THREADS) {
        float y = (float(h_out[base + i]) - mean) * inv_std * float(scale_p1[mbase + i]);
        lmax = max(lmax, metal::abs(y));
    }

    float sg_m = simd_max(lmax);
    if (ln == 0) sh_sum[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float vm = (ln < NSG) ? sh_sum[ln] : 0.0f;
        vm = simd_max(vm);
        if (ln == 0) sh_sum[0] = vm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = max(sh_sum[0] / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) x_scale[row] = bfloat16_t(sc);

    for (uint i = tid; i < (uint)D; i += THREADS) {
        float y = (float(h_out[base + i]) - mean) * inv_std * float(scale_p1[mbase + i]);
        int q = int(metal::rint(clamp(y * inv_sc, -127.0f, 127.0f)));
        x_q[base + i] = char(q);
    }
"#;

const ADALN_MOD_BF16_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg  = simdgroup_index_in_threadgroup;
    uint ln  = thread_index_in_simdgroup;
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;

    uint base = row * (uint)D;
    float lsum = 0.0f;
    float lsq  = 0.0f;
    for (uint i = tid; i < (uint)D; i += THREADS) {
        float hv = float(h[base + i]);
        lsum += hv;
        lsq  += hv * hv;
    }

    threadgroup float sh_sum[NSG];
    threadgroup float sh_sq[NSG];
    float s_sum = simd_sum(lsum);
    float s_sq  = simd_sum(lsq);
    if (ln == 0) { sh_sum[sg] = s_sum; sh_sq[sg] = s_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float vs = (ln < NSG) ? sh_sum[ln] : 0.0f;
        float vq = (ln < NSG) ? sh_sq[ln]  : 0.0f;
        vs = simd_sum(vs);
        vq = simd_sum(vq);
        if (ln == 0) { sh_sum[0] = vs; sh_sq[0] = vq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = sh_sum[0] / float(D);
    float var  = max(sh_sq[0] / float(D) - mean * mean, 0.0f);
    float inv_std = metal::rsqrt(var + 1e-6f);

    for (uint i = tid; i < (uint)D; i += THREADS) {
        float y = (float(h[base + i]) - mean) * inv_std * float(scale_p1[i]);
        out[base + i] = bfloat16_t(y);
    }
"#;

const SWIGLU_Q8_SRC: &str = r#"
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg  = simdgroup_index_in_threadgroup;
    uint ln  = thread_index_in_simdgroup;
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;

    uint base = row * (uint)(2 * INTER);
    uint obase = row * (uint)INTER;

    float lmax = 0.0f;
    for (uint i = tid; i < (uint)INTER; i += THREADS) {
        float g = float(gate_up[base + i]);
        float u = float(gate_up[base + (uint)INTER + i]);
        float y = (g / (1.0f + metal::exp(-g))) * u;
        lmax = max(lmax, metal::abs(y));
    }

    threadgroup float sh_max[NSG];
    float sm = simd_max(lmax);
    if (ln == 0) sh_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float vm = (ln < NSG) ? sh_max[ln] : 0.0f;
        vm = simd_max(vm);
        if (ln == 0) sh_max[0] = vm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = max(sh_max[0] / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) x_scale[row] = bfloat16_t(sc);

    for (uint i = tid; i < (uint)INTER; i += THREADS) {
        float g = float(gate_up[base + i]);
        float u = float(gate_up[base + (uint)INTER + i]);
        float y = (g / (1.0f + metal::exp(-g))) * u;
        int q = int(metal::rint(clamp(y * inv_sc, -127.0f, 127.0f)));
        x_q[obase + i] = char(q);
    }
"#;

// Zero-barrier 1-simdgroup-per-head QKV split + Q/K RMSNorm + 3D interleaved complex-pair RoPE -> BNSD
// qkv: [T, 3 * H * 128] BF16 -> q, k, v: [1, H, T, 128] BF16
// cos, sin: [T, 128] F32 where cos[2k]=cos[2k+1]=c_k, sin[2k]=-s_k, sin[2k+1]=+s_k
const QKV_QKNORM_ROPE3D_BNSD_SRC: &str = r#"
    uint tg = threadgroup_position_in_grid.x;
    uint ln = thread_index_in_simdgroup;
    uint T  = (uint)params[0];
    constexpr uint TOTAL_H = (uint)(3 * N_HEADS);

    uint h_idx = tg % TOTAL_H;
    uint t     = tg / TOTAL_H;
    uint which = h_idx / (uint)N_HEADS;
    uint h     = h_idx % (uint)N_HEADS;

    uint in_base  = (t * TOTAL_H + h_idx) * 128u;
    uint out_base = (h * T + t) * 128u;

    if (which < 2u) {
        float x0 = float(qkv[in_base + 2u * ln]);
        float x1 = float(qkv[in_base + 2u * ln + 1u]);
        float x2 = float(qkv[in_base + 64u + 2u * ln]);
        float x3 = float(qkv[in_base + 64u + 2u * ln + 1u]);
        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        float inv_rms = metal::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + 1e-6f);

        device const bfloat16_t* nw = (which == 0u) ? q_norm_w : k_norm_w;
        float r0 = x0 * inv_rms * float(nw[2u * ln]);
        float r1 = x1 * inv_rms * float(nw[2u * ln + 1u]);
        float r2 = x2 * inv_rms * float(nw[64u + 2u * ln]);
        float r3 = x3 * inv_rms * float(nw[64u + 2u * ln + 1u]);

        uint rbase = t * 128u;
        float c0 = cos_t[rbase + 2u * ln];
        float s0 = sin_t[rbase + 2u * ln + 1u]; // +sin
        float c2 = cos_t[rbase + 64u + 2u * ln];
        float s2 = sin_t[rbase + 64u + 2u * ln + 1u];

        bfloat16_t y0 = bfloat16_t(r0 * c0 - r1 * s0);
        bfloat16_t y1 = bfloat16_t(r1 * c0 + r0 * s0);
        bfloat16_t y2 = bfloat16_t(r2 * c2 - r3 * s2);
        bfloat16_t y3 = bfloat16_t(r3 * c2 + r2 * s2);

        if (which == 0u) {
            q_out[out_base + 2u * ln] = y0;
            q_out[out_base + 2u * ln + 1u] = y1;
            q_out[out_base + 64u + 2u * ln] = y2;
            q_out[out_base + 64u + 2u * ln + 1u] = y3;
        } else {
            k_out[out_base + 2u * ln] = y0;
            k_out[out_base + 2u * ln + 1u] = y1;
            k_out[out_base + 64u + 2u * ln] = y2;
            k_out[out_base + 64u + 2u * ln + 1u] = y3;
        }
    } else {
        for (uint k = 0; k < 4; ++k) {
            uint d = k * 32u + ln;
            v_out[out_base + d] = qkv[in_base + d];
        }
    }
"#;

// Half-BW INT8 Ulysses Pack #1:
// qkv [S_local, 3 * H * 128] BF16 -> tx [WORLD, 3, H_loc, S_local, 132] uint8
// Each 132-byte record = 128 int8 + 4-byte float scale at offset 128!
const ULYSSES_PACK_QKV_I8_SRC: &str = r#"
    uint tg = threadgroup_position_in_grid.x;
    uint ln = thread_index_in_simdgroup;
    uint S_loc = (uint)params[0];
    constexpr uint TOTAL_H = (uint)(3 * N_HEADS);
    constexpr uint H_LOC = (uint)(N_HEADS / WORLD);

    uint h_idx = tg % TOTAL_H;
    uint t     = tg / TOTAL_H;
    uint which = h_idx / (uint)N_HEADS;
    uint h     = h_idx % (uint)N_HEADS;
    uint dst   = h / H_LOC;
    uint h_loc = h % H_LOC;

    uint in_base = (t * TOTAL_H + h_idx) * 128u;
    float y0, y1, y2, y3;
    if (which < 2u) {
        float x0 = float(qkv[in_base + 2u * ln]);
        float x1 = float(qkv[in_base + 2u * ln + 1u]);
        float x2 = float(qkv[in_base + 64u + 2u * ln]);
        float x3 = float(qkv[in_base + 64u + 2u * ln + 1u]);
        float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        float inv_rms = metal::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + 1e-6f);

        device const bfloat16_t* nw = (which == 0u) ? q_norm_w : k_norm_w;
        float r0 = x0 * inv_rms * float(nw[2u * ln]);
        float r1 = x1 * inv_rms * float(nw[2u * ln + 1u]);
        float r2 = x2 * inv_rms * float(nw[64u + 2u * ln]);
        float r3 = x3 * inv_rms * float(nw[64u + 2u * ln + 1u]);

        uint rbase = t * 128u;
        float c0 = cos_t[rbase + 2u * ln];
        float s0 = sin_t[rbase + 2u * ln + 1u];
        float c2 = cos_t[rbase + 64u + 2u * ln];
        float s2 = sin_t[rbase + 64u + 2u * ln + 1u];

        y0 = r0 * c0 - r1 * s0;
        y1 = r1 * c0 + r0 * s0;
        y2 = r2 * c2 - r3 * s2;
        y3 = r3 * c2 + r2 * s2;
    } else {
        y0 = float(qkv[in_base + 2u * ln]);
        y1 = float(qkv[in_base + 2u * ln + 1u]);
        y2 = float(qkv[in_base + 64u + 2u * ln]);
        y3 = float(qkv[in_base + 64u + 2u * ln + 1u]);
    }

    float amax = simd_max(max(max(metal::abs(y0), metal::abs(y1)), max(metal::abs(y2), metal::abs(y3))));
    float sc = max(amax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;

    uint rec = (((dst * 3u + which) * H_LOC + h_loc) * S_loc + t) * 132u;
    tx[rec + 2u * ln]           = uchar(char(int(metal::rint(clamp(y0 * inv_sc, -127.0f, 127.0f)))));
    tx[rec + 2u * ln + 1u]      = uchar(char(int(metal::rint(clamp(y1 * inv_sc, -127.0f, 127.0f)))));
    tx[rec + 64u + 2u * ln]     = uchar(char(int(metal::rint(clamp(y2 * inv_sc, -127.0f, 127.0f)))));
    tx[rec + 64u + 2u * ln + 1u]= uchar(char(int(metal::rint(clamp(y3 * inv_sc, -127.0f, 127.0f)))));

    if (ln == 0) {
        uint bits = as_type<uint>(sc);
        tx[rec + 128u] = uchar(bits & 0xffu);
        tx[rec + 129u] = uchar((bits >> 8) & 0xffu);
        tx[rec + 130u] = uchar((bits >> 16) & 0xffu);
        tx[rec + 131u] = uchar((bits >> 24) & 0xffu);
    }
"#;

// Half-BW INT8 Ulysses Unpack #1:
// rx [WORLD, 3, H_loc, S_loc, 132] uint8 -> q, k, v [1, H_loc, S_real, 128] BF16
const ULYSSES_UNPACK_QKV_I8_SRC: &str = r#"
    uint tg = threadgroup_position_in_grid.x;
    uint ln = thread_index_in_simdgroup;
    uint S_loc  = (uint)params[0];
    uint S_real = (uint)params[1];
    constexpr uint H_LOC = (uint)H_PER_RANK;

    uint total_hw = 3u * H_LOC;
    uint hw = tg % total_hw;
    uint t  = tg / total_hw;
    uint which = hw / H_LOC;
    uint h_loc = hw % H_LOC;

    uint src   = t / S_loc;
    uint t_loc = t % S_loc;
    uint rec   = (((src * 3u + which) * H_LOC + h_loc) * S_loc + t_loc) * 132u;

    uint bits = uint(rx[rec + 128u])
              | (uint(rx[rec + 129u]) << 8)
              | (uint(rx[rec + 130u]) << 16)
              | (uint(rx[rec + 131u]) << 24);
    float sc = as_type<float>(bits);

    uint out_base = (h_loc * S_real + t) * 128u;
    for (uint k = 0; k < 4; ++k) {
        uint d = k * 32u + ln;
        float val = float(char(rx[rec + d])) * sc;
        bfloat16_t bv = bfloat16_t(val);
        if (which == 0u) q_out[out_base + d] = bv;
        else if (which == 1u) k_out[out_base + d] = bv;
        else v_out[out_base + d] = bv;
    }
"#;

// Half-BW INT8 Ulysses Pack #2:
// attn [1, H_loc, S_real, 128] BF16 -> tx [WORLD, H_loc, S_loc, 132] uint8
const ULYSSES_PACK_OUT_I8_SRC: &str = r#"
    uint tg = threadgroup_position_in_grid.x;
    uint ln = thread_index_in_simdgroup;
    uint S_loc  = (uint)params[0];
    uint S_real = (uint)params[1];
    constexpr uint H_LOC = (uint)H_PER_RANK;

    uint h_loc = tg % H_LOC;
    uint t_all = tg / H_LOC;
    uint dst   = t_all / S_loc;
    uint t_loc = t_all % S_loc;
    uint rec   = ((dst * H_LOC + h_loc) * S_loc + t_loc) * 132u;

    if (t_all >= S_real) {
        for (uint k = 0; k < 4; ++k) tx[rec + k * 32u + ln] = 0u;
        if (ln == 0) {
            tx[rec + 128u] = 0u; tx[rec + 129u] = 0u; tx[rec + 130u] = 0u; tx[rec + 131u] = 0u;
        }
        return;
    }

    uint in_base = (h_loc * S_real + t_all) * 128u;
    float v0 = float(attn[in_base + ln]);
    float v1 = float(attn[in_base + 32u + ln]);
    float v2 = float(attn[in_base + 64u + ln]);
    float v3 = float(attn[in_base + 96u + ln]);
    float amax = simd_max(max(max(metal::abs(v0), metal::abs(v1)), max(metal::abs(v2), metal::abs(v3))));
    float sc = max(amax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;

    tx[rec + ln]       = uchar(char(int(metal::rint(clamp(v0 * inv_sc, -127.0f, 127.0f)))));
    tx[rec + 32u + ln] = uchar(char(int(metal::rint(clamp(v1 * inv_sc, -127.0f, 127.0f)))));
    tx[rec + 64u + ln] = uchar(char(int(metal::rint(clamp(v2 * inv_sc, -127.0f, 127.0f)))));
    tx[rec + 96u + ln] = uchar(char(int(metal::rint(clamp(v3 * inv_sc, -127.0f, 127.0f)))));

    if (ln == 0) {
        uint bits = as_type<uint>(sc);
        tx[rec + 128u] = uchar(bits & 0xffu);
        tx[rec + 129u] = uchar((bits >> 8) & 0xffu);
        tx[rec + 130u] = uchar((bits >> 16) & 0xffu);
        tx[rec + 131u] = uchar((bits >> 24) & 0xffu);
    }
"#;

// Half-BW INT8 Ulysses Unpack #2 -> direct row-quantized (ao_q [S_loc, D] int8, ao_s [S_loc] BF16) for W8A8 to_out!
// rx [WORLD, H_loc, S_loc, 132] uint8
const ULYSSES_UNPACK_OUT_I8_Q8_SRC: &str = r#"
    uint t   = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg  = simdgroup_index_in_threadgroup;
    uint ln  = thread_index_in_simdgroup;
    uint S_loc = (uint)params[0];
    constexpr uint THREADS = 256;
    constexpr uint NSG = 8;
    constexpr uint H_LOC = (uint)H_PER_RANK;
    constexpr uint D = (uint)(N_HEADS * 128);

    float lmax = 0.0f;
    for (uint i = tid; i < D; i += THREADS) {
        uint h = i >> 7;
        uint d = i & 127u;
        uint src = h / H_LOC;
        uint hl  = h % H_LOC;
        uint rec = ((src * H_LOC + hl) * S_loc + t) * 132u;
        uint bits = uint(rx[rec + 128u])
                  | (uint(rx[rec + 129u]) << 8)
                  | (uint(rx[rec + 130u]) << 16)
                  | (uint(rx[rec + 131u]) << 24);
        float val = float(char(rx[rec + d])) * as_type<float>(bits);
        lmax = max(lmax, metal::abs(val));
    }

    threadgroup float sh_max[NSG];
    float sm = simd_max(lmax);
    if (ln == 0) sh_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float vm = (ln < NSG) ? sh_max[ln] : 0.0f;
        vm = simd_max(vm);
        if (ln == 0) sh_max[0] = vm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc = max(sh_max[0] / 127.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    if (tid == 0) ao_s[t] = bfloat16_t(sc);

    uint obase = t * D;
    for (uint i = tid; i < D; i += THREADS) {
        uint h = i >> 7;
        uint d = i & 127u;
        uint src = h / H_LOC;
        uint hl  = h % H_LOC;
        uint rec = ((src * H_LOC + hl) * S_loc + t) * 132u;
        uint bits = uint(rx[rec + 128u])
                  | (uint(rx[rec + 129u]) << 8)
                  | (uint(rx[rec + 130u]) << 16)
                  | (uint(rx[rec + 131u]) << 24);
        float val = float(char(rx[rec + d])) * as_type<float>(bits);
        ao_q[obase + i] = char(int(metal::rint(clamp(val * inv_sc, -127.0f, 127.0f))));
    }
"#;

// NHWC VAE Channel RMSNorm (gamma already scaled by sqrt(C)) + optional SiLU
// x: [1, H, W, C] BF16, gamma: [C] F32 -> out: [1, H, W, C] BF16
const VAE_RMSNORM_SILU_NHWC_SRC: &str = r#"
    uint pix = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint sg  = simdgroup_index_in_threadgroup;
    uint ln  = thread_index_in_simdgroup;
    constexpr uint THREADS = 128;
    constexpr uint NSG = 4;

    uint base = pix * (uint)C;
    float lsq = 0.0f;
    for (uint c = tid; c < (uint)C; c += THREADS) {
        float v = float(x[base + c]);
        lsq += v * v;
    }

    threadgroup float sh_sq[NSG];
    float sq = simd_sum(lsq);
    if (ln == 0) sh_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (ln < NSG) ? sh_sq[ln] : 0.0f;
        v = simd_sum(v);
        if (ln == 0) sh_sq[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // gamma_scaled already contains gamma * sqrt(C), so inv_norm = rsqrt(sum_sq + 1e-12)
    float inv_norm = metal::rsqrt(sh_sq[0] + 1e-12f);
    for (uint c = tid; c < (uint)C; c += THREADS) {
        float y = float(x[base + c]) * inv_norm * gamma_scaled[c];
        if (DO_SILU) {
            y = y / (1.0f + metal::exp(-y));
        }
        out[base + c] = bfloat16_t(y);
    }
"#;

// NHWC VAE DupUp 2x spatial shortcut residual add:
// x_in: [B, H, W, IN_C] BF16, y_in: [B, 2H, 2W, OUT_C] BF16 -> out: [B, 2H, 2W, OUT_C] BF16
// params = [H, W, total_elements] — explicitly bounds-checked for arbitrary unaligned totals.
const VAE_DUPUP_ADD_NHWC_SRC: &str = r#"
    uint idx = thread_position_in_grid.x;
    uint H = (uint)params[0];
    uint W = (uint)params[1];
    uint total = (uint)params[2];
    if (idx >= total) return;
    uint W2 = W * 2u;
    constexpr uint REPEATS = (uint)((OUT_C * 4) / IN_C);

    uint oc = idx % (uint)OUT_C;
    uint p2 = idx / (uint)OUT_C;
    uint x2 = p2 % W2;
    uint y2 = (p2 / W2) % (H * 2u);
    uint b  = p2 / (W2 * H * 2u);

    uint h = y2 >> 1;
    uint w = x2 >> 1;
    uint dy = y2 & 1u;
    uint sc = (oc * 4u + dy * 2u) / REPEATS;

    float add_v = float(x_in[((b * H + h) * W + w) * (uint)IN_C + sc]);
    out[idx] = bfloat16_t(float(y_in[idx]) + add_v);
"#;

static K_ADALN_Q8: OnceLock<MetalKernel> = OnceLock::new();
static K_ADALN_BF16: OnceLock<MetalKernel> = OnceLock::new();
static K_SWIGLU_Q8: OnceLock<MetalKernel> = OnceLock::new();
static K_QKV_BNSD: OnceLock<MetalKernel> = OnceLock::new();
static K_ULY_PACK_QKV: OnceLock<MetalKernel> = OnceLock::new();
static K_ULY_UNPACK_QKV: OnceLock<MetalKernel> = OnceLock::new();
static K_ULY_PACK_OUT: OnceLock<MetalKernel> = OnceLock::new();
static K_ULY_UNPACK_OUT: OnceLock<MetalKernel> = OnceLock::new();
static K_VAE_NORM: OnceLock<MetalKernel> = OnceLock::new();
static K_VAE_DUPUP: OnceLock<MetalKernel> = OnceLock::new();

/// Optional gated residual add + no-affine LayerNorm * (1 + scale) + per-row dynamic INT8 quant.
/// Returns `(h_updated [T, D] BF16, x_q [T, D] Int8, x_scale [T] BF16)`.
pub fn fused_adaln_mod_q8(
    h: &Array,
    delta: Option<&Array>,
    scale_p1: &Array, // [2, D] F32
    gate_th: Option<&Array>, // [2, D] F32
    l_txt: i32,
) -> Result<(Array, Array, Array), Exception> {
    let k = K_ADALN_Q8.get_or_init(|| {
        MetalKernel::new(
            "qimg21_adaln_mod_q8",
            &["h", "delta", "scale_p1", "gate_th", "params"],
            &["h_out", "x_q", "x_scale"],
            ADALN_MOD_Q8_SRC,
            "",
        )
        .expect("create qimg21_adaln_mod_q8")
    });
    let sh = h.shape();
    let t = sh[0];
    let d = sh[1];
    let (do_res, del_arr, gate_arr) = match (delta, gate_th) {
        (Some(del), Some(g)) => (1i32, del, g),
        _ => (0i32, h, scale_p1),
    };
    let params = Array::from_slice(&[l_txt, do_res], &[2]);
    let mut outs = k.apply(
        &[h, del_arr, scale_p1, gate_arr, &params],
        &Launch {
            outputs: &[
                (&[t, d], Dtype::Bfloat16),
                (&[t, d], Dtype::Int8),
                (&[t], Dtype::Bfloat16),
            ],
            grid: [t * 256, 1, 1],
            threadgroup: [256, 1, 1],
            ints: &[("D", d)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let x_scale = outs.pop().unwrap();
    let x_q = outs.pop().unwrap();
    let h_out = outs.pop().unwrap();
    Ok((h_out, x_q, x_scale))
}

/// Final `norm_out`: no-affine LayerNorm * `(1 + scale)` -> BF16 `[T, D]`.
pub fn fused_adaln_mod_bf16(h: &Array, scale_p1_row0: &Array) -> Result<Array, Exception> {
    let k = K_ADALN_BF16.get_or_init(|| {
        MetalKernel::new(
            "qimg21_adaln_mod_bf16",
            &["h", "scale_p1"],
            &["out"],
            ADALN_MOD_BF16_SRC,
            "",
        )
        .expect("create qimg21_adaln_mod_bf16")
    });
    let sh = h.shape();
    let t = sh[0];
    let d = sh[1];
    Ok(k.apply(
        &[h, scale_p1_row0],
        &Launch {
            outputs: &[(&[t, d], Dtype::Bfloat16)],
            grid: [t * 256, 1, 1],
            threadgroup: [256, 1, 1],
            ints: &[("D", d)],
            dtypes: &[],
            bools: &[],
        },
    )?
    .pop()
    .unwrap())
}

/// Fused `SiLU(gate) * up` + dynamic per-row INT8 quant for NAX W8A8 `down` GEMM.
pub fn fused_swiglu_q8(gate_up: &Array) -> Result<(Array, Array), Exception> {
    let k = K_SWIGLU_Q8.get_or_init(|| {
        MetalKernel::new(
            "qimg21_swiglu_q8",
            &["gate_up"],
            &["x_q", "x_scale"],
            SWIGLU_Q8_SRC,
            "",
        )
        .expect("create qimg21_swiglu_q8")
    });
    let sh = gate_up.shape();
    let t = sh[0];
    let inter = sh[1] / 2;
    let mut outs = k.apply(
        &[gate_up],
        &Launch {
            outputs: &[(&[t, inter], Dtype::Int8), (&[t], Dtype::Bfloat16)],
            grid: [t * 256, 1, 1],
            threadgroup: [256, 1, 1],
            ints: &[("INTER", inter)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let x_scale = outs.pop().unwrap();
    let x_q = outs.pop().unwrap();
    Ok((x_q, x_scale))
}

/// Single-Mac QKV split + Q/K RMSNorm + 3D complex-pair RoPE -> `(Q, K, V)` `[1, H, T, 128]` BF16.
pub fn fused_qkv_qknorm_rope3d_bnsd(
    qkv: &Array,
    q_norm_w: &Array,
    k_norm_w: &Array,
    cos_t: &Array,
    sin_t: &Array,
    n_heads: i32,
) -> Result<(Array, Array, Array), Exception> {
    let k = K_QKV_BNSD.get_or_init(|| {
        MetalKernel::new(
            "qimg21_qkv_qknorm_rope3d_bnsd",
            &["qkv", "q_norm_w", "k_norm_w", "cos_t", "sin_t", "params"],
            &["q_out", "k_out", "v_out"],
            QKV_QKNORM_ROPE3D_BNSD_SRC,
            "",
        )
        .expect("create qimg21_qkv_qknorm_rope3d_bnsd")
    });
    let t = qkv.shape()[0];
    let params = Array::from_slice(&[t], &[1]);
    let mut outs = k.apply(
        &[qkv, q_norm_w, k_norm_w, cos_t, sin_t, &params],
        &Launch {
            outputs: &[
                (&[1, n_heads, t, 128], Dtype::Bfloat16),
                (&[1, n_heads, t, 128], Dtype::Bfloat16),
                (&[1, n_heads, t, 128], Dtype::Bfloat16),
            ],
            grid: [t * 3 * n_heads * 32, 1, 1],
            threadgroup: [32, 1, 1],
            ints: &[("N_HEADS", n_heads)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v = outs.pop().unwrap();
    let k_out = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, k_out, v))
}

/// Ulysses INT8 All-to-All #1 pack: `[S_loc, 3*H*128]` -> `[world, 3, H_loc, S_loc, 132]` Uint8.
pub fn fused_qkv_qknorm_rope3d_pack_ulysses_i8(
    qkv: &Array,
    q_norm_w: &Array,
    k_norm_w: &Array,
    cos_t: &Array,
    sin_t: &Array,
    world: i32,
    n_heads: i32,
) -> Result<Array, Exception> {
    let k = K_ULY_PACK_QKV.get_or_init(|| {
        MetalKernel::new(
            "qimg21_ulysses_pack_qkv_i8",
            &["qkv", "q_norm_w", "k_norm_w", "cos_t", "sin_t", "params"],
            &["tx"],
            ULYSSES_PACK_QKV_I8_SRC,
            "",
        )
        .expect("create qimg21_ulysses_pack_qkv_i8")
    });
    let s_loc = qkv.shape()[0];
    let h_loc = n_heads / world;
    let params = Array::from_slice(&[s_loc], &[1]);
    Ok(k.apply(
        &[qkv, q_norm_w, k_norm_w, cos_t, sin_t, &params],
        &Launch {
            outputs: &[(&[world, 3, h_loc, s_loc, 132], Dtype::Uint8)],
            grid: [s_loc * 3 * n_heads * 32, 1, 1],
            threadgroup: [32, 1, 1],
            ints: &[("N_HEADS", n_heads), ("WORLD", world)],
            dtypes: &[],
            bools: &[],
        },
    )?
    .pop()
    .unwrap())
}

/// Ulysses INT8 All-to-All #1 unpack: `[world, 3, H_loc, S_loc, 132]` -> `(Q, K, V)` `[1, H_loc, S_real, 128]`.
pub fn fused_ulysses_unpack_qkv_i8(
    rx: &Array,
    s_loc: i32,
    s_real: i32,
    h_per_rank: i32,
) -> Result<(Array, Array, Array), Exception> {
    let k = K_ULY_UNPACK_QKV.get_or_init(|| {
        MetalKernel::new(
            "qimg21_ulysses_unpack_qkv_i8",
            &["rx", "params"],
            &["q_out", "k_out", "v_out"],
            ULYSSES_UNPACK_QKV_I8_SRC,
            "",
        )
        .expect("create qimg21_ulysses_unpack_qkv_i8")
    });
    let params = Array::from_slice(&[s_loc, s_real], &[2]);
    let mut outs = k.apply(
        &[rx, &params],
        &Launch {
            outputs: &[
                (&[1, h_per_rank, s_real, 128], Dtype::Bfloat16),
                (&[1, h_per_rank, s_real, 128], Dtype::Bfloat16),
                (&[1, h_per_rank, s_real, 128], Dtype::Bfloat16),
            ],
            grid: [s_real * 3 * h_per_rank * 32, 1, 1],
            threadgroup: [32, 1, 1],
            ints: &[("H_PER_RANK", h_per_rank)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let v = outs.pop().unwrap();
    let k_out = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    Ok((q, k_out, v))
}

/// Ulysses INT8 All-to-All #2 pack: `[1, H_loc, S_real, 128]` -> `[world, H_loc, S_loc, 132]` Uint8.
pub fn fused_ulysses_pack_out_i8(
    attn: &Array,
    world: i32,
    s_loc: i32,
    s_real: i32,
    h_per_rank: i32,
) -> Result<Array, Exception> {
    let k = K_ULY_PACK_OUT.get_or_init(|| {
        MetalKernel::new(
            "qimg21_ulysses_pack_out_i8",
            &["attn", "params"],
            &["tx"],
            ULYSSES_PACK_OUT_I8_SRC,
            "",
        )
        .expect("create qimg21_ulysses_pack_out_i8")
    });
    let params = Array::from_slice(&[s_loc, s_real], &[2]);
    Ok(k.apply(
        &[attn, &params],
        &Launch {
            outputs: &[(&[world, h_per_rank, s_loc, 132], Dtype::Uint8)],
            grid: [world * s_loc * h_per_rank * 32, 1, 1],
            threadgroup: [32, 1, 1],
            ints: &[("H_PER_RANK", h_per_rank)],
            dtypes: &[],
            bools: &[],
        },
    )?
    .pop()
    .unwrap())
}

/// Ulysses INT8 All-to-All #2 unpack directly into row-quantized `(ao_q [S_loc, D] Int8, ao_s [S_loc] BF16)`.
pub fn fused_ulysses_unpack_out_i8_q8(
    rx: &Array,
    s_loc: i32,
    h_per_rank: i32,
    n_heads: i32,
) -> Result<(Array, Array), Exception> {
    let k = K_ULY_UNPACK_OUT.get_or_init(|| {
        MetalKernel::new(
            "qimg21_ulysses_unpack_out_i8_q8",
            &["rx", "params"],
            &["ao_q", "ao_s"],
            ULYSSES_UNPACK_OUT_I8_Q8_SRC,
            "",
        )
        .expect("create qimg21_ulysses_unpack_out_i8_q8")
    });
    let params = Array::from_slice(&[s_loc], &[1]);
    let mut outs = k.apply(
        &[rx, &params],
        &Launch {
            outputs: &[
                (&[s_loc, n_heads * 128], Dtype::Int8),
                (&[s_loc], Dtype::Bfloat16),
            ],
            grid: [s_loc * 256, 1, 1],
            threadgroup: [256, 1, 1],
            ints: &[("H_PER_RANK", h_per_rank), ("N_HEADS", n_heads)],
            dtypes: &[],
            bools: &[],
        },
    )?;
    let ao_s = outs.pop().unwrap();
    let ao_q = outs.pop().unwrap();
    Ok((ao_q, ao_s))
}

/// NHWC VAE channel RMSNorm (with pre-scaled `gamma * sqrt(C)`) + optional SiLU.
pub fn fused_vae_rmsnorm_silu(
    x_nhwc: &Array,
    gamma_scaled: &Array,
    do_silu: bool,
) -> Result<Array, Exception> {
    let k = K_VAE_NORM.get_or_init(|| {
        MetalKernel::new(
            "qimg21_vae_rmsnorm_silu_nhwc",
            &["x", "gamma_scaled"],
            &["out"],
            VAE_RMSNORM_SILU_NHWC_SRC,
            "",
        )
        .expect("create qimg21_vae_rmsnorm_silu_nhwc")
    });
    let sh = x_nhwc.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let npix = b * h * w;
    Ok(k.apply(
        &[x_nhwc, gamma_scaled],
        &Launch {
            outputs: &[(&[b, h, w, c], Dtype::Bfloat16)],
            grid: [npix * 128, 1, 1],
            threadgroup: [128, 1, 1],
            ints: &[("C", c)],
            dtypes: &[],
            bools: &[("DO_SILU", do_silu)],
        },
    )?
    .pop()
    .unwrap())
}

/// NHWC VAE `QwenImage21DupUp3D` 2x spatial shortcut residual add.
pub fn fused_vae_dupup_add(x_in_nhwc: &Array, y_nhwc: &Array) -> Result<Array, Exception> {
    let k = K_VAE_DUPUP.get_or_init(|| {
        MetalKernel::new(
            "qimg21_vae_dupup_add_nhwc",
            &["x_in", "y_in", "params"],
            &["out"],
            VAE_DUPUP_ADD_NHWC_SRC,
            "",
        )
        .expect("create qimg21_vae_dupup_add_nhwc")
    });
    let xsh = x_in_nhwc.shape();
    let ysh = y_nhwc.shape();
    let (h, w, in_c) = (xsh[1], xsh[2], xsh[3]);
    let out_c = ysh[3];
    let total = ysh[0] * ysh[1] * ysh[2] * out_c;
    if total == 0 {
        return Ok(y_nhwc.clone());
    }
    let params = Array::from_slice(&[h, w, total], &[3]);
    let tg = 256i32;
    let grid = ((total + tg - 1) / tg) * tg;
    Ok(k.apply(
        &[x_in_nhwc, y_nhwc, &params],
        &Launch {
            outputs: &[(&[ysh[0], ysh[1], ysh[2], out_c], Dtype::Bfloat16)],
            grid: [grid, 1, 1],
            threadgroup: [tg, 1, 1],
            ints: &[("IN_C", in_c), ("OUT_C", out_c)],
            dtypes: &[],
            bools: &[],
        },
    )?
    .pop()
    .unwrap())
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn vae_dupup_add_unaligned_and_batched_bounds() {
        // Exercises odd spatial dims (H=3, W=5) where total is not a multiple of 256 and B=2
        let (b, h, w, in_c, out_c) = (2i32, 3i32, 5i32, 8i32, 4i32);
        let x_vals: Vec<f32> = (0..(b * h * w * in_c) as usize).map(|i| (i % 13) as f32 * 0.25).collect();
        let y_vals: Vec<f32> = (0..(b * 2 * h * 2 * w * out_c) as usize).map(|i| (i % 11) as f32 * 0.5).collect();
        let x = Array::from_slice(&x_vals, &[b, h, w, in_c]).as_dtype(Dtype::Bfloat16).unwrap();
        let y = Array::from_slice(&y_vals, &[b, 2 * h, 2 * w, out_c]).as_dtype(Dtype::Bfloat16).unwrap();
        let out = fused_vae_dupup_add(&x, &y).unwrap().as_dtype(Dtype::Float32).unwrap();
        out.eval().unwrap();
        assert_eq!(out.shape(), &[b, 2 * h, 2 * w, out_c]);
        let got = out.as_slice::<f32>();
        assert!(got.iter().all(|v| v.is_finite()), "non-finite values in dupup_add output");
        // Verify exact formula on batch 1 (previously broken when b > 0 due to unmasked y2 = p2 / W2!)
        let repeats = (out_c * 4) / in_c;
        for bi in 0..b as usize {
            for y2 in 0..(2 * h) as usize {
                for x2 in 0..(2 * w) as usize {
                    for oc in 0..out_c as usize {
                        let idx = (((bi * (2 * h as usize) + y2) * (2 * w as usize) + x2) * out_c as usize) + oc;
                        let sc = (oc * 4 + (y2 & 1) * 2) / repeats as usize;
                        let x_idx = (((bi * h as usize + (y2 >> 1)) * w as usize + (x2 >> 1)) * in_c as usize) + sc;
                        let expected = y_vals[idx] + x_vals[x_idx];
                        assert!((got[idx] - expected).abs() < 1e-2, "mismatch at b={bi} y2={y2} x2={x2} oc={oc}: got={} want={expected}", got[idx]);
                    }
                }
            }
        }
    }
}
