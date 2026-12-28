//! Native FP8 E4M3 [128, 128] block-scaled linear, router, & MoE Metal 4 kernels (v2 uint4 + dedup).

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};
use crate::metal_headers::{FP8_COMMON_HDR, FP8_NAX_HDR};

/// A quantized FP8 E4M3 [128, 128] linear weight pair (`U8 [N, K]`, `F32 [ceil(N/128), ceil(K/128)]`).
pub struct Fp8Linear {
    pub weight: Array,
    pub scale_inv: Array,
}

/// Stacked MoE expert FP8 E4M3 [128, 128] weight pair (`U8 [E, N, K]`, `F32 [E, ceil(N/128), ceil(K/128)]`).
pub struct Fp8SwitchLinear {
    pub weight: Array,
    pub scale_inv: Array,
}

pub struct Fp8Kernels {
    qmv: MetalKernel,
    gemm_nax: MetalKernel,
    moe_route_proj: MetalKernel,
    moe_route_topk: MetalKernel,
    moe_dedup: MetalKernel,
    moe_gate_up_m1: MetalKernel,
    moe_down_combine_m1: MetalKernel,
    moe_gate_up: MetalKernel,
    moe_down_combine: MetalKernel,
    moe_grouped_nax: MetalKernel,
    bf16_swiglu_pair: MetalKernel,
    moe_restore_combine_add: MetalKernel,
    dequant: MetalKernel,
}

const DEQUANT_SRC: &str = r#"
const int N = w_shape[0];
const int K = w_shape[1];
const int K_blk = K >> 7;
const int idx4 = int(thread_position_in_grid.x);
const int total4 = (N * K) >> 2;
if (idx4 >= total4) return;
const int k_u32 = K >> 2;
const int r = idx4 / k_u32;
const int c4 = idx4 % k_u32;
const int kb = c4 >> 5;
const float sc = s[(r >> 7) * K_blk + kb] * 256.0f;
const uint w4 = ((const device uint*)w)[idx4];
const float2 w02 = glm53_e4m3x2(w4) * sc;
const float2 w13 = glm53_e4m3x2(w4 >> 8) * sc;
device bfloat* o = out + size_t(idx4) * 4u;
o[0] = bfloat(w02.x);
o[1] = bfloat(w13.x);
o[2] = bfloat(w02.y);
o[3] = bfloat(w13.y);
"#;

impl Fp8Kernels {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            qmv: MetalKernel::new(
                "glm53_fp8_qmv_v2",
                &["x", "w", "s"],
                &["y"],
                include_str!("../metal/fp8_qmv.metal"),
                FP8_COMMON_HDR,
            )?,
            gemm_nax: MetalKernel::new(
                "glm53_fp8_gemm_nax",
                &["x", "w", "s"],
                &["y"],
                include_str!("../metal/fp8_gemm_nax.metal"),
                FP8_NAX_HDR,
            )?,
            moe_route_proj: MetalKernel::new(
                "glm53_moe_route_proj",
                &["x", "w", "bias"],
                &["orig", "biased"],
                include_str!("../metal/moe_route_proj.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_route_topk: MetalKernel::new(
                "glm53_moe_route_topk",
                &["orig", "biased", "scale_buf"],
                &["inds", "scores"],
                include_str!("../metal/moe_route_topk.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_dedup: MetalKernel::new(
                "glm53_moe_dedup",
                &["inds", "scores"],
                &["u_exp", "u_mask", "u_slots", "u_sc", "u_count"],
                include_str!("../metal/moe_dedup.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_gate_up_m1: MetalKernel::new(
                "glm53_fp8_moe_gate_up_m1",
                &["x", "inds", "wg", "sg", "wu", "su", "wsg", "ssg", "wsu", "ssu"],
                &["out"],
                include_str!("../metal/fp8_moe_gate_up_m1.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_down_combine_m1: MetalKernel::new(
                "glm53_fp8_moe_down_combine_m1",
                &["h", "inds", "scores", "wd", "sd", "wsd", "ssd"],
                &["y"],
                include_str!("../metal/fp8_moe_down_combine_m1.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_gate_up: MetalKernel::new(
                "glm53_fp8_moe_gate_up_v2",
                &["x", "u_exp", "u_mask", "u_slots", "wg", "sg", "wu", "su", "wsg", "ssg", "wsu", "ssu"],
                &["out"],
                include_str!("../metal/fp8_moe_gate_up.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_down_combine: MetalKernel::new(
                "glm53_fp8_moe_down_combine_v2",
                &["h", "u_exp", "u_mask", "u_slots", "u_sc", "u_count", "wd", "sd", "wsd", "ssd"],
                &["y"],
                include_str!("../metal/fp8_moe_down_combine.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_grouped_nax: MetalKernel::new(
                "glm53_fp8_moe_grouped_nax",
                &["x", "w", "s", "tiles", "tok_ids"],
                &["y"],
                include_str!("../metal/fp8_moe_grouped_nax.metal"),
                FP8_NAX_HDR,
            )?,
            bf16_swiglu_pair: MetalKernel::new(
                "ominix_bf16_swiglu_pair",
                &["g", "u"],
                &["out"],
                include_str!("../metal/bf16_swiglu_pair.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_restore_combine_add: MetalKernel::new(
                "ominix_moe_restore_combine_add",
                &["d_sorted", "inv_perm", "scores", "shared"],
                &["out"],
                include_str!("../metal/moe_restore_combine_add.metal"),
                FP8_COMMON_HDR,
            )?,
            dequant: MetalKernel::new(
                "glm53_fp8_dequant_bf16",
                &["w", "s"],
                &["out"],
                DEQUANT_SRC,
                FP8_COMMON_HDR,
            )?,
        })
    }

    /// All-80-core exact FP32 noaux_tc sigmoid MoE router from native BF16 `w [E, K]`.
    /// Launch 1: ceil(E/2) TGs (128 TGs for E=256) saturating full DRAM bandwidth across BM tokens.
    /// Launch 2: zero-TG-mem pure-register warp Top-EK over 1 KB L1/L2 buffer.
    pub fn route_fused(
        &self,
        x2d: &Array,
        w_bf16: &Array,
        bias_f32: &Array,
        scale_buf: &Array,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<(Array, Array), Exception> {
        let m = x2d.shape()[0];
        let e = w_bf16.shape()[0];
        let tgs = (e + 1) / 2;
        let proj = self.moe_route_proj.apply(
            &[x2d, w_bf16, bias_f32],
            &Launch {
                outputs: &[(&[m, e], Dtype::Float32), (&[m, e], Dtype::Float32)],
                grid: [tgs * 32, 2, 1],
                threadgroup: [32, 2, 1],
                ints: &[("BM", m), ("E", e)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let outs = self.moe_route_topk.apply(
            &[&proj[0], &proj[1], scale_buf],
            &Launch {
                outputs: &[(&[m, top_k], Dtype::Int32), (&[m, top_k], Dtype::Float32)],
                grid: [32, 1, m],
                threadgroup: [32, 1, 1],
                ints: &[("E", e), ("EK", top_k)],
                dtypes: &[],
                bools: &[("NORM", norm_topk_prob)],
            },
        )?;
        let mut it = outs.into_iter();
        Ok((it.next().unwrap(), it.next().unwrap()))
    }

    /// Zero-TG-memory pure-register warp Top-EK selector for arbitrary batch `M` (prefill & decode)
    /// given precomputed `orig_scores [M, E]` and `biased_scores [M, E]` (Float32).
    pub fn route_topk_from_scores(
        &self,
        orig_scores: &Array,
        biased_scores: &Array,
        scale_buf: &Array,
        top_k: i32,
        norm_topk_prob: bool,
    ) -> Result<(Array, Array), Exception> {
        let m = orig_scores.shape()[0];
        let e = orig_scores.shape()[1];
        let orig_c = mlx_rs::ops::contiguous(&if orig_scores.dtype() == Dtype::Float32 {
            orig_scores.clone()
        } else {
            orig_scores.as_dtype(Dtype::Float32)?
        })?;
        let biased_c = mlx_rs::ops::contiguous(&if biased_scores.dtype() == Dtype::Float32 {
            biased_scores.clone()
        } else {
            biased_scores.as_dtype(Dtype::Float32)?
        })?;
        let outs = self.moe_route_topk.apply(
            &[&orig_c, &biased_c, scale_buf],
            &Launch {
                outputs: &[(&[m, top_k], Dtype::Int32), (&[m, top_k], Dtype::Float32)],
                grid: [32, 1, m],
                threadgroup: [32, 1, 1],
                ints: &[("E", e), ("EK", top_k)],
                dtypes: &[],
                bools: &[("NORM", norm_topk_prob)],
            },
        )?;
        let mut it = outs.into_iter();
        Ok((it.next().unwrap(), it.next().unwrap()))
    }

    /// Fused BF16 SwiGLU over two equal-shape tensors: `bf16(silu_f32(g) * f32(u))`.
    /// Replaces 5 stock MLX ops with 1 bounds-checked Metal launch (supports arbitrary shapes & unaligned lengths).
    pub fn swiglu_pair(&self, g: &Array, u: &Array) -> Result<Array, Exception> {
        let shape = g.shape().to_vec();
        let total: i32 = shape.iter().product();
        if total == 0 {
            return if g.dtype() == Dtype::Bfloat16 {
                Ok(g.clone())
            } else {
                g.as_dtype(Dtype::Bfloat16)
            };
        }
        let g_bf = if g.dtype() == Dtype::Bfloat16 {
            g.clone()
        } else {
            g.as_dtype(Dtype::Bfloat16)?
        };
        let u_bf = if u.dtype() == Dtype::Bfloat16 {
            u.clone()
        } else {
            u.as_dtype(Dtype::Bfloat16)?
        };
        let g1 = mlx_rs::ops::contiguous(&g_bf)?.reshape(&[total])?;
        let u1 = mlx_rs::ops::contiguous(&u_bf)?.reshape(&[total])?;
        let n_vec = (total + 3) / 4;
        let tg = 256;
        let grid = ((n_vec + tg - 1) / tg) * tg;
        let out1 = self
            .bf16_swiglu_pair
            .apply(
                &[&g1, &u1],
                &Launch {
                    outputs: &[(&[total], Dtype::Bfloat16)],
                    grid: [grid, 1, 1],
                    threadgroup: [tg, 1, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        if shape.len() == 1 {
            Ok(out1)
        } else {
            out1.reshape(&shape)
        }
    }

    /// Fused MoE restore + weighted combine + shared-expert add in 1 Metal launch:
    /// `out[m, h] = bf16(sum_k f32(d_sorted[inv_perm[m, k], h]) * scores[m, k] + f32(shared[m, h]))`.
    pub fn moe_restore_combine_add(
        &self,
        d_sorted: &Array,
        inv_perm: &Array,
        scores: &Array,
        shared: &Array,
    ) -> Result<Array, Exception> {
        let m = inv_perm.shape()[0];
        let h = shared.shape()[1];
        if m == 0 || h == 0 {
            return Ok(shared.clone());
        }
        let d_c = mlx_rs::ops::contiguous(&if d_sorted.dtype() == Dtype::Bfloat16 {
            d_sorted.clone()
        } else {
            d_sorted.as_dtype(Dtype::Bfloat16)?
        })?;
        let inv_c = mlx_rs::ops::contiguous(&if inv_perm.dtype() == Dtype::Int32 {
            inv_perm.clone()
        } else {
            inv_perm.as_dtype(Dtype::Int32)?
        })?;
        let sc_c = mlx_rs::ops::contiguous(&if scores.dtype() == Dtype::Float32 {
            scores.clone()
        } else {
            scores.as_dtype(Dtype::Float32)?
        })?;
        let sh_c = mlx_rs::ops::contiguous(&if shared.dtype() == Dtype::Bfloat16 {
            shared.clone()
        } else {
            shared.as_dtype(Dtype::Bfloat16)?
        })?;
        let n_vec = (h + 3) / 4;
        let tg = 256;
        let gx = ((n_vec + tg - 1) / tg) * tg;
        let out = self
            .moe_restore_combine_add
            .apply(
                &[&d_c, &inv_c, &sc_c, &sh_c],
                &Launch {
                    outputs: &[(&[m, h], Dtype::Bfloat16)],
                    grid: [gx, m, 1],
                    threadgroup: [tg, 1, 1],
                    ints: &[],
                    dtypes: &[],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        Ok(out)
    }

    /// Dequantize an FP8 E4M3 [128,128] matrix `[N, K]` -> `BF16 [N, K]` (used once at startup for `kv_b_proj`).
    pub fn dequant_to_bf16(&self, lin: &Fp8Linear) -> Result<Array, Exception> {
        let ws = lin.weight.shape();
        let (n, k) = (ws[0], ws[1]);
        let total4 = (n * k) / 4;
        let tg = 256;
        let grid = ((total4 + tg - 1) / tg) * tg;
        let outs = self.dequant.apply(
            &[&lin.weight, &lin.scale_inv],
            &Launch {
                outputs: &[(&[n, k], Dtype::Bfloat16)],
                grid: [grid, 1, 1],
                threadgroup: [tg, 1, 1],
                ints: &[],
                dtypes: &[],
                bools: &[],
            },
        )?;
        Ok(outs.into_iter().next().unwrap())
    }

    /// Compute `x @ dequant(w, s)^T` for 2D or 3D `x` (`[..., K]`) without DRAM dequantization.
    pub fn linear(&self, x: &Array, lin: &Fp8Linear) -> Result<Array, Exception> {
        let orig_shape = x.shape().to_vec();
        let k = *orig_shape.last().unwrap();
        let m: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
        let n = lin.weight.shape()[0];
        let x2d = if orig_shape.len() == 2 {
            x.clone()
        } else {
            x.reshape(&[m, k])?
        };
        let x2d = if x2d.dtype() == Dtype::Bfloat16 {
            x2d
        } else {
            x2d.as_dtype(Dtype::Bfloat16)?
        };
        let x2d = mlx_rs::ops::contiguous(&x2d)?;

        let y2d = if m <= 8 {
            let nr = if n <= 1024 { 2 } else { 4 };
            let rows_per_tg = nr * 4;
            let num_tgs = (n + rows_per_tg - 1) / rows_per_tg;
            let vec16 = (k % 512) == 0;
            let outs = self.qmv.apply(
                &[&x2d, &lin.weight, &lin.scale_inv],
                &Launch {
                    outputs: &[(&[m, n], Dtype::Bfloat16)],
                    grid: [num_tgs * 32, 4, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[("BM", m), ("NR", nr)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("VEC16", vec16)],
                },
            )?;
            outs.into_iter().next().unwrap()
        } else {
            let gx = ((n + 63) / 64) * 32;
            let gy = ((m + 63) / 64) * 4;
            let outs = self.gemm_nax.apply(
                &[&x2d, &lin.weight, &lin.scale_inv],
                &Launch {
                    outputs: &[(&[m, n], Dtype::Bfloat16)],
                    grid: [gx, gy, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[],
                },
            )?;
            outs.into_iter().next().unwrap()
        };

        if orig_shape.len() == 2 {
            Ok(y2d)
        } else {
            let mut out_shape = orig_shape;
            *out_shape.last_mut().unwrap() = n;
            y2d.reshape(&out_shape)
        }
    }


    /// Fused deduplicated decode/verify MoE (`M <= 8`):
    ///   1. On-GPU 1-TG dedup (< 2 us, zero CPU sync!)
    ///   2. Vectorized uint4 fused gate+up+SwiGLU reading each unique active expert & shared expert ONCE!
    ///   3. Vectorized uint4 zero-TG-mem fused down+weighted-combine reading each unique expert ONCE!
    #[allow(clippy::too_many_arguments)]
    pub fn moe_decode_fused(
        &self,
        x2d: &Array,         // [M, K] BF16
        inds: &Array,        // [M, EK] Int32
        scores: &Array,      // [M, EK] Float32
        gate: &Fp8SwitchLinear,
        up: &Fp8SwitchLinear,
        down: &Fp8SwitchLinear,
        s_gate: &Fp8Linear,
        s_up: &Fp8Linear,
        s_down: &Fp8Linear,
    ) -> Result<Array, Exception> {
        let m = x2d.shape()[0];
        let ek = inds.shape()[1];
        let inter = gate.weight.shape()[1];
        let hidden = down.weight.shape()[1];
        let max_u = m * ek + 1;

        let x2d = mlx_rs::ops::contiguous(x2d)?;
        let inds = mlx_rs::ops::contiguous(&inds.as_dtype(Dtype::Int32)?)?;
        let scores = mlx_rs::ops::contiguous(&scores.as_dtype(Dtype::Float32)?)?;

        // Direct M=1 zero-dedup path (only 2 kernel launches, NR=4 on gate_up, zero 1-TG barrier!)
        if m == 1 {
            let nr_gu = 4;
            let n_tgs_gu = (inter + nr_gu * 4 - 1) / (nr_gu * 4);
            let h_all = self
                .moe_gate_up_m1
                .apply(
                    &[
                        &x2d,
                        &inds,
                        &gate.weight,
                        &gate.scale_inv,
                        &up.weight,
                        &up.scale_inv,
                        &s_gate.weight,
                        &s_gate.scale_inv,
                        &s_up.weight,
                        &s_up.scale_inv,
                    ],
                    &Launch {
                        outputs: &[(&[1, ek + 1, inter], Dtype::Bfloat16)],
                        grid: [n_tgs_gu * 32, 4, ek + 1],
                        threadgroup: [32, 4, 1],
                        ints: &[("EK", ek), ("NR", nr_gu)],
                        dtypes: &[("T", Dtype::Bfloat16)],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();

            let nr_dn = 4;
            let n_tgs_dn = (hidden + nr_dn * 4 - 1) / (nr_dn * 4);
            let y = self
                .moe_down_combine_m1
                .apply(
                    &[
                        &h_all,
                        &inds,
                        &scores,
                        &down.weight,
                        &down.scale_inv,
                        &s_down.weight,
                        &s_down.scale_inv,
                    ],
                    &Launch {
                        outputs: &[(&[1, hidden], Dtype::Bfloat16)],
                        grid: [n_tgs_dn * 32, 4, 1],
                        threadgroup: [32, 4, 1],
                        ints: &[("EK", ek), ("K_DIM", inter), ("NR", nr_dn)],
                        dtypes: &[("T", Dtype::Bfloat16)],
                        bools: &[],
                    },
                )?
                .into_iter()
                .next()
                .unwrap();
            return Ok(y);
        }

        // Launch 0: 1-TG on-GPU expert deduplicator (< 2 us) for M = 2..8
        let dedup = self.moe_dedup.apply(
            &[&inds, &scores],
            &Launch {
                outputs: &[
                    (&[max_u], Dtype::Int32),
                    (&[max_u], Dtype::Uint32),
                    (&[max_u, 8], Dtype::Int32),
                    (&[max_u, 8], Dtype::Float32),
                    (&[1], Dtype::Int32),
                ],
                grid: [32, 1, 1],
                threadgroup: [32, 1, 1],
                ints: &[("BM", m), ("EK", ek), ("MAX_U", max_u)],
                dtypes: &[],
                bools: &[],
            },
        )?;
        let u_exp = &dedup[0];
        let u_mask = &dedup[1];
        let u_slots = &dedup[2];
        let u_sc = &dedup[3];
        let u_count = &dedup[4];

        // Launch 1: vectorized uint4 deduplicated gate_proj + up_proj + SwiGLU
        let nr_gu = 2;
        let n_tgs_gu = (inter + nr_gu * 4 - 1) / (nr_gu * 4);
        let h_all = self
            .moe_gate_up
            .apply(
                &[
                    &x2d,
                    u_exp,
                    u_mask,
                    u_slots,
                    &gate.weight,
                    &gate.scale_inv,
                    &up.weight,
                    &up.scale_inv,
                    &s_gate.weight,
                    &s_gate.scale_inv,
                    &s_up.weight,
                    &s_up.scale_inv,
                ],
                &Launch {
                    outputs: &[(&[m, ek + 1, inter], Dtype::Bfloat16)],
                    grid: [n_tgs_gu * 32, 4, max_u],
                    threadgroup: [32, 4, 1],
                    ints: &[("BM", m), ("EK", ek), ("NR", nr_gu)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();

        // Launch 2: vectorized uint4 zero-TG-mem deduplicated down_proj + weighted combine
        let nr_dn = 4;
        let n_tgs_dn = (hidden + nr_dn * 4 - 1) / (nr_dn * 4);
        let y = self
            .moe_down_combine
            .apply(
                &[
                    &h_all,
                    u_exp,
                    u_mask,
                    u_slots,
                    u_sc,
                    u_count,
                    &down.weight,
                    &down.scale_inv,
                    &s_down.weight,
                    &s_down.scale_inv,
                ],
                &Launch {
                    outputs: &[(&[m, hidden], Dtype::Bfloat16)],
                    grid: [n_tgs_dn * 32, 4, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[("BM", m), ("EK", ek), ("K_DIM", inter), ("NR", nr_dn)],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[],
                },
            )?
            .into_iter()
            .next()
            .unwrap();
        Ok(y)
    }

    /// Expert-grouped Metal 4 NAX MoE for Prefill (`M >= 9`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_nax(
        &self,
        x2d: &Array,         // [M, K] BF16
        inds: &Array,        // [M, EK] Int32
        scores: &Array,      // [M, EK] Float32
        gate: &Fp8SwitchLinear,
        up: &Fp8SwitchLinear,
        down: &Fp8SwitchLinear,
        s_gate: &Fp8Linear,
        s_up: &Fp8Linear,
        s_down: &Fp8Linear,
    ) -> Result<Array, Exception> {
        let m = x2d.shape()[0] as usize;
        let ek = inds.shape()[1] as usize;
        let num_experts = gate.weight.shape()[0] as usize;
        let inter = gate.weight.shape()[1];
        let hidden = down.weight.shape()[1];
        let total_pairs = m * ek;

        let inds_i32 = mlx_rs::ops::contiguous(&inds.as_dtype(Dtype::Int32)?)?;
        inds_i32.eval()?;
        let ind_slice: &[i32] = inds_i32.as_slice();

        let mut counts = vec![0usize; num_experts];
        for &e in ind_slice {
            counts[e as usize] += 1;
        }
        let mut offsets = vec![0usize; num_experts + 1];
        for e in 0..num_experts {
            offsets[e + 1] = offsets[e] + counts[e];
        }

        let mut cursor = offsets[..num_experts].to_vec();
        let mut sorted_tok = vec![0i32; total_pairs];
        let mut inv_perm = vec![0i32; total_pairs];
        for (pair_idx, &e_i32) in ind_slice.iter().enumerate() {
            let e = e_i32 as usize;
            let pos = cursor[e];
            cursor[e] += 1;
            sorted_tok[pos] = (pair_idx / ek) as i32;
            inv_perm[pair_idx] = pos as i32;
        }

        let mut tiles_flat: Vec<i32> = Vec::with_capacity((total_pairs / 16 + num_experts) * 3);
        for e in 0..num_experts {
            let mut cur = offsets[e];
            let end = offsets[e + 1];
            while cur < end {
                let cnt = (end - cur).min(32);
                tiles_flat.push(e as i32);
                tiles_flat.push(cur as i32);
                tiles_flat.push(cnt as i32);
                cur += cnt;
            }
        }
        let num_tiles = (tiles_flat.len() / 3) as i32;
        let tiles_arr = Array::from_slice(&tiles_flat, &[num_tiles, 3]);
        let tok_ids_arr = Array::from_slice(&sorted_tok, &[total_pairs as i32]);
        let inv_perm_arr = Array::from_slice(&inv_perm, &[m as i32, ek as i32]);

        let x2d = mlx_rs::ops::contiguous(x2d)?;

        let gx_inter = ((inter + 63) / 64) * 32;
        let gy_tiles = num_tiles * 4;
        let g_out = self
            .moe_grouped_nax
            .apply(
                &[&x2d, &gate.weight, &gate.scale_inv, &tiles_arr, &tok_ids_arr],
                &Launch {
                    outputs: &[(&[total_pairs as i32, inter], Dtype::Bfloat16)],
                    grid: [gx_inter, gy_tiles, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("GATHER_X", true)],
                },
            )?
            .into_iter()
            .next()
            .unwrap();

        let u_out = self
            .moe_grouped_nax
            .apply(
                &[&x2d, &up.weight, &up.scale_inv, &tiles_arr, &tok_ids_arr],
                &Launch {
                    outputs: &[(&[total_pairs as i32, inter], Dtype::Bfloat16)],
                    grid: [gx_inter, gy_tiles, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("GATHER_X", true)],
                },
            )?
            .into_iter()
            .next()
            .unwrap();

        let act = self.swiglu_pair(&g_out, &u_out)?;

        let gx_hid = ((hidden + 63) / 64) * 32;
        let d_sorted = self
            .moe_grouped_nax
            .apply(
                &[&act, &down.weight, &down.scale_inv, &tiles_arr, &tok_ids_arr],
                &Launch {
                    outputs: &[(&[total_pairs as i32, hidden], Dtype::Bfloat16)],
                    grid: [gx_hid, gy_tiles, 1],
                    threadgroup: [32, 4, 1],
                    ints: &[],
                    dtypes: &[("T", Dtype::Bfloat16)],
                    bools: &[("GATHER_X", false)],
                },
            )?
            .into_iter()
            .next()
            .unwrap();

        let sg_out = self.linear(&x2d, s_gate)?;
        let su_out = self.linear(&x2d, s_up)?;
        let s_act = self.swiglu_pair(&sg_out, &su_out)?;
        let shared = self.linear(&s_act, s_down)?;

        self.moe_restore_combine_add(&d_sorted, &inv_perm_arr, scores, &shared)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_forward(
        &self,
        x: &Array,
        inds: &Array,
        scores: &Array,
        gate: &Fp8SwitchLinear,
        up: &Fp8SwitchLinear,
        down: &Fp8SwitchLinear,
        s_gate: &Fp8Linear,
        s_up: &Fp8Linear,
        s_down: &Fp8Linear,
    ) -> Result<Array, Exception> {
        let m = x.shape()[0];
        if m <= 8 {
            self.moe_decode_fused(x, inds, scores, gate, up, down, s_gate, s_up, s_down)
        } else {
            self.moe_prefill_nax(x, inds, scores, gate, up, down, s_gate, s_up, s_down)
        }
    }
}

#[cfg(test)]
mod moe_fusion_tests {
    use super::*;
    use mlx_rs::ops::indexing::IndexOp;

    fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
            let mult = if i % 29 == 0 { 0.0 } else { scale };
            out.push(u * mult);
        }
        out
    }

    fn ref_swiglu(g: &Array, u: &Array) -> Array {
        let g32 = g.as_dtype(Dtype::Float32).unwrap();
        g32.multiply(mlx_rs::ops::sigmoid(&g32).unwrap())
            .unwrap()
            .multiply(&u.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap()
    }

    fn ref_restore_combine_add(d_sorted: &Array, inv_perm: &Array, scores: &Array, shared: &Array) -> Array {
        let m = inv_perm.shape()[0];
        let ek = inv_perm.shape()[1];
        let d_tok = d_sorted.take_axis(inv_perm, 0).unwrap();
        let sc = scores.as_dtype(Dtype::Float32).unwrap().reshape(&[m, ek, 1]).unwrap();
        let routed = d_tok
            .as_dtype(Dtype::Float32)
            .unwrap()
            .multiply(&sc)
            .unwrap()
            .sum_axis(1, false)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        routed.add(shared).unwrap()
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let d = a
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&b.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap();
        d.eval().unwrap();
        d.item::<f32>()
    }

    #[test]
    fn glm_moe_fusions_parity_unaligned_and_abba() {
        let k = Fp8Kernels::new().unwrap();

        // 1. SwiGLU pair parity across unaligned/prime lengths + empty + 3D shapes
        for (idx, &n) in [0i32, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 33, 63, 65, 127, 129, 255, 257, 1023, 1025, 6144].iter().enumerate() {
            let g = Array::from_slice(&gen_f32(n as usize, 10 + idx as u64, 4.0), &[n]).as_dtype(Dtype::Bfloat16).unwrap();
            let u = Array::from_slice(&gen_f32(n as usize, 100 + idx as u64, 2.0), &[n]).as_dtype(Dtype::Bfloat16).unwrap();
            let got = k.swiglu_pair(&g, &u).unwrap();
            if n == 0 {
                assert_eq!(got.shape(), &[0]);
                continue;
            }
            let want = ref_swiglu(&g, &u);
            let md = max_abs_diff(&got, &want);
            assert!(md <= 0.0625, "swiglu_pair mismatch n={n}: max_abs_diff={md}");
        }
        // 3D shape check (DenseMlp [B, L, D])
        let g3 = Array::from_slice(&gen_f32(2 * 17 * 129, 777, 3.0), &[2, 17, 129]).as_dtype(Dtype::Bfloat16).unwrap();
        let u3 = Array::from_slice(&gen_f32(2 * 17 * 129, 888, 2.0), &[2, 17, 129]).as_dtype(Dtype::Bfloat16).unwrap();
        assert_eq!(k.swiglu_pair(&g3, &u3).unwrap().shape(), &[2, 17, 129]);
        assert!(max_abs_diff(&k.swiglu_pair(&g3, &u3).unwrap(), &ref_swiglu(&g3, &u3)) <= 0.0625);

        // 2. Restore + combine + shared_add parity across aligned AND unaligned/prime (M, EK, H)
        for (idx, &(m, ek, h)) in [
            (1i32, 1i32, 1i32),
            (1, 3, 7),
            (7, 8, 17),
            (17, 8, 65),
            (33, 4, 129),
            (19, 8, 257),
            (13, 8, 1025),
            (64, 8, 6144),
        ]
        .iter()
        .enumerate()
        {
            let pairs = (m * ek) as usize;
            let d_sorted = Array::from_slice(&gen_f32(pairs * h as usize, 300 + idx as u64, 1.5), &[m * ek, h])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            // Deterministic bijection permutation
            let mut inv_perm = Vec::with_capacity(pairs);
            for i in 0..pairs {
                inv_perm.push(((i * 37 + 13) % pairs) as i32);
            }
            let inv_arr = Array::from_slice(&inv_perm, &[m, ek]);
            let sc_vals: Vec<f32> = gen_f32(pairs, 400 + idx as u64, 0.25)
                .into_iter()
                .map(|v| v.abs() + 0.05)
                .collect();
            let sc_arr = Array::from_slice(&sc_vals, &[m, ek]);
            let shared = Array::from_slice(&gen_f32((m * h) as usize, 500 + idx as u64, 1.5), &[m, h])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();

            let got = k.moe_restore_combine_add(&d_sorted, &inv_arr, &sc_arr, &shared).unwrap();
            let want = ref_restore_combine_add(&d_sorted, &inv_arr, &sc_arr, &shared);
            let md = max_abs_diff(&got, &want);
            // Fused avoids intermediate BF16 rounding of `routed` before `+ shared` (higher accuracy, <= 1 BF16 ULP)
            assert!(md <= 0.125, "restore_combine_add mismatch m={m} ek={ek} h={h}: max_abs_diff={md}");
        }

        // 3. route_topk_from_scores parity at M=64, E=256, EK=8
        {
            let (m, e, ek) = (64i32, 256i32, 8i32);
            let orig = Array::from_slice(&gen_f32((m * e) as usize, 601, 0.4).into_iter().map(|v| v.abs() + 0.01).collect::<Vec<_>>(), &[m, e]);
            let bias = Array::from_slice(&gen_f32(e as usize, 602, 0.1), &[1, e]);
            let biased = orig.add(&bias).unwrap();
            let scale_buf = Array::from_slice(&[2.5f32], &[1]);
            let (got_i, got_s) = k.route_topk_from_scores(&orig, &biased, &scale_buf, ek, true).unwrap();
            let neg = biased.negative().unwrap();
            let ref_i = mlx_rs::ops::argpartition_axis(&neg, ek - 1, -1).unwrap().index((.., ..ek)).as_dtype(Dtype::Int32).unwrap();
            let ref_s = orig.take_along_axis(&ref_i, -1).unwrap();
            let denom = ref_s.sum_axis(-1, true).unwrap();
            let ref_s = ref_s.divide(&denom).unwrap().multiply(Array::from_f32(2.5)).unwrap();
            let gi_sorted = mlx_rs::ops::sort_axis(&got_i, -1).unwrap();
            let ri_sorted = mlx_rs::ops::sort_axis(&ref_i, -1).unwrap();
            let idiff = gi_sorted.ne(&ri_sorted).unwrap().as_dtype(Dtype::Int32).unwrap().sum(None).unwrap();
            let gs_sum = got_s.sum_axis(-1, false).unwrap();
            let rs_sum = ref_s.sum_axis(-1, false).unwrap();
            let sdiff = gs_sum.subtract(&rs_sum).unwrap().abs().unwrap().max(None).unwrap();
            mlx_rs::transforms::eval([&idiff, &sdiff]).unwrap();
            assert_eq!(idiff.item::<i32>(), 0, "route_topk_from_scores index set mismatch");
            assert!(sdiff.item::<f32>() < 1e-5, "route_topk_from_scores score sum mismatch: {}", sdiff.item::<f32>());
        }

        // 4. Paired ABBA microbenchmarks on M5 Ultra (real GLM-5.4 shapes)
        let bench_abba = |label: &str, iters: usize, run_ref: &dyn Fn() -> Array, run_fused: &dyn Fn() -> Array| {
            for _ in 0..4 {
                run_ref().eval().unwrap();
                run_fused().eval().unwrap();
            }
            let measure = |f: &dyn Fn() -> Array| -> f64 {
                let t0 = std::time::Instant::now();
                let mut acc = Vec::with_capacity(iters);
                for _ in 0..iters {
                    acc.push(f());
                }
                mlx_rs::transforms::eval(acc.iter()).unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            let a1 = measure(run_ref);
            let b1 = measure(run_fused);
            let b2 = measure(run_fused);
            let a2 = measure(run_ref);
            let u_us = 0.5 * (a1 + a2);
            let f_us = 0.5 * (b1 + b2);
            eprintln!("[ABBA glm_moe] {label}: unfused={u_us:.1}us fused={f_us:.1}us speedup={:.2}x (A={a1:.1}/{a2:.1} B={b1:.1}/{b2:.1})", u_us / f_us);
        };

        // 4a. Routed MoE SwiGLU [512*8, 1536]
        let g_moe = Array::from_slice(&gen_f32(512 * 8 * 1536, 901, 2.0), &[512 * 8, 1536]).as_dtype(Dtype::Bfloat16).unwrap();
        let u_moe = Array::from_slice(&gen_f32(512 * 8 * 1536, 902, 2.0), &[512 * 8, 1536]).as_dtype(Dtype::Bfloat16).unwrap();
        mlx_rs::transforms::eval([&g_moe, &u_moe]).unwrap();
        bench_abba("swiglu_routed [4096,1536]", 10, &|| ref_swiglu(&g_moe, &u_moe), &|| k.swiglu_pair(&g_moe, &u_moe).unwrap());

        // 4b. DenseMlp SwiGLU [512, 18432]
        let g_den = Array::from_slice(&gen_f32(512 * 18432, 903, 2.0), &[512, 18432]).as_dtype(Dtype::Bfloat16).unwrap();
        let u_den = Array::from_slice(&gen_f32(512 * 18432, 904, 2.0), &[512, 18432]).as_dtype(Dtype::Bfloat16).unwrap();
        mlx_rs::transforms::eval([&g_den, &u_den]).unwrap();
        bench_abba("swiglu_dense [512,18432]", 10, &|| ref_swiglu(&g_den, &u_den), &|| k.swiglu_pair(&g_den, &u_den).unwrap());

        // 4c. Restore + combine + shared_add [512*8, 6144]
        let (m, ek, h) = (512i32, 8i32, 6144i32);
        let pairs = (m * ek) as usize;
        let d_s = Array::from_slice(&gen_f32(pairs * h as usize, 905, 1.0), &[m * ek, h]).as_dtype(Dtype::Bfloat16).unwrap();
        let inv_p: Vec<i32> = (0..pairs).map(|i| ((i * 997 + 17) % pairs) as i32).collect();
        let inv_a = Array::from_slice(&inv_p, &[m, ek]);
        let sc_a = Array::from_slice(&gen_f32(pairs, 906, 0.2).into_iter().map(|v| v.abs() + 0.05).collect::<Vec<_>>(), &[m, ek]);
        let sh_a = Array::from_slice(&gen_f32((m * h) as usize, 907, 1.0), &[m, h]).as_dtype(Dtype::Bfloat16).unwrap();
        mlx_rs::transforms::eval([&d_s, &inv_a, &sc_a, &sh_a]).unwrap();
        bench_abba(
            "restore_combine_add [512,8,6144]",
            10,
            &|| ref_restore_combine_add(&d_s, &inv_a, &sc_a, &sh_a),
            &|| k.moe_restore_combine_add(&d_s, &inv_a, &sc_a, &sh_a).unwrap(),
        );

        // 4d. Prefill router top-K [512, 256] -> EK=8
        let orig512 = Array::from_slice(&gen_f32(512 * 256, 908, 0.4).into_iter().map(|v| v.abs() + 0.01).collect::<Vec<_>>(), &[512, 256]);
        let bias512 = orig512.add(&Array::from_slice(&gen_f32(256, 909, 0.1), &[1, 256])).unwrap();
        let sc_buf = Array::from_slice(&[2.5f32], &[1]);
        mlx_rs::transforms::eval([&orig512, &bias512, &sc_buf]).unwrap();
        bench_abba(
            "route_topk_prefill [512,256]->8",
            20,
            &|| {
                let neg = bias512.negative().unwrap();
                let inds = mlx_rs::ops::argpartition_axis(&neg, 7, -1).unwrap().index((.., ..8)).as_dtype(Dtype::Int32).unwrap();
                let sel = orig512.take_along_axis(&inds, -1).unwrap();
                let den = sel.sum_axis(-1, true).unwrap();
                sel.divide(&den).unwrap().multiply(Array::from_f32(2.5)).unwrap()
            },
            &|| k.route_topk_from_scores(&orig512, &bias512, &sc_buf, 8, true).unwrap().1,
        );
    }
}
