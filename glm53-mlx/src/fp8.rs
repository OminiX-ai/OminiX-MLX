//! Native FP8 E4M3 [128, 128] block-scaled linear, router, & MoE Metal 4 kernels (v2 uint4 + dedup).

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const FP8_COMMON_HDR: &str = include_str!("kernels/fp8_common.metal");
const FP8_NAX_HDR: &str = include_str!("kernels/fp8_nax_header.metal");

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
                include_str!("kernels/fp8_qmv.metal"),
                FP8_COMMON_HDR,
            )?,
            gemm_nax: MetalKernel::new(
                "glm53_fp8_gemm_nax",
                &["x", "w", "s"],
                &["y"],
                include_str!("kernels/fp8_gemm_nax.metal"),
                FP8_NAX_HDR,
            )?,
            moe_route_proj: MetalKernel::new(
                "glm53_moe_route_proj",
                &["x", "w", "bias"],
                &["orig", "biased"],
                include_str!("kernels/moe_route_proj.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_route_topk: MetalKernel::new(
                "glm53_moe_route_topk",
                &["orig", "biased", "scale_buf"],
                &["inds", "scores"],
                include_str!("kernels/moe_route_topk.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_dedup: MetalKernel::new(
                "glm53_moe_dedup",
                &["inds", "scores"],
                &["u_exp", "u_mask", "u_slots", "u_sc", "u_count"],
                include_str!("kernels/moe_dedup.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_gate_up_m1: MetalKernel::new(
                "glm53_fp8_moe_gate_up_m1",
                &["x", "inds", "wg", "sg", "wu", "su", "wsg", "ssg", "wsu", "ssu"],
                &["out"],
                include_str!("kernels/fp8_moe_gate_up_m1.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_down_combine_m1: MetalKernel::new(
                "glm53_fp8_moe_down_combine_m1",
                &["h", "inds", "scores", "wd", "sd", "wsd", "ssd"],
                &["y"],
                include_str!("kernels/fp8_moe_down_combine_m1.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_gate_up: MetalKernel::new(
                "glm53_fp8_moe_gate_up_v2",
                &["x", "u_exp", "u_mask", "u_slots", "wg", "sg", "wu", "su", "wsg", "ssg", "wsu", "ssu"],
                &["out"],
                include_str!("kernels/fp8_moe_gate_up.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_down_combine: MetalKernel::new(
                "glm53_fp8_moe_down_combine_v2",
                &["h", "u_exp", "u_mask", "u_slots", "u_sc", "u_count", "wd", "sd", "wsd", "ssd"],
                &["y"],
                include_str!("kernels/fp8_moe_down_combine.metal"),
                FP8_COMMON_HDR,
            )?,
            moe_grouped_nax: MetalKernel::new(
                "glm53_fp8_moe_grouped_nax",
                &["x", "w", "s", "tiles", "tok_ids"],
                &["y"],
                include_str!("kernels/fp8_moe_grouped_nax.metal"),
                FP8_NAX_HDR,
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

        let g_f32 = g_out.as_dtype(Dtype::Float32)?;
        let u_f32 = u_out.as_dtype(Dtype::Float32)?;
        let silu_g = g_f32.multiply(mlx_rs::ops::sigmoid(&g_f32)?)?;
        let act = silu_g.multiply(&u_f32)?.as_dtype(Dtype::Bfloat16)?;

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

        let d_tok = d_sorted.take_axis(&inv_perm_arr, 0)?;
        let sc_exp = scores.as_dtype(Dtype::Float32)?.reshape(&[m as i32, ek as i32, 1])?;
        let routed = d_tok
            .as_dtype(Dtype::Float32)?
            .multiply(&sc_exp)?
            .sum_axis(1, false)?
            .as_dtype(Dtype::Bfloat16)?;

        let sg_out = self.linear(&x2d, s_gate)?;
        let su_out = self.linear(&x2d, s_up)?;
        let sg_f32 = sg_out.as_dtype(Dtype::Float32)?;
        let s_act = sg_f32
            .multiply(mlx_rs::ops::sigmoid(&sg_f32)?)?
            .multiply(&su_out.as_dtype(Dtype::Float32)?)?
            .as_dtype(Dtype::Bfloat16)?;
        let shared = self.linear(&s_act, s_down)?;

        routed.add(&shared)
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
