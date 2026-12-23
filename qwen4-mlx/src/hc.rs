//! 4-branch Gated Residual / Hyper-Connections for Qwen4 (`qwen4_moe`).
//!
//! Qwen4 maintains `hc_count` (4) parallel residual streams packed along the last
//! dimension (`[B, L, hc_count * hidden_size]`).
//!
//! Each sub-block (`attn_hyper_connection`, `mlp_hyper_connection`) uses a
//! [`GatedResidual`] module with `use_combine = true`:
//! 1. Normalize each stream independently via grouped RMSNorm (`hc_norm`,
//!    `group_size = hidden_size`).
//! 2. Compute dynamic per-stream mixing weights through a low-rank bottleneck
//!    (`hc_count * hidden_size -> hc_lowrank -> hc_count * hidden_size`):
//!    `w = sigmoid(W_up(silu(W_down(h_norm) / hc_count)))`.
//! 3. Merge the normalized streams into a single `[B, L, hidden_size]` block input:
//!    `mixed = mean_s(w_s * h_norm_s)`.
//! 4. Compute per-stream injection weights:
//!    `inject = 2 * sigmoid(W_inject(h_norm) / hc_count)`.
//! 5. After the sub-block runs, inject its `[B, L, hidden_size]` output back into all
//!    `hc_count` streams:
//!    `h_out = h_in + flatten(block_out[..., None, :] * inject[..., None])`.
//!
//! After the final decoder layer, `hyper_connection_mixer` (`use_combine = false`)
//! performs steps 1–3 to collapse the 4 streams back to `[B, L, hidden_size]` for
//! `lm_head` (replacing a conventional final RMSNorm).

use mlx_rs::{
    array,
    builder::Builder,
    error::Exception,
    macros::ModuleParameters,
    module::Module,
    nn,
    ops::{
        indexing::{IndexOp, NewAxis},
        tile,
    },
    quantization::MaybeQuantized,
    Array,
};

use crate::config::Qwen4TextConfig;
use crate::norm::Qwen4RmsNorm;

/// Expand a single-stream embedding tensor `[B, L, hidden_size]` into `hc_count`
/// parallel hyper-connection streams `[B, L, hc_count * hidden_size]` by tiling
/// along the last axis.
pub fn expand_streams(x: &Array, hc_count: i32) -> Result<Array, Exception> {
    let ndim = x.ndim();
    if ndim == 0 {
        return Err(Exception::custom("expand_streams expects at least 1D tensor"));
    }
    let mut reps = vec![1i32; ndim];
    reps[ndim - 1] = hc_count;
    tile(x, &reps)
}

/// Inject a sub-block output `[B, L, hidden_size]` back into all `hc_count` streams
/// of `hyper_input` `[B, L, hc_count * hidden_size]` weighted by `injection_weights`
/// `[B, L, hc_count]`.
#[allow(non_snake_case)]
pub fn inject_residual(
    hyper_input: &Array,
    block_output: &Array,
    injection_weights: &Array,
) -> Result<Array, Exception> {
    let shape = block_output.shape();
    let B = shape[0];
    let L = shape[1];
    let D = shape[2];
    let hc = injection_weights.shape()[2];
    let dtype = hyper_input.dtype();

    if B * L > 0
        && block_output.dtype() == dtype
        && injection_weights.dtype() == dtype
        && matches!(
            dtype,
            mlx_rs::Dtype::Bfloat16 | mlx_rs::Dtype::Float16 | mlx_rs::Dtype::Float32
        )
    {
        let tg_x = D.min(256).max(1);
        let grid_x = ((D + tg_x - 1) / tg_x) * tg_x;
        let kernels = crate::fastk::Qwen4Kernels::get();
        let outs = kernels.hc_inject_residual.apply(
            &[hyper_input, block_output, injection_weights],
            &crate::fastk::Launch {
                outputs: &[(&[B, L, hc * D], dtype)],
                grid: [grid_x, B * L, 1],
                threadgroup: [tg_x, 1, 1],
                ints: &[("HC", hc), ("D", D)],
                dtypes: &[("T", dtype)],
                bools: &[],
            },
        )?;
        return Ok(outs.into_iter().next().unwrap());
    }

    let out_4d = block_output.index((.., .., NewAxis, ..)); // [B, L, 1, D]
    let w_4d = injection_weights.index((.., .., .., NewAxis)); // [B, L, hc, 1]
    let injection = out_4d.multiply(&w_4d)?.reshape(&[B, L, hc * D])?;
    hyper_input.add(&injection)
}

/// Gated Residual / Hyper-Connection module (`Qwen4MoeTextGatedResidual`).
///
/// Used in three roles in Qwen4:
/// - `layers.{i}.attn_hyper_connection` (`use_combine = true`)
/// - `layers.{i}.mlp_hyper_connection` (`use_combine = true`)
/// - `hyper_connection_mixer` (`use_combine = false`, final stream collapse before `lm_head`)
///
/// Supports both separate `block_inject_weight` (native HF and `mlx-community`
/// checkpoint layout) and fused `input_mix_weight_down` of output width
/// `hc_lowrank + hc_count` (when `block_inject_weight` is `None` and `use_combine` is `true`).
#[derive(Debug, Clone, ModuleParameters)]
pub struct GatedResidual {
    pub hc_count: i32,
    pub hidden_size: i32,
    pub hc_lowrank: i32,
    pub use_combine: bool,

    #[param]
    pub hc_norm: Qwen4RmsNorm,
    #[param]
    pub input_mix_weight_down: MaybeQuantized<nn::Linear>,
    #[param]
    pub input_mix_weight_up: MaybeQuantized<nn::Linear>,
    #[param]
    pub block_inject_weight: Option<MaybeQuantized<nn::Linear>>,
}

impl GatedResidual {
    /// Create a randomly initialized `GatedResidual` from text config (for tests or scratch init).
    pub fn new(config: &Qwen4TextConfig, use_combine: bool) -> Result<Self, Exception> {
        let hc_count = config.hc_count;
        let hidden_size = config.hidden_size;
        let hc_lowrank = config.hc_lowrank;
        let hc_dim = hc_count * hidden_size;

        let hc_norm = Qwen4RmsNorm::new(hc_dim, Some(hidden_size), config.rms_norm_eps)?;
        let input_mix_weight_down = nn::LinearBuilder::new(hc_dim, hc_lowrank)
            .bias(false)
            .build()?;
        let input_mix_weight_up = nn::LinearBuilder::new(hc_lowrank, hc_dim)
            .bias(false)
            .build()?;
        let block_inject_weight = if use_combine {
            Some(MaybeQuantized::Original(
                nn::LinearBuilder::new(hc_dim, hc_count)
                    .bias(false)
                    .build()?,
            ))
        } else {
            None
        };

        Ok(Self {
            hc_count,
            hidden_size,
            hc_lowrank,
            use_combine,
            hc_norm,
            input_mix_weight_down: MaybeQuantized::Original(input_mix_weight_down),
            input_mix_weight_up: MaybeQuantized::Original(input_mix_weight_up),
            block_inject_weight,
        })
    }

    /// Mix `hc_count` streams into a single `[B, L, hidden_size]` block input AND
    /// compute per-stream residual injection weights `[B, L, hc_count]`.
    ///
    /// Used by `attn_hyper_connection` and `mlp_hyper_connection` (`use_combine = true`).
    #[allow(non_snake_case)]
    pub fn forward_branch(&mut self, hyper_input: &Array) -> Result<(Array, Array), Exception> {
        if !self.use_combine {
            return Err(Exception::custom(
                "forward_branch called on GatedResidual with use_combine=false; use forward_mix instead",
            ));
        }
        let (mixed, inject) = self.forward_inner(hyper_input)?;
        let inject = inject.ok_or_else(|| {
            Exception::custom("GatedResidual with use_combine=true produced no injection weights")
        })?;
        Ok((mixed, inject))
    }

    /// Collapse `hc_count` streams into a single `[B, L, hidden_size]` representation.
    ///
    /// Used by the model's final `hyper_connection_mixer` (`use_combine = false`).
    pub fn forward_mix(&mut self, hyper_input: &Array) -> Result<Array, Exception> {
        let (mixed, _) = self.forward_inner(hyper_input)?;
        Ok(mixed)
    }

    #[allow(non_snake_case)]
    fn forward_inner(&mut self, hyper_input: &Array) -> Result<(Array, Option<Array>), Exception> {
        let shape = hyper_input.shape();
        if shape.len() != 3 {
            return Err(Exception::custom(format!(
                "GatedResidual expects 3D input [B, L, hc_count * hidden_size], got shape {shape:?}"
            )));
        }
        let B = shape[0];
        let L = shape[1];
        let expected_dim = self.hc_count * self.hidden_size;
        if shape[2] != expected_dim {
            return Err(Exception::custom(format!(
                "Expected {expected_dim} hyper-connection features, got {}",
                shape[2]
            )));
        }

        // 1. Per-stream grouped RMSNorm
        let normed = self.hc_norm.forward(hyper_input)?; // [B, L, hc * D]
        let dtype = normed.dtype();
        let can_metal = B * L > 0
            && matches!(
                dtype,
                mlx_rs::Dtype::Bfloat16 | mlx_rs::Dtype::Float16 | mlx_rs::Dtype::Float32
            );

        // 2. Low-rank bottleneck for dynamic stream mixing weights (+ fused inject when combined)
        let down_out = self.input_mix_weight_down.forward(&normed)?;
        let (mix_hidden, fused_inject_w) =
            if self.use_combine && self.block_inject_weight.is_none() {
                if can_metal && down_out.dtype() == dtype {
                    let total_w = self.hc_lowrank + self.hc_count;
                    let tg_x = total_w.min(256).max(1);
                    let grid_x = ((total_w + tg_x - 1) / tg_x) * tg_x;
                    let kernels = crate::fastk::Qwen4Kernels::get();
                    let outs = kernels.hc_silu_inject.apply(
                        &[&down_out],
                        &crate::fastk::Launch {
                            outputs: &[
                                (&[B, L, self.hc_lowrank], dtype),
                                (&[B, L, self.hc_count], dtype),
                            ],
                            grid: [grid_x, B * L, 1],
                            threadgroup: [tg_x, 1, 1],
                            ints: &[("LOWRANK", self.hc_lowrank), ("HC", self.hc_count)],
                            dtypes: &[("T", dtype)],
                            bools: &[],
                        },
                    )?;
                    let mut it = outs.into_iter();
                    (it.next().unwrap(), Some(it.next().unwrap()))
                } else {
                    let inv_hc = array!(1.0f32 / self.hc_count as f32).as_dtype(dtype)?;
                    let mix = down_out.index((.., .., ..self.hc_lowrank));
                    let inj_raw = down_out.index((.., .., self.hc_lowrank..));
                    let two = array!(2.0f32).as_dtype(inj_raw.dtype())?;
                    let inv_hc_inj =
                        array!(1.0f32 / self.hc_count as f32).as_dtype(inj_raw.dtype())?;
                    let inj = nn::sigmoid(inj_raw.multiply(&inv_hc_inj)?)?.multiply(&two)?;
                    (nn::silu(mix.multiply(&inv_hc)?)?, Some(inj))
                }
            } else {
                let inv_hc = array!(1.0f32 / self.hc_count as f32).as_dtype(dtype)?;
                (nn::silu(down_out.multiply(&inv_hc)?)?, None)
            };

        let up_out = self.input_mix_weight_up.forward(&mix_hidden)?; // [B, L, hc * D]

        // 3. Fused sigmoid + weighted mean-pool across hc_count streams
        let mixed_input = if can_metal && up_out.dtype() == dtype {
            let tg_x = self.hidden_size.min(256).max(1);
            let grid_x = ((self.hidden_size + tg_x - 1) / tg_x) * tg_x;
            let kernels = crate::fastk::Qwen4Kernels::get();
            let outs = kernels.hc_sigmoid_mean.apply(
                &[&up_out, &normed],
                &crate::fastk::Launch {
                    outputs: &[(&[B, L, self.hidden_size], dtype)],
                    grid: [grid_x, B * L, 1],
                    threadgroup: [tg_x, 1, 1],
                    ints: &[("HC", self.hc_count), ("D", self.hidden_size)],
                    dtypes: &[("T", dtype)],
                    bools: &[],
                },
            )?;
            outs.into_iter().next().unwrap()
        } else {
            let mix_weights = nn::sigmoid(up_out)?;
            let mix_4d = mix_weights.reshape(&[B, L, self.hc_count, self.hidden_size])?;
            let normed_4d = normed.reshape(&[B, L, self.hc_count, self.hidden_size])?;
            mix_4d.multiply(&normed_4d)?.mean_axes(&[-2], false)?
        };

        if !self.use_combine {
            return Ok((mixed_input, None));
        }

        // 4. Per-stream injection weights: 2 * sigmoid(block_inject_weight(normed) / hc_count)
        let injection_weights = match fused_inject_w {
            Some(inj) => inj,
            None => {
                let inject_raw = self
                    .block_inject_weight
                    .as_mut()
                    .ok_or_else(|| {
                        Exception::custom("Missing block_inject_weight in GatedResidual")
                    })?
                    .forward(&normed)?;
                let two = array!(2.0f32).as_dtype(inject_raw.dtype())?;
                let inv_hc_inj =
                    array!(1.0f32 / self.hc_count as f32).as_dtype(inject_raw.dtype())?;
                nn::sigmoid(inject_raw.multiply(&inv_hc_inj)?)?.multiply(&two)?
            }
        };

        Ok((mixed_input, Some(injection_weights)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::{module::Param, ops::concatenate_axis};

    fn tiny_hc_config() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": 16,
                "hc_count": 4,
                "hc_lowrank": 2,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "indexer_n_heads": 1,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 4,
                "indexer_budget": 4,
                "indexer_compress_ratio": 4,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 4,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn expand_streams_tiles_last_axis() {
        let _lock = crate::test_mlx_lock();
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 1, 4]);
        let h = expand_streams(&x, 4).unwrap();
        assert_eq!(h.shape(), &[1, 1, 16]);
        let vals: Vec<f32> = h.as_slice::<f32>().to_vec();
        assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0].repeat(4));
    }

    #[test]
    fn zero_weights_match_analytical_formula() {
        let _lock = crate::test_mlx_lock();
        // With all linear weights = 0 and hc_norm weight = 1 (raw 0 + 1):
        // - input_mix_weight_down(normed) = 0 -> silu(0) = 0 -> up(0) = 0 -> sigmoid(0) = 0.5
        // - mixed_input = 0.5 * mean_s(normed_s)
        // - block_inject_weight(normed) = 0 -> 2 * sigmoid(0) = 1.0
        // - inject_residual(h, block_out, 1.0) = h + tile(block_out, 4)
        let cfg = tiny_hc_config();
        let mut hc = GatedResidual {
            hc_count: 4,
            hidden_size: 4,
            hc_lowrank: 2,
            use_combine: true,
            hc_norm: Qwen4RmsNorm::new(16, Some(4), 0.0).unwrap(),
            input_mix_weight_down: MaybeQuantized::Original(nn::Linear {
                weight: Param::new(Array::zeros::<f32>(&[2, 16]).unwrap()),
                bias: Param::new(None),
            }),
            input_mix_weight_up: MaybeQuantized::Original(nn::Linear {
                weight: Param::new(Array::zeros::<f32>(&[16, 2]).unwrap()),
                bias: Param::new(None),
            }),
            block_inject_weight: Some(MaybeQuantized::Original(nn::Linear {
                weight: Param::new(Array::zeros::<f32>(&[4, 16]).unwrap()),
                bias: Param::new(None),
            })),
        };
        let _ = cfg;

        // Constant vector [2, 2, 2, 2] per stream -> rms = 2 -> normed = [1, 1, 1, 1] per stream
        let h = Array::from_slice(&[2.0f32; 16], &[1, 1, 16]);
        let (mixed, inject_w) = hc.forward_branch(&h).unwrap();
        assert_eq!(mixed.shape(), &[1, 1, 4]);
        assert_eq!(inject_w.shape(), &[1, 1, 4]);

        for v in mixed.as_slice::<f32>() {
            assert!((v - 0.5).abs() < 1e-5, "expected 0.5, got {v}");
        }
        for w in inject_w.as_slice::<f32>() {
            assert!((w - 1.0).abs() < 1e-5, "expected 1.0, got {w}");
        }

        let block_out = Array::from_slice(&[10.0f32, 20.0, 30.0, 40.0], &[1, 1, 4]);
        let updated = inject_residual(&h, &block_out, &inject_w).unwrap();
        assert_eq!(updated.shape(), &[1, 1, 16]);
        let expected = vec![12.0f32, 22.0, 32.0, 42.0].repeat(4);
        for (a, b) in updated.as_slice::<f32>().iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn fused_and_separate_inject_match_exactly() {
        let _lock = crate::test_mlx_lock();
        let cfg = tiny_hc_config();
        let mut sep = GatedResidual::new(&cfg, true).unwrap();
        let w_down = match &sep.input_mix_weight_down {
            MaybeQuantized::Original(l) => l.weight.as_ref().clone(),
            _ => unreachable!(),
        };
        let w_inj = match sep.block_inject_weight.as_ref().unwrap() {
            MaybeQuantized::Original(l) => l.weight.as_ref().clone(),
            _ => unreachable!(),
        };
        let w_fused = concatenate_axis(&[&w_down, &w_inj], 0).unwrap();

        let mut fused = GatedResidual {
            hc_count: sep.hc_count,
            hidden_size: sep.hidden_size,
            hc_lowrank: sep.hc_lowrank,
            use_combine: true,
            hc_norm: sep.hc_norm.clone(),
            input_mix_weight_down: MaybeQuantized::Original(nn::Linear {
                weight: Param::new(w_fused),
                bias: Param::new(None),
            }),
            input_mix_weight_up: sep.input_mix_weight_up.clone(),
            block_inject_weight: None,
        };

        let x = mlx_rs::random::normal::<f32>(&[2, 3, 16], None, None, None).unwrap();
        let (m1, i1) = sep.forward_branch(&x).unwrap();
        let (m2, i2) = fused.forward_branch(&x).unwrap();

        let dm = m1.subtract(&m2).unwrap().abs().unwrap().max(None).unwrap().item::<f32>();
        let di = i1.subtract(&i2).unwrap().abs().unwrap().max(None).unwrap().item::<f32>();
        assert!(dm < 1e-5, "mixed mismatch: {dm}");
        assert!(di < 1e-5, "inject mismatch: {di}");
    }

    #[test]
    fn mixer_collapses_streams() {
        let _lock = crate::test_mlx_lock();
        let cfg = tiny_hc_config();
        let mut mixer = GatedResidual::new(&cfg, false).unwrap();
        let x = mlx_rs::random::normal::<f32>(&[2, 5, 16], None, None, None).unwrap();
        let out = mixer.forward_mix(&x).unwrap();
        assert_eq!(out.shape(), &[2, 5, 4]);
    }
}
