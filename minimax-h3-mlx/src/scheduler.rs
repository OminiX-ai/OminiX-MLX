//! Rectified-flow Euler and RES-multistep schedulers matching MiniMax-H3 upstream & ComfyUI.

use mlx_rs::{error::Exception, Array, Dtype};

/// `linspace(1, 0, n)` in float32, bit-identical to `torch.linspace`.
fn linspace_1_to_0(n: usize) -> Vec<f32> {
    let start = 1.0f64;
    let end = 0.0f64;
    let step = ((end - start) as f32 / ((n - 1) as f32)) as f64;
    let half = n / 2;
    let mut out = vec![0.0f32; n];
    for i in 0..half {
        out[i] = (start + step * (i as f64)) as f32;
    }
    for i in half..n {
        out[i] = (end - step * ((n - 1 - i) as f64)) as f32;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleKind {
    /// Diffusers / PipeNetwork schedule: `linspace(1, 0, steps)` shifted, `steps - 1` model calls.
    DiffusersEuler,
    /// ComfyUI / mlx-h3 `simple` schedule: `floor(i * 1000 / steps)` shifted + terminal `0.0`, `steps` model calls.
    SimpleEuler,
    /// `Lakonik/pi-H3 1.5` FlowEulerODE schedule: `max_raw_t=1.0`, `final_step_size_scale=0.5` + terminal `0.0`.
    PiFlowEuler,
}

#[derive(Debug, Clone)]
pub struct MiniMaxH3Scheduler {
    pub shift: f32,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl MiniMaxH3Scheduler {
    pub fn new(shift: f32, num_steps: usize, kind: ScheduleKind) -> Self {
        let sigmas = match kind {
            ScheduleKind::DiffusersEuler => {
                let base = linspace_1_to_0(num_steps);
                let mut vals: Vec<f32> = Vec::with_capacity(num_steps);
                for b in base {
                    let s = (shift * b) / (1.0f32 + (shift - 1.0f32) * b);
                    if vals.last().copied() != Some(s) {
                        vals.push(s);
                    }
                }
                vals
            }
            ScheduleKind::SimpleEuler => {
                let mut vals = Vec::with_capacity(num_steps + 1);
                for i in 0..num_steps {
                    let b = ((1000 - (i * 1000 / num_steps)) as f32) / 1000.0f32;
                    let s = (shift * b) / (1.0f32 + (shift - 1.0f32) * b);
                    vals.push(s);
                }
                vals.push(0.0f32);
                vals
            }
            ScheduleKind::PiFlowEuler => {
                // Exact LakonLab FlowEulerODEScheduler(max_raw_t=1.0, min_raw_t=0.0, final_step_size_scale=0.5)
                let max_raw_t = 1.0f64;
                let final_scale = 0.5f64;
                let end_raw = max_raw_t * final_scale / ((num_steps as f64) - 1.0 + final_scale);
                let mut vals = Vec::with_capacity(num_steps + 1);
                for i in 0..num_steps {
                    let b = if num_steps <= 1 {
                        max_raw_t as f32
                    } else {
                        let frac = (i as f64) / ((num_steps - 1) as f64);
                        (max_raw_t + (end_raw - max_raw_t) * frac) as f32
                    };
                    let s = (shift * b) / (1.0f32 + (shift - 1.0f32) * b);
                    vals.push(s);
                }
                vals.push(0.0f32);
                vals
            }
        };
        let timesteps: Vec<f32> = sigmas[..sigmas.len() - 1].iter().map(|&s| 1.0f32 - s).collect();
        Self { shift, sigmas, timesteps }
    }

    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// One rectified-flow Euler step (`eta = 0`) in float32 matching reference rounding.
    pub fn step_euler(
        &self,
        step_idx: usize,
        model_output: &Array,
        sample: &Array,
    ) -> Result<Array, Exception> {
        let timestep = self.timesteps[step_idx];
        let sigma_from_t = 1.0f32 - timestep;
        let sigma = self.sigmas[step_idx];
        let sigma_next = self.sigmas[step_idx + 1];
        let ratio = sigma_next / sigma;
        let one_minus_ratio = 1.0f32 - ratio;

        let x = sample.as_dtype(Dtype::Float32)?;
        let v = model_output.as_dtype(Dtype::Float32)?;
        let denoised = x.add(&v.multiply(Array::from_f32(sigma_from_t))?)?;
        let next = x
            .multiply(Array::from_f32(ratio))?
            .add(&denoised.multiply(Array::from_f32(one_minus_ratio))?)?;
        next.as_dtype(sample.dtype())
    }
}
