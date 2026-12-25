//! Keyed Gumbel noise in one launch: row r, column c (absolute, `lo + c`) gets -log(-log(u)) with u from a
//! splitmix64 mix of the row's key and the column, so any rank computes the same value for a column whatever part
//! of the vocabulary it holds, and the drafter and the verify agree. MLX's `random.gumbel` made a whole-vocabulary
//! row a key and position (24 rows a group round: ~0.72 ms against ~0.26 for one launch of a quarter's columns,
//! ms002) and each rank kept a quarter. `DSV41_NOISE=mlx` keeps that path.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const SOURCE: &str = r#"
    uint c = thread_position_in_grid.x;
    uint r = thread_position_in_grid.y;
    if (c >= uint(C)) return;
    if (keys[3 * r + 2] == 0u) { out[r * uint(C) + c] = 0.0f; return; }
    ulong key = (ulong(keys[3 * r + 1]) << 32) | ulong(keys[3 * r]);
    ulong z = key ^ (ulong(uint(LO) + c) * 0xD1B54A32D192ED03UL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    z = z ^ (z >> 31);
    // 23 bits: (b + 0.5) / 2^23 stays below 1 in float32 (24 bits rounded the largest up to 1: an infinite value)
    float u = (float(uint(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
    out[r * uint(C) + c] = -metal::precise::log(-metal::precise::log(u));
"#;

thread_local! {
    // MLX's kernel handle is not Send: one a thread (a rank's model runs on one)
    static KERNEL: std::cell::OnceCell<Result<MetalKernel, String>> = const { std::cell::OnceCell::new() };
}

/// Whether the one-launch noise is on (`DSV41_NOISE=mlx`: MLX's generator, a row a key; the server's `noise_fused`
/// switch changes it on every rank at one op boundary).
pub fn fused() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match FUSED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_NOISE").map(|v| v != "mlx").unwrap_or(true);
            FUSED.store(on as u8, Relaxed);
            on
        }
    }
}

static FUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn set_fused(on: bool) {
    FUSED.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Noise [rows, cols] for columns `lo..lo + cols`: row r keyed by `keys[r]`, zeros where it is None (a greedy row).
pub fn rows(keys: &[Option<u64>], lo: i32, cols: i32) -> Result<Array, Exception> {
    let n = keys.len() as i32;
    let mut k = Vec::with_capacity(keys.len() * 3);
    for key in keys {
        let v = key.unwrap_or(0);
        k.extend_from_slice(&[v as u32, (v >> 32) as u32, key.is_some() as u32]);
    }
    let ka = Array::from_slice(&k, &[n, 3]);
    let out = KERNEL.with(|k| {
        let k = k.get_or_init(|| MetalKernel::new("dsv41_keyed_gumbel", &["keys"], &["out"], SOURCE, "").map_err(|e| e.what().to_string()));
        match k {
            Ok(k) => k.apply(
                &[&ka],
                &Launch { outputs: &[(&[n, cols], Dtype::Float32)], grid: [cols, n, 1], threadgroup: [256, 1, 1], ints: &[("LO", lo), ("C", cols)], dtypes: &[], bools: &[] },
            ),
            Err(e) => Err(Exception::custom(e.clone())),
        }
    })?;
    out.into_iter().next().ok_or_else(|| Exception::custom("the noise kernel made no output"))
}
