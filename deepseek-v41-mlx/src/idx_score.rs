//! DeepSeek-V4.1 Sparse Indexer scorer backed by shared `ominix_ops::idx_score::SparseIdxScore`.

use mlx_rs::{error::Exception, Array};

pub use ominix_ops::idx_score::IDX_MAX_TILE_ROWS as MAX_ROWS;

/// Runtime cap for k4 decode index scoring & top-k (`DSV41_K4_MAX_ROWS`, e21 default 16).
pub static K4_MAX_ROWS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn max_rows() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    match K4_MAX_ROWS.load(Relaxed) {
        0 => {
            let v = std::env::var("DSV41_K4_MAX_ROWS")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(16)
                .clamp(1, MAX_ROWS);
            K4_MAX_ROWS.store(v, Relaxed);
            v
        }
        v => v.clamp(1, MAX_ROWS),
    }
}

/// Multi-row TG-shared NAX indexer scoring (`DSV41_IDX_SHARED=0|1`, default 0).
pub static IDX_SHARED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn idx_shared() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match IDX_SHARED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_IDX_SHARED")
                .map(|v| v != "0")
                .unwrap_or(false);
            IDX_SHARED.store(on as u8, Relaxed);
            on
        }
    }
}

pub struct IdxScore(ominix_ops::idx_score::SparseIdxScore);

impl IdxScore {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self(ominix_ops::idx_score::SparseIdxScore::new()?))
    }

    pub fn scores_gather(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
        ratio: i32,
        cand: &Array,
    ) -> Result<Option<Array>, Exception> {
        self.0
            .scores_gather(q, w, keys, p0, ratio, cand, max_rows())
    }

    pub fn scores(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
        ratio: i32,
    ) -> Result<Option<Array>, Exception> {
        self.0
            .scores(q, w, keys, p0, ratio, max_rows(), idx_shared())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;
    use ominix_ops::idx_score::{IDX_CHANNELS as CHANNELS, IDX_HEADS as HEADS};

    #[test]
    fn idx_shared_matches_baseline_exact() {
        let idx = IdxScore::new().unwrap();
        let nkeys = 1024i32;
        let mut s = 0xDEAD_BEEF_4242_1337u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let kv: Vec<f32> = (0..(nkeys * CHANNELS) as usize)
            .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
            .collect();
        let keys = Array::from_slice(&kv, &[nkeys, CHANNELS])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        keys.eval().unwrap();
        for rows in [2i32, 3, 4, 5, 6, 9] {
            let qv: Vec<f32> = (0..(rows * HEADS * CHANNELS) as usize)
                .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
                .collect();
            let wv: Vec<f32> = (0..(rows * HEADS) as usize)
                .map(|_| (next() % 1001) as f32 / 1000.0)
                .collect();
            let q = Array::from_slice(&qv, &[rows, HEADS, CHANNELS]);
            let w = Array::from_slice(&wv, &[rows, HEADS])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            IDX_SHARED.store(0, std::sync::atomic::Ordering::Relaxed);
            let s0 = idx.scores(&q, &w, &keys, 900, 1).unwrap().unwrap();
            IDX_SHARED.store(1, std::sync::atomic::Ordering::Relaxed);
            let s1 = idx.scores(&q, &w, &keys, 900, 1).unwrap().unwrap();
            IDX_SHARED.store(0, std::sync::atomic::Ordering::Relaxed);
            mlx_rs::transforms::eval([&s0, &s1]).unwrap();
            let (a, b) = (s0.as_slice::<f32>(), s1.as_slice::<f32>());
            assert_eq!(a.len(), b.len());
            for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
                if u.is_infinite() {
                    assert!(
                        v.is_infinite() && u.is_sign_negative() == v.is_sign_negative(),
                        "rows={rows} i={i}: {u} vs {v}"
                    );
                } else {
                    assert!((u - v).abs() < 1e-6, "rows={rows} i={i}: {u} vs {v}");
                }
            }
        }
    }
}
