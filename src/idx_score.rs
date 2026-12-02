//! The indexer's scores of decode rows on mlx-serve's fused launch (`dec_idx_score.metal`, the server's k3 scores;
//! MIT, see `src/kernels/`): for every key, the sum over the 32 index heads of weight x relu(query . key), with -inf
//! for the keys a row does not see yet, on the matrix units (M5 and newer), in ONE launch where the op chain takes about
//! a dozen. The server's flavour: float32 throughout, where the publisher reference rounds the dots, the weighted terms
//! and the sum to bf16.

use mlx_rs::{error::Exception, Array, Dtype};

use crate::fastk::{Launch, MetalKernel};

const HEADER: &str = concat!("#define GATHER 0\n", include_str!("kernels/mpp_tensor_ops.metal"));
/// The same kernel scoring only the keys of each row's candidate blocks (mlx-serve's `dsv41_dec_idx_gather`).
const GATHER_HEADER: &str = concat!("#define GATHER 1\n", include_str!("kernels/mpp_tensor_ops.metal"));
const HEADS: i32 = 32;
const CHANNELS: i32 = 128;
const SG_PER_TG: i32 = 4;
pub const MAX_ROWS: i32 = 16;

/// Runtime cap for k4 decode index scoring & top-k (`k4_max_rows` switch, `DSV41_K4_MAX_ROWS`, e21 default 16).
/// Raising from 6 to 16 keeps long-context copy-draft rounds (`copy_width=8` => 9 rows) on the fast k4 gathered path
/// (+3.92% on 4x73K Python edits ABBA).
pub static K4_MAX_ROWS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn max_rows() -> i32 {
    use std::sync::atomic::Ordering::Relaxed;
    match K4_MAX_ROWS.load(Relaxed) {
        0 => {
            let v = std::env::var("DSV41_K4_MAX_ROWS").ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(16).clamp(1, MAX_ROWS);
            K4_MAX_ROWS.store(v, Relaxed);
            v
        }
        v => v.clamp(1, MAX_ROWS),
    }
}

/// Multi-row TG-shared NAX indexer scoring (`idx_shared` switch, `DSV41_IDX_SHARED=0|1`, default 0):
/// groups 2-4 rows of the same session per TG sharing a 4 KB tile of index_keys (3-4x less key DRAM traffic, bit-exact).
pub static IDX_SHARED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn idx_shared() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match IDX_SHARED.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_IDX_SHARED").map(|v| v != "0").unwrap_or(false);
            IDX_SHARED.store(on as u8, Relaxed);
            on
        }
    }
}

pub struct IdxScore {
    kernel: MetalKernel,
    shared: MetalKernel,
    gather: MetalKernel,
}

impl IdxScore {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            kernel: MetalKernel::new("dsv41_dec_idx_score", &["q", "keys", "w", "meta", "wsc"], &["scores"], include_str!("kernels/dec_idx_score.metal"), HEADER)?,
            shared: MetalKernel::new("dsv41_dec_idx_score_shared", &["q", "keys", "w", "meta", "wsc"], &["scores"], include_str!("kernels/dec_idx_score_shared.metal"), include_str!("kernels/mpp_tensor_ops.metal"))?,
            gather: MetalKernel::new("dsv41_dec_idx_gather", &["q", "keys", "w", "meta", "wsc", "cand"], &["scores"], include_str!("kernels/dec_idx_score.metal"), GATHER_HEADER)?,
        })
    }

    /// `scores` of 1-6 rows gathered to their candidate blocks: `cand` [rows, n] int32 (n even; each row's blocks of
    /// 8 keys ascending, -1 padded, as `DecTopK::select` makes them at the candidate source) gives [rows, 8 n], slot s
    /// the key `cand[r][s / 8] * 8 + s % 8` (-inf for padding and keys a row does not see). None: declined.
    pub fn scores_gather(&self, q: &Array, w: &Array, keys: &Array, p0: i32, ratio: i32, cand: &Array) -> Result<Option<Array>, Exception> {
        let cs = cand.shape();
        let rows = q.shape().first().copied().unwrap_or(0);
        if cand.dtype() != Dtype::Int32 || cs.len() != 2 || cs[0] != rows || cs[1] % 2 != 0 {
            return Ok(None);
        }
        self.launch(q, w, keys, p0, ratio, Some(cand))
    }

    /// Scores [rows, keys] float32 of queries `q` [rows, 32, 128] (float32 or bf16) with head weights `w` [rows, 32]
    /// bf16 (before the 1 / sqrt(128 x 32) scale) at positions `p0`, `p0 + 1`, ... against `keys` [n, 128] bf16 of a
    /// layer pooling `ratio` tokens a key. None where the launch does not serve the shapes.
    pub fn scores(&self, q: &Array, w: &Array, keys: &Array, p0: i32, ratio: i32) -> Result<Option<Array>, Exception> {
        use mlx_rs::ops::indexing::IndexOp;
        let rows = q.shape().first().copied().unwrap_or(0);
        let lim = max_rows();
        if rows > lim {
            // tiles of up to lim rows, as even as they come
            let tiles = (rows + lim - 1) / lim;
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut lo = 0;
            for i in 0..tiles {
                let n = rows / tiles + i32::from(i < rows % tiles);
                match self.scores_tile(&q.index((lo..lo + n, .., ..)), &w.index((lo..lo + n, ..)), keys, p0 + lo, ratio)? {
                    Some(s) => parts.push(s),
                    None => return Ok(None),
                }
                lo += n;
            }
            return Ok(Some(mlx_rs::ops::concatenate_axis(&parts, 0)?));
        }
        self.scores_tile(q, w, keys, p0, ratio)
    }

    fn scores_tile(&self, q: &Array, w: &Array, keys: &Array, p0: i32, ratio: i32) -> Result<Option<Array>, Exception> {
        self.launch(q, w, keys, p0, ratio, None)
    }

    /// One launch of the score kernel (or with `cand`, the gathered one): a threadgroup a (row, range of tiles).
    fn launch(&self, q: &Array, w: &Array, keys: &Array, p0: i32, ratio: i32, cand: Option<&Array>) -> Result<Option<Array>, Exception> {
        let (qs, ks, ws) = (q.shape(), keys.shape(), w.shape());
        let rows = qs.first().copied().unwrap_or(0);
        if !(1..=max_rows()).contains(&rows) || ratio < 1 || qs.len() != 3 || qs[1] != HEADS || qs[2] != CHANNELS || ks.len() != 2 || ks[1] != CHANNELS || ks[0] == 0 || ws != [rows, HEADS] {
            return Ok(None);
        }
        if !matches!(q.dtype(), Dtype::Float32 | Dtype::Bfloat16) || w.dtype() != Dtype::Bfloat16 {
            return Ok(None);
        }
        let keys = if keys.dtype() == Dtype::Bfloat16 { keys.clone() } else { keys.as_dtype(Dtype::Bfloat16)? };
        // the columns: every key, or 8 a candidate block
        let n = cand.map_or(ks[0], |c| c.shape()[1] * 8);
        let tiles = (n + 15) / 16;
        let cap = if rows == 1 { 160 } else { 320 };
        let ranges = cap.min((tiles + SG_PER_TG - 1) / SG_PER_TG);
        let meta = Array::from_slice(&[p0, ratio], &[2]);
        let wsc = Array::from_slice(&[(1.0 / (CHANNELS as f64).sqrt() / (HEADS as f64).sqrt()) as f32], &[1]);
        if cand.is_none() && idx_shared() && rows >= 2 {
            let g = if rows % 4 == 0 {
                4
            } else if rows % 3 == 0 {
                3
            } else if rows >= 4 {
                4
            } else {
                rows
            };
            let ng = (rows + g - 1) / g;
            let ranges = (320 / ng.max(1)).max(80).min(tiles.max(1));
            let out = self.shared.apply(
                &[q, &keys, w, &meta, &wsc],
                &Launch {
                    outputs: &[(&[rows, n], Dtype::Float32)],
                    grid: [ranges * ng * g * 32, 1, 1],
                    threadgroup: [g * 32, 1, 1],
                    ints: &[("G", g)],
                    dtypes: &[("QT", q.dtype())],
                    bools: &[],
                },
            )?;
            return Ok(Some(out[0].clone()));
        }
        let ins: Vec<&Array> = match cand {
            Some(c) => vec![q, &keys, w, &meta, &wsc, c],
            None => vec![q, &keys, w, &meta, &wsc],
        };
        let out = (if cand.is_some() { &self.gather } else { &self.kernel }).apply(
            &ins,
            &Launch {
                outputs: &[(&[rows, n], Dtype::Float32)],
                grid: [ranges * rows * SG_PER_TG * 32, 1, 1],
                threadgroup: [SG_PER_TG * 32, 1, 1],
                ints: &[],
                dtypes: &[("QT", q.dtype())],
                bools: &[],
            },
        )?;
        Ok(Some(out[0].clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let kv: Vec<f32> = (0..(nkeys * CHANNELS) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
        let keys = Array::from_slice(&kv, &[nkeys, CHANNELS]).as_dtype(Dtype::Bfloat16).unwrap();
        keys.eval().unwrap();
        for rows in [2i32, 3, 4, 5, 6, 9] {
            let qv: Vec<f32> = (0..(rows * HEADS * CHANNELS) as usize).map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0).collect();
            let wv: Vec<f32> = (0..(rows * HEADS) as usize).map(|_| (next() % 1001) as f32 / 1000.0).collect();
            let q = Array::from_slice(&qv, &[rows, HEADS, CHANNELS]);
            let w = Array::from_slice(&wv, &[rows, HEADS]).as_dtype(Dtype::Bfloat16).unwrap();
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
                    assert!(v.is_infinite() && u.is_sign_negative() == v.is_sign_negative(), "rows={rows} i={i}: {u} vs {v}");
                } else {
                    assert!((u - v).abs() < 1e-6, "rows={rows} i={i}: {u} vs {v}");
                }
            }
        }
    }
}
