//! The n-gram ("Engram") lookup of DeepSeek-V4.1 (reference: oMLX `engram.py` and `storage.py`).
//!
//! A token's last four compressed ids are hashed into 24 rows of a layer's table (three n-gram orders, eight heads
//! each); the rows (FP8 with one power-of-two scale per 32 values, read from disk: a table is about 100 GB) go through
//! a packed projection into a key for each stream copy and one value, and the value is added to every copy under a
//! gate that compares the copy with its key. Layers 1 and 14 of the Flash model have one.
//!
//! The hash constants (the tokenizer's compressed token map, the primes, NumPy-drawn multipliers and row offsets) are
//! read from a file written once by `engram_reference.py`, which builds them with the reference's own code.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, maximum, r#where, sigmoid},
    Array, Dtype,
};

use crate::{moe::Packed, quant::quantize_activation};

fn err(what: impl Into<String>) -> Exception {
    Exception::custom(what.into())
}

/// N-gram orders above the token itself (bigram, trigram, 4-gram) and heads per order.
pub const DEPTH: usize = 3;
pub const HEADS: usize = 8;
pub const ROWS: usize = DEPTH * HEADS;

pub struct Hasher {
    token_map: Vec<i32>,
    primes: Vec<i64>,
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    pad_id: i64,
    pub layer_ids: Vec<i32>,
}

impl Hasher {
    pub fn load(consts: impl AsRef<Path>) -> Result<Self, Exception> {
        let io = Array::load_safetensors(consts.as_ref()).map_err(|e| err(format!("{e:?}")))?;
        let get = |name: &str| io.get(name).cloned().ok_or_else(|| err(format!("no {name} in the hash constants")));
        let i64s = |a: Array| -> Result<Vec<i64>, Exception> { Ok(a.as_dtype(Dtype::Int64)?.as_slice::<i64>().to_vec()) };
        let layer_ids: Vec<i32> = get("layer_ids")?.as_dtype(Dtype::Int32)?.as_slice::<i32>().to_vec();
        let (primes, multipliers, offsets) = (i64s(get("primes")?)?, i64s(get("multipliers")?)?, i64s(get("offsets")?)?);
        let n = layer_ids.len();
        if primes.len() != n * ROWS || multipliers.len() != n * (DEPTH + 1) || offsets.len() != n * ROWS {
            return Err(err("hash constants have the wrong shape"));
        }
        Ok(Self { token_map: get("token_map")?.as_dtype(Dtype::Int32)?.as_slice::<i32>().to_vec(), primes, multipliers, offsets, pad_id: i64s(get("pad_id")?)?[0], layer_ids })
    }

    /// The table rows of each token for the `table`-th Engram layer: `ROWS` a token, the bigram heads first. `history`
    /// holds the three compressed ids before the first token, oldest first (-1 where there is none), and is advanced.
    pub fn rows(&self, table: usize, ids: &[i32], history: &mut [i64; DEPTH]) -> Vec<i64> {
        let mut joined: Vec<i64> = history.to_vec();
        joined.extend(ids.iter().map(|&id| self.token_map[id as usize] as i64));
        let m = &self.multipliers[table * (DEPTH + 1)..(table + 1) * (DEPTH + 1)];
        let mut out = Vec::with_capacity(ids.len() * ROWS);
        for t in 0..ids.len() {
            let at = t + DEPTH;
            // the token and the three before it; from the first missing one back, the pad id
            let mut blocked = false;
            let mut product = [0i64; DEPTH + 1];
            for shift in 0..=DEPTH {
                let source = joined[at - shift];
                blocked |= source == -1;
                product[shift] = (if blocked { self.pad_id } else { source }).wrapping_mul(m[shift]);
            }
            let mut rolling = product[0];
            for shift in 1..=DEPTH {
                rolling ^= product[shift];
                for head in 0..HEADS {
                    let k = (shift - 1) * HEADS + head;
                    out.push(rolling.rem_euclid(self.primes[table * ROWS + k]) + self.offsets[table * ROWS + k]);
                }
            }
        }
        let n = joined.len();
        history.copy_from_slice(&joined[n - DEPTH..]);
        out
    }

    /// Reconstructs the exact `DEPTH`-element compressed-token history immediately after `prefix_tail`
    /// (the last `<= DEPTH` tokens before a slice cut position), matching what `rows()` leaves after
    /// reading the full prefix up to that position.
    pub fn history_for(&self, prefix_tail: &[i32]) -> [i64; DEPTH] {
        let mut h = [-1i64; DEPTH];
        let take = prefix_tail.len().min(DEPTH);
        let src = &prefix_tail[prefix_tail.len() - take..];
        for (i, &id) in src.iter().enumerate() {
            h[DEPTH - take + i] = self.token_map[id as usize] as i64;
        }
        h
    }
}

/// One safetensors file read by row: the tables are never loaded whole.
pub struct TableFile {
    file: File,
    /// name -> (dtype, shape, absolute offset of the data)
    entries: HashMap<String, (String, Vec<usize>, u64)>,
}

impl TableFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Exception> {
        let file = File::open(path.as_ref()).map_err(|e| err(format!("cannot open {}: {e}", path.as_ref().display())))?;
        let mut len = [0u8; 8];
        file.read_exact_at(&mut len, 0).map_err(|e| err(format!("short safetensors header: {e}")))?;
        let n = u64::from_le_bytes(len);
        let mut header = vec![0u8; n as usize];
        file.read_exact_at(&mut header, 8).map_err(|e| err(format!("short safetensors header: {e}")))?;
        let json: serde_json::Value = serde_json::from_slice(&header).map_err(|e| err(format!("bad safetensors header: {e}")))?;
        let mut entries = HashMap::new();
        for (name, v) in json.as_object().ok_or_else(|| err("safetensors header is not an object"))? {
            if name == "__metadata__" {
                continue;
            }
            let shape = v["shape"].as_array().map(|a| a.iter().filter_map(|d| d.as_u64()).map(|d| d as usize).collect()).unwrap_or_default();
            let start = v["data_offsets"][0].as_u64().ok_or_else(|| err(format!("{name} has no data offsets")))?;
            entries.insert(name.clone(), (v["dtype"].as_str().unwrap_or("").to_string(), shape, 8 + n + start));
        }
        Ok(Self { file, entries })
    }

    /// The shape `[rows, width]` and the absolute file offset of the two-dimensional one-byte tensor `key`.
    pub fn bytes_entry(&self, key: &str) -> Result<([usize; 2], u64), Exception> {
        let (dtype, shape, start) = self.entries.get(key).ok_or_else(|| err(format!("no tensor named {key}")))?;
        if shape.len() != 2 || !(dtype.starts_with("F8_") || dtype == "U8") {
            return Err(err(format!("{key} is {dtype} {shape:?}, not a table of bytes")));
        }
        Ok(([shape[0], shape[1]], *start))
    }

    /// The names of the file's tensors.
    pub fn names(&self) -> Vec<&str> {
        self.entries.keys().map(|k| k.as_str()).collect()
    }

    /// The bytes of `rows` of the two-dimensional one-byte tensor `key`, row after row, and its row width.
    pub fn read_rows(&self, key: &str, rows: &[i64]) -> Result<(Vec<u8>, usize), Exception> {
        let (dtype, shape, start) = self.entries.get(key).ok_or_else(|| err(format!("no tensor named {key}")))?;
        if shape.len() != 2 || !(dtype.starts_with("F8_") || dtype == "U8") {
            return Err(err(format!("{key} is {dtype} {shape:?}, not a table of bytes")));
        }
        let width = shape[1];
        let mut out = vec![0u8; rows.len() * width];
        for (i, &row) in rows.iter().enumerate() {
            if row < 0 || row as usize >= shape[0] {
                return Err(err(format!("row {row} is outside {key}")));
            }
            self.file.read_exact_at(&mut out[i * width..(i + 1) * width], start + row as u64 * width as u64).map_err(|e| err(format!("reading {key}: {e}")))?;
        }
        Ok((out, width))
    }
}

/// An FP8 E4M3 code as float32 (sign, four exponent bits biased by 7, three fraction bits; no infinities).
pub fn fp8_e4m3(code: u8) -> f32 {
    let (sign, e, m) = (if code & 0x80 != 0 { -1.0f32 } else { 1.0 }, ((code >> 3) & 0xF) as i32, (code & 7) as f32);
    if e == 15 && code & 7 == 7 {
        return f32::NAN;
    }
    sign * if e == 0 { (m / 8.0) * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

pub struct Engram {
    pub table: TableFile,
    /// The row-store reader (`engram_store.rs`: rows kept in memory, the others read past the page cache on many
    /// threads, scales held in memory). None: one `pread` a row through the page cache, as the first port did.
    pub reader: Option<crate::engram_store::RowReader>,
    pub weight_key: String,
    pub scale_key: String,
    /// rows of 24 x 256 -> a key for each stream copy and one value
    pub wkv: Packed,
    /// q_weight * k_weight, [copies, dim] float32
    pub weight: Array,
    pub dim: i32,
    pub copies: i32,
    pub norm_eps: f32,
}

/// What a lookup leaves for checks: the decoded rows, the projection, the gates.
pub struct EngramTrace {
    pub rows: Array,
    pub kv: Array,
    pub gate: Array,
}

/// Where a table's rows come from, without the layer's arrays: it reads host bytes only, so a decode step can run it
/// on another thread while the graph is built and the GPU runs the layers before the lookup.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    reader: Option<&'a crate::engram_store::RowReader>,
    table: &'a TableFile,
    weight_key: &'a str,
    scale_key: &'a str,
}

/// A lookup's table bytes, as `Source::read` leaves them (`Engram::rows_from` turns them into an array).
pub struct RawRows {
    pub codes: Vec<u8>,
    pub width: usize,
    pub scales: Vec<u8>,
    pub groups: usize,
    pub tokens: usize,
}

impl Source<'_> {
    /// `read` of this rank's share of the rows only (mlx-serve's `MLX_SERVE_DSV41_ENGRAM_SHARE`: a hash of the row id
    /// gives each row to one rank; the other ranks' rows come back as zero codes, so the ranks' decoded parts sum to
    /// the whole, exactly). Without the row-store reader every row is read.
    pub fn read_share(&self, row_ids: &[i64], share: crate::engram_store::Share) -> Result<RawRows, Exception> {
        match self.reader {
            Some(r) => {
                let rows = r.read_part(row_ids, share)?;
                Ok(RawRows { codes: rows.codes, width: rows.width, scales: rows.scales, groups: rows.groups, tokens: row_ids.len() / ROWS })
            }
            None => self.read(row_ids),
        }
    }

    pub fn read(&self, row_ids: &[i64]) -> Result<RawRows, Exception> {
        let (codes, width, scales, groups) = match self.reader {
            Some(r) => {
                let rows = r.read(row_ids)?;
                (rows.codes, rows.width, rows.scales, rows.groups)
            }
            None => {
                let (codes, width) = self.table.read_rows(self.weight_key, row_ids)?;
                let (scales, groups) = self.table.read_rows(self.scale_key, row_ids)?;
                (codes, width, scales, groups)
            }
        };
        Ok(RawRows { codes, width, scales, groups, tokens: row_ids.len() / ROWS })
    }
}

/// Use Split-K NAX (`dec_wo_b_nax`) for decode `engram.wkv` projection (`engram_wkv_nax` switch,
/// `DSV41_ENGRAM_WKV_NAX=0|1`, default 1, ABBA-verified e23): speeds up 324.4 MB/step of unsharded MXFP8 Engram reads.
pub static ENGRAM_WKV_NAX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn engram_wkv_nax() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match ENGRAM_WKV_NAX.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_ENGRAM_WKV_NAX").map(|v| v != "0").unwrap_or(true);
            ENGRAM_WKV_NAX.store(on as u8, Relaxed);
            on
        }
    }
}

impl Engram {
    pub fn source(&self) -> Source<'_> {
        Source { reader: self.reader.as_ref(), table: &self.table, weight_key: &self.weight_key, scale_key: &self.scale_key }
    }

    /// The decoded table rows of `row_ids` (`ROWS` a token) as [tokens, ROWS * width] bf16.
    pub fn rows(&self, row_ids: &[i64]) -> Result<Array, Exception> {
        Self::rows_from(self.source().read(row_ids)?)
    }

    /// `rows` from the bytes `Source::read` returned.
    pub fn rows_from(raw: RawRows) -> Result<Array, Exception> {
        let RawRows { codes, width, scales, groups, tokens } = raw;
        let per = width / groups;
        if scales.contains(&255) {
            return Err(err("NaN scale in an Engram row"));
        }
        // Lookup tables for the code's value and the scale's power of two (the same products as `fp8_e4m3(c) *
        // 2^(s - 127)`: both factors are exact in float32), and a prompt's rows decoded on several threads: one
        // value at a time with a branchy decode and `powi` was 0.28 s of a 1,400-token read a table.
        static CODE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
        static SCALE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
        let code = CODE.get_or_init(|| std::array::from_fn(|c| fp8_e4m3(c as u8)));
        let scale = SCALE.get_or_init(|| std::array::from_fn(|s| 2f32.powi(s as i32 - 127)));
        let mut values = vec![0.0f32; codes.len()];
        let decode = |rows: std::ops::Range<usize>, out: &mut [f32]| {
            for (k, row) in rows.enumerate() {
                let (c, s, o) = (&codes[row * width..(row + 1) * width], &scales[row * groups..(row + 1) * groups], &mut out[k * width..(k + 1) * width]);
                for g in 0..groups {
                    let f = scale[s[g] as usize];
                    for j in g * per..(g + 1) * per {
                        o[j] = code[c[j] as usize] * f;
                    }
                }
            }
        };
        let nrows = codes.len() / width;
        let threads = if nrows >= 1024 { 8 } else { 1 };
        if threads == 1 {
            decode(0..nrows, &mut values);
        } else {
            let chunk = nrows.div_ceil(threads);
            std::thread::scope(|sc| {
                for (t, out) in values.chunks_mut(chunk * width).enumerate() {
                    let lo = t * chunk;
                    let n = out.len() / width;
                    let decode = &decode;
                    sc.spawn(move || decode(lo..lo + n, out));
                }
            });
        }
        Array::from_slice(&values, &[tokens as i32, (ROWS * width) as i32]).as_dtype(Dtype::Bfloat16)
    }

    /// `rows_from` for a prompt-width call's rows, the ranks' parts summed on `group` (`read_share`'s parts: every
    /// row non-zero in one of them), as mlx-serve does it: the parts summed as their fp8 codes, one byte a value, and
    /// the codes decoded on the GPU (mxfp8: e4m3 codes, an e8m0 scale a group of 32, MLX's dequantize). The host had
    /// decoded each part to float32 on 8 threads (a 252 MB array an 8K chunk a table) and the ranks summed it in bf16,
    /// twice the bytes. The values are the same: the decode is exact in float32 and rounds to bf16 as `rows_from`
    /// does. Other layouts, or `DSV41_ENGRAM_GPU_DECODE=0`, keep `rows_from` and the bf16 sum; `=2` checks the two.
    pub fn rows_summed(raw: RawRows, group: Option<&crate::dist::Group>) -> Result<Array, Exception> {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| std::env::var("DSV41_ENGRAM_GPU_DECODE").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        let fits = raw.groups > 0 && raw.width % raw.groups == 0 && raw.width / raw.groups == 32 && raw.width % 4 == 0;
        if mode == 0 || !fits {
            let r = Self::rows_from(raw)?;
            return match group {
                Some(g) => g.all_sum(&r),
                None => Ok(r),
            };
        }
        if raw.scales.contains(&255) {
            return Err(err("NaN scale in an Engram row"));
        }
        let (width, groups, tokens) = (raw.width, raw.groups, raw.tokens);
        let n = (raw.codes.len() / width) as i32;
        let mut codes = Array::from_slice(&raw.codes, &[n, width as i32]);
        if let Some(g) = group {
            codes = g.all_sum(&codes)?;
        }
        let words = crate::ffi::view_as(&codes, Dtype::Uint32)?;
        let scales = Array::from_slice(&raw.scales, &[n, groups as i32]);
        let values = crate::ffi::dequantize_mxfp8(&words, &scales, Dtype::Float32)?;
        let out = values.reshape(&[tokens as i32, (ROWS * width) as i32])?.as_dtype(Dtype::Bfloat16)?;
        if mode == 2 {
            let host = Self::rows_from(raw)?;
            let host = match group {
                Some(g) => g.all_sum(&host)?,
                None => host,
            };
            let d = out.as_dtype(Dtype::Float32)?.subtract(host.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
            d.eval()?;
            eprintln!("[engram-gpu-check] {tokens} tokens x {ROWS} rows of {width}: largest difference against the host decode {:.3e}", d.item::<f32>());
        }
        Ok(out)
    }

    /// Fuses multiple tables' shared decode lookups into ONE cross-rank `all_sum` and ONE `dequantize_mxfp8` launch,
    /// returning each table's `[tokens, ROWS * width]` bf16 array (bit-identical to calling `rows_summed` per table).
    pub fn rows_summed_many(raws: Vec<RawRows>, group: Option<&crate::dist::Group>) -> Result<Vec<Array>, Exception> {
        if raws.is_empty() {
            return Ok(Vec::new());
        }
        if raws.len() == 1 {
            return Ok(vec![Self::rows_summed(raws.into_iter().next().expect("one"), group)?]);
        }
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| std::env::var("DSV41_ENGRAM_GPU_DECODE").ok().and_then(|v| v.parse().ok()).unwrap_or(1));
        let (width, groups) = (raws[0].width, raws[0].groups);
        let fits = mode == 1
            && groups > 0
            && width % groups == 0
            && width / groups == 32
            && width % 4 == 0
            && raws.iter().all(|r| r.width == width && r.groups == groups);
        if !fits {
            return raws.into_iter().map(|r| Self::rows_summed(r, group)).collect();
        }
        let total_codes: usize = raws.iter().map(|r| r.codes.len()).sum();
        let total_scales: usize = raws.iter().map(|r| r.scales.len()).sum();
        let mut codes_buf = Vec::with_capacity(total_codes);
        let mut scales_buf = Vec::with_capacity(total_scales);
        let mut tok_counts = Vec::with_capacity(raws.len());
        for raw in &raws {
            if raw.scales.contains(&255) {
                return Err(err("NaN scale in an Engram row"));
            }
            codes_buf.extend_from_slice(&raw.codes);
            scales_buf.extend_from_slice(&raw.scales);
            tok_counts.push(raw.tokens as i32);
        }
        let n = (codes_buf.len() / width) as i32;
        let mut codes = Array::from_slice(&codes_buf, &[n, width as i32]);
        if let Some(g) = group {
            codes = g.all_sum(&codes)?;
        }
        let words = crate::ffi::view_as(&codes, Dtype::Uint32)?;
        let scales = Array::from_slice(&scales_buf, &[n, groups as i32]);
        let values = crate::ffi::dequantize_mxfp8(&words, &scales, Dtype::Float32)?;
        let total_toks: i32 = tok_counts.iter().sum();
        let all = values.reshape(&[total_toks, (ROWS * width) as i32])?.as_dtype(Dtype::Bfloat16)?;
        let mut out = Vec::with_capacity(tok_counts.len());
        let mut off = 0i32;
        for t in tok_counts {
            out.push(all.index((off..off + t, ..)));
            off += t;
        }
        Ok(out)
    }

    /// The stream `h` [tokens, copies, dim] with each token's value added under its gates.
    pub fn forward(&self, h: &Array, row_ids: &[i64]) -> Result<(Array, EngramTrace), Exception> {
        self.forward_rows(h, self.rows(row_ids)?)
    }

    /// `forward_rows`' gate and write-back as one launch: the stream `h` [rows, copies, dim] and the projection `kv`
    /// [rows, (copies + 1) dim], both in the stream's dtype.
    fn gate_launch(&self, h: &Array, kv: &Array) -> Result<Array, Exception> {
        thread_local! {
            static K: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
        }
        let (t, n, d) = (h.shape()[0], self.copies, self.dim);
        let tg = 1024;
        let scal = Array::from_slice(&[self.norm_eps, (d as f32).powf(-0.5)], &[2]);
        K.with(|k| {
            let mut k = k.borrow_mut();
            if k.is_none() {
                *k = Some(crate::fastk::MetalKernel::new("dsv41_engram_gate", &["x", "kv", "w", "scal"], &["y"], include_str!("kernels/engram_gate.metal"), "")?);
            }
            let out = k.as_ref().expect("kernel").apply(
                &[h, kv, &self.weight, &scal],
                &crate::fastk::Launch {
                    outputs: &[(&[t, n, d], h.dtype())],
                    grid: [tg, n, t],
                    threadgroup: [tg, 1, 1],
                    ints: &[("N", n), ("D", d), ("TG", tg)],
                    dtypes: &[("T", h.dtype())],
                    bools: &[],
                },
            )?;
            Ok(out[0].clone())
        })
    }

    /// `forward` with the decoded rows (`rows` / `rows_from`) in hand.
    pub fn forward_rows(&self, h: &Array, rows: Array) -> Result<(Array, EngramTrace), Exception> {
        let (t, n, d) = (h.shape()[0], self.copies, self.dim);
        // The reference's rule for one request: 2 to 8 rows (a decode step with drafts) are projected a row at a time,
        // so a token's result does not depend on its neighbours; any other call is one product over all its rows,
        // whose float32 sums can round otherwise (5 of 327,680 values on a 16-token call).
        let server = crate::quant::fast() && t <= 16 && std::env::var("DSV41_ENGRAM_ROWWISE").is_err();
        let kv = if server {
            // mlx-serve's decode flavour: the table rows as they are (they are FP8 values already) and one product
            // for all of a step's rows, the weight read once (`DSV41_ENGRAM_ROWWISE=1` keeps the row-at-a-time rule)
            let kv = if engram_wkv_nax() { self.wkv.project_dec(&rows)? } else { self.wkv.project(&rows)? };
            if std::env::var("DSV41_ENGRAM_CHECK").is_ok() && t > 1 {
                let mut parts = Vec::with_capacity(t as usize);
                for r in 0..t {
                    parts.push(self.wkv.project(&quantize_activation(&rows.index((r..r + 1, ..)))?)?);
                }
                let each = concatenate_axis(&parts, 0)?;
                let n = kv.ne(&each)?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
                eprintln!("[engram-check] {t} rows: {n} of {} projection values differ from rounded rows projected one at a time", kv.size());
            }
            kv
        } else if (2..=8).contains(&t) {
            let mut parts = Vec::with_capacity(t as usize);
            for r in 0..t {
                parts.push(self.wkv.project(&quantize_activation(&rows.index((r..r + 1, ..)))?)?);
            }
            concatenate_axis(&parts, 0)?
        } else {
            self.wkv.project(&quantize_activation(&rows)?)?
        }; // [tokens, (copies + 1) * dim]
        if crate::quant::fast() && t <= 16 && h.dtype() == kv.dtype() && std::env::var("DSV41_ENGRAM_OPS").is_err() {
            // decode width with the fast flavour: the gate and the write-back in one launch (`engram_gate.metal`)
            return Ok((self.gate_launch(h, &kv)?, EngramTrace { rows, kv: kv.clone(), gate: kv }));
        }
        // prompt width: the same launch (a threadgroup a row and copy, no row limit) in place of the float32 op chain,
        // which made ten passes over [rows, copies, dim] (335 MB an intermediate for 4,096 rows); float32 sums in
        // another order than MLX's reductions, as at decode width. `DSV41_ENGRAM_GATE_OPS=1`: the op chain
        static GATE_OPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if t > 16 && h.dtype() == kv.dtype() && !*GATE_OPS.get_or_init(|| std::env::var("DSV41_ENGRAM_GATE_OPS").is_ok()) {
            return Ok((self.gate_launch(h, &kv)?, EngramTrace { rows, kv: kv.clone(), gate: kv }));
        }
        let key = kv.index((.., ..n * d)).as_dtype(Dtype::Float32)?.reshape(&[t, n, d])?;
        let value = kv.index((.., n * d..)).as_dtype(Dtype::Float32)?;
        let x = h.as_dtype(Dtype::Float32)?;
        let eps = Array::from_slice(&[self.norm_eps], &[1]);
        let inv = x.multiply(&x)?.mean_axis(-1, false)?.add(&eps)?.rsqrt()?.multiply(key.multiply(&key)?.mean_axis(-1, false)?.add(&eps)?.rsqrt()?)?;
        let dot = x.multiply(&self.weight)?.multiply(&key)?.sum_axis(-1, false)?.multiply(inv)?.multiply(Array::from_slice(&[(d as f32).powf(-0.5)], &[1]))?;
        let zero = Array::from_slice(&[0.0f32], &[1]);
        let root = maximum(dot.abs()?, Array::from_slice(&[1e-6f32], &[1]))?.sqrt()?;
        let signed = r#where(&dot.gt(&zero)?, &root, &root.negative()?)?;
        let gate = r#where(&dot.eq(&zero)?, &sigmoid(Array::from_slice(&[0.001f32], &[1]))?, &sigmoid(&signed)?)?; // [tokens, copies]
        let out = x.add(gate.expand_dims(-1)?.multiply(value.expand_dims(-2)?)?)?.as_dtype(h.dtype())?;
        Ok((out, EngramTrace { rows, kv, gate }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_summed_many_matches_individual_rows_summed() {
        let make = |seed: u64, tokens: usize| {
            let mut x = seed;
            let width = 256usize;
            let groups = 8usize;
            let nrows = tokens * ROWS;
            let mut codes = vec![0u8; nrows * width];
            for b in &mut codes {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Valid e4m3 (exponent < 15)
                *b = ((x & 0x80) | (((x >> 3) % 14) << 3) | (x & 7)) as u8;
            }
            let scales = vec![126u8; nrows * groups];
            RawRows { codes, width, scales, groups, tokens }
        };
        let r0 = make(0x1111_2222_3333_4444, 5);
        let r1 = make(0x5555_6666_7777_8888, 5);
        let s0 = Engram::rows_summed(RawRows { codes: r0.codes.clone(), width: r0.width, scales: r0.scales.clone(), groups: r0.groups, tokens: r0.tokens }, None).unwrap();
        let s1 = Engram::rows_summed(RawRows { codes: r1.codes.clone(), width: r1.width, scales: r1.scales.clone(), groups: r1.groups, tokens: r1.tokens }, None).unwrap();
        let pair = Engram::rows_summed_many(vec![r0, r1], None).unwrap();
        assert_eq!(pair.len(), 2);
        for (a, b) in [(&s0, &pair[0]), (&s1, &pair[1])] {
            let diff = a.as_dtype(Dtype::Float32).unwrap().subtract(&b.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap().max(None).unwrap();
            diff.eval().unwrap();
            assert_eq!(diff.item::<f32>(), 0.0, "fused rows_summed_many must be bit-identical");
        }
    }

    #[test]
    fn history_for_matches_incremental_rows_scan() {
        let hasher = Hasher {
            token_map: (0..100).map(|i| i * 3 + 7).collect(),
            primes: vec![101; ROWS],
            multipliers: vec![13, 17, 19, 23],
            offsets: vec![0; ROWS],
            pad_id: 999,
            layer_ids: vec![1],
        };
        let prefix: Vec<i32> = vec![5, 12, 42, 7, 19, 3, 88];
        for cut in 0..=prefix.len() {
            let mut h_scan = [-1i64; DEPTH];
            let _ = hasher.rows(0, &prefix[..cut], &mut h_scan);
            let tail = &prefix[cut.saturating_sub(DEPTH)..cut];
            assert_eq!(hasher.history_for(tail), h_scan, "history_for mismatch at cut={cut}");
        }
    }
}
