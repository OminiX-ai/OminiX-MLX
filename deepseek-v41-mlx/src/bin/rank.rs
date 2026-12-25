//! One rank of the resident model (`model.rs`): reads a prompt given as token ids and generates greedily.
//! Run the same command on every rank of a group (MLX_RANK, MLX_JACCL_COORDINATOR, MLX_IBV_DEVICES set), or alone
//! with `--alone` (then `--layers` must be small enough for one Mac: the whole trunk does not fit).
//!
//!   dsv41-rank <model_dir> <engram_consts.safetensors> <token ids> [--new 16] [--layers 40] [--alone]

use std::time::Instant;

use deepseek_v41_mlx::{dist::Group, model::RankModel};
use mlx_rs::error::Exception;

// `_exit`: no atexit handlers and no static destructors (the MLX and JACCL ones are where a worker rank stays after
// its peers have left; `process::exit` still ran them).
extern "C" {
    fn _exit(code: i32) -> !;
}

/// `_exit(0)` after writing the lab libmlx's GPU timeline (a no-op without `MLX_GPU_TIMELINE`).
fn leave() -> ! {
    leave_with(0)
}

/// `leave` with an exit status: a check that found what it must not find ends non-zero (fail closed), so a launcher or
/// a script cannot read its printed mismatch as a pass.
fn leave_with(code: i32) -> ! {
    deepseek_v41_mlx::model::timeline::flush();
    use std::io::Write;
    let _ = std::io::stdout().flush();
    unsafe { _exit(code) }
}

thread_local! {
    static TRACES: std::cell::RefCell<Vec<Vec<mlx_rs::Array>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `MLX_GPU_PROFILE` labs (the lab libmlx's per-primitive GPU time table, rewritten about every two GPU seconds): wait
/// out the interval, flush the table with one tiny evaluation and keep a copy as `<prefix>.<pid>.<tag>.txt`. Taken after
/// a prompt read and again at the end, the decode's kernels are the difference of the two copies.
fn prof_snapshot(tag: &str) {
    let Ok(prefix) = std::env::var("MLX_GPU_PROFILE") else { return };
    std::thread::sleep(std::time::Duration::from_millis(2300));
    let a = mlx_rs::Array::from_slice(&[1.0f32, 2.0], &[2]);
    if let Ok(b) = a.add(&a) {
        let _ = b.eval();
    }
    std::thread::sleep(std::time::Duration::from_millis(300));
    let src = format!("{prefix}.{}.txt", std::process::id());
    let _ = std::fs::copy(&src, format!("{prefix}.{}.{tag}.txt", std::process::id()));
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    // `dsv41-rank --noise-check`: the one-launch keyed noise (`noise::rows`) alone, no model: a quarter's columns equal
    // the whole row's, the values' moments against the Gumbel's (mean 0.5772, sd 1.2825), and its time against
    // MLX's generator as the engine used it (a whole-vocabulary row a key, a quarter kept)
    if args.iter().any(|a| a == "--noise-check") {
        use mlx_rs::{ops::indexing::IndexOp, Array};
        let (v, q0, q1) = (129_280i32, 32_320i32, 64_640i32);
        let keys: Vec<Option<u64>> = (0..24u64).map(|i| Some(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1))).collect();
        let whole = deepseek_v41_mlx::noise::rows(&keys, 0, v)?;
        let part = deepseek_v41_mlx::noise::rows(&keys, q0, q1 - q0)?;
        let d = whole.index((.., q0..q1)).subtract(&part)?.abs()?.max(None)?;
        let mean = whole.mean(None)?;
        let sd = whole.subtract(&mean)?.square()?.mean(None)?.sqrt()?;
        let (lo, hi) = (whole.min(None)?, whole.max(None)?);
        let zero = deepseek_v41_mlx::noise::rows(&[None, Some(5)], 0, 8)?;
        mlx_rs::transforms::eval([&d, &mean, &sd, &lo, &hi, &zero])?;
        println!("noise-check: 24 rows x {v}: a quarter's columns against the whole rows' {:.1e}; mean {:.4} sd {:.4} (Gumbel 0.5772 / 1.2825), min {:.2} max {:.2}; a greedy row {:?}",
            d.item::<f32>(), mean.item::<f32>(), sd.item::<f32>(), lo.item::<f32>(), hi.item::<f32>(), &zero.as_slice::<f32>()[..4]);
        let time = |f: &dyn Fn() -> Result<Array, Exception>| -> Result<f64, Exception> {
            for _ in 0..5 { f()?.eval()?; }
            let t = Instant::now();
            for _ in 0..50 { f()?.eval()?; }
            Ok(t.elapsed().as_secs_f64() / 50.0 * 1e3)
        };
        let one = time(&|| deepseek_v41_mlx::noise::rows(&keys, q0, q1 - q0))?;
        let mlx = time(&|| {
            let rows: Vec<Array> = keys.iter().map(|k| deepseek_v41_mlx::ffi::gumbel_row(k.unwrap_or(0), v)).collect::<Result<_, _>>()?;
            Ok(mlx_rs::ops::concatenate_axis(&rows, 0)?.index((.., q0..q1)))
        })?;
        println!("noise-check: 24 rows of a quarter's columns: one launch {one:.3} ms, MLX's generator a row a key {mlx:.3} ms (each with its own eval)");
        return Ok(());
    }
    // `--bw-bench`: this Mac's attainable GPU memory bandwidth and matrix throughput (no model): a 4 GiB float32 array
    // summed (read) and incremented (read and write), and a bf16 8,192-square matmul; medians of 7 timed runs
    if args.iter().any(|a| a == "--bw-bench") {
        use mlx_rs::{Array, Dtype};
        let n: i32 = 1 << 30;
        let x = Array::ones::<f32>(&[n])?;
        x.eval()?;
        let time = |f: &dyn Fn() -> Result<Array, Exception>| -> Result<f64, Exception> {
            f()?.eval()?;
            let mut v = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                f()?.eval()?;
                v.push(t.elapsed().as_secs_f64());
            }
            v.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
            Ok(v[3])
        };
        let gb = 4.0 * n as f64 / 1e9;
        let t_sum = time(&|| x.sum(None))?;
        let one = Array::from_slice(&[1.0f32], &[1]);
        let t_add = time(&|| x.add(&one))?;
        let m = 8192;
        let a = mlx_rs::random::normal::<f32>(&[m, m], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        a.eval()?;
        let t_mm = time(&|| a.matmul(&a))?;
        println!("bw-bench: read {:.0} GB/s (a sum over {gb:.1} GB), read and write {:.0} GB/s (x + 1), bf16 matmul {:.1} TFLOPS ({m} square)",
            gb / t_sum, 2.0 * gb / t_add, 2.0 * (m as f64).powi(3) / t_mm / 1e12);
        return Ok(());
    }
    // `--put-bench`: a compressed-row store's step (no model): one row put at the end, a view of the rows read by a small
    // launch, evaluated; ms a step by rows held, with the view dropped before the next put (as a step does) and kept
    // past it (the old buffer then cannot be written in place: the copy's cost, for comparison)
    if args.iter().any(|a| a == "--put-bench") {
        use mlx_rs::{ops::indexing::IndexOp, Array, Dtype};
        for n in [57_344i32, 163_840] {
            for keep_view in [false, true] {
                let mut rows = deepseek_v41_mlx::attn::Rows::of(Some(mlx_rs::ops::zeros_dtype(&[n, 512], Dtype::Bfloat16)?));
                let x = mlx_rs::random::normal::<f32>(&[1, 512], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
                x.eval()?;
                let mut held: Option<Array> = None;
                let mut v = Vec::new();
                for step in 0..60 {
                    let t = Instant::now();
                    rows.put(rows.used(), &x)?;
                    let view = rows.view().expect("rows");
                    let r = view.index((-8.., ..)).sum(None)?;
                    r.eval()?;
                    if let Some(b) = rows.buffer() {
                        b.eval()?;
                    }
                    if step >= 10 {
                        v.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    held = if keep_view { Some(view) } else { None };
                }
                drop(held);
                v.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
                println!("put-bench: {n} rows of 512 bf16, view {}: {:.3} ms a step (median of 50)", if keep_view { "kept past the next put" } else { "dropped" }, v[v.len() / 2]);
            }
        }
        return Ok(());
    }
    // `--wob-bench`: Codex's item 4 (2026-11-30) sized before any change: a rank's `wo_b` (MXFP8 [5,120 x 2,048], 10.5
    // MB) at decode widths through MLX's quantized product (production's path) against a resident bf16 copy (21 MB, the
    // dense prompt path's), 43 layers' worth of distinct weights a pass; each pass's time as its increment behind a ~2 ms
    // matrix product in the same evaluation: medians of 15, ms a pass and us a layer.
    if args.iter().any(|a| a == "--wob-bench") {
        use deepseek_v41_mlx::ffi;
        use mlx_rs::{Array, Dtype};
        let (out, inp, layers) = (5120i32, 2048i32, 43usize);
        let mut q = Vec::new();
        let mut dense = Vec::new();
        for _ in 0..layers {
            let w32 = mlx_rs::random::normal::<f32>(&[out, inp], None, None, None)?.multiply(Array::from_slice(&[0.02f32], &[1]))?;
            let (wq, sc) = ffi::quantize_mxfp8(&w32)?;
            let wd = ffi::dequantize_mxfp8(&wq, &sc, Dtype::Bfloat16)?;
            mlx_rs::transforms::eval([&wq, &sc, &wd])?;
            q.push((wq, sc));
            dense.push(wd.t());
        }
        let big_a = mlx_rs::random::normal::<f32>(&[4096, 4096], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        big_a.eval()?;
        let pad16 = std::env::var("DSV41_WOB_PAD").is_ok();
        let widths: Vec<i32> = std::env::var("DSV41_WOB_ROWS").ok().map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or(vec![1, 5, 8, 10, 16]);
        for rows in widths {
            let x = mlx_rs::random::normal::<f32>(&[rows, inp], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            x.eval()?;
            // `DSV41_WOB_PAD`: the bf16 side pads the rows to 16 with zeros first (MLX's matrix product at 16 rows) and
            // keeps the first `rows` of the result
            let pass = |bf16: bool| -> Result<Vec<Array>, Exception> {
                (0..layers).map(|l| if bf16 {
                    if pad16 && rows < 16 {
                        use mlx_rs::ops::indexing::IndexOp;
                        let xp = mlx_rs::ops::concatenate_axis(&[x.clone(), Array::zeros::<f32>(&[16 - rows, inp])?.as_dtype(Dtype::Bfloat16)?], 0)?;
                        Ok(xp.matmul(&dense[l])?.index((0..rows, ..)))
                    } else {
                        x.matmul(&dense[l])
                    }
                } else { ffi::qmm(&x, &q[l].0, &q[l].1, 32, 8, "mxfp8") }).collect()
            };
            let median = |bf16: bool| -> Result<f64, Exception> {
                let once = |with: bool| -> Result<f64, Exception> {
                    let mut outs = vec![big_a.matmul(&big_a)?];
                    if with {
                        outs.extend(pass(bf16)?);
                    }
                    let t = Instant::now();
                    mlx_rs::transforms::eval(outs.iter())?;
                    Ok(t.elapsed().as_secs_f64() * 1e3)
                };
                for _ in 0..3 {
                    once(true)?;
                    once(false)?;
                }
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for _ in 0..15 {
                    a.push(once(true)?);
                    b.push(once(false)?);
                }
                a.sort_by(|x, y| x.partial_cmp(y).expect("a time"));
                b.sort_by(|x, y| x.partial_cmp(y).expect("a time"));
                Ok(a[7] - b[7])
            };
            let (tq, td) = (median(false)?, median(true)?);
            // the two products' values, for the record (the bf16 copy is the dequantized weight: same math, other kernel)
            let (yq, yd) = (ffi::qmm(&x, &q[0].0, &q[0].1, 32, 8, "mxfp8")?, x.matmul(&dense[0])?);
            let diff = yq.as_dtype(Dtype::Float32)?.subtract(yd.as_dtype(Dtype::Float32)?)?.abs()?.max(None)?;
            diff.eval()?;
            println!("wob-bench: {rows} rows: MXFP8 product {tq:.3} ms a pass ({:.1} us a layer, {:.0} GB/s) | bf16 copy {td:.3} ms ({:.1} us a layer, {:.0} GB/s) | largest difference {:.2e}",
                tq * 1e3 / layers as f64, 10.5e6 * layers as f64 / (tq * 1e-3) / 1e9, td * 1e3 / layers as f64, 21.0e6 * layers as f64 / (td * 1e-3) / 1e9, diff.item::<f32>());
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        std::process::exit(0);
    }
    // `--tail-bench`: Codex's item 3 (2026-11-30) measured before any kernel: the draft's Markov tail as
    // `draft_many_len` runs it on the whole-vocabulary path (each position: the Markov embedding of the last pick, its
    // bias over all 129,280 columns from the whole head [129,280 x 256], the logits plus bias, temperature and keyed
    // noise, the confidence product, the best column) for n slots and 3 positions, with random weights of production's
    // shapes. Each part's time is its increment behind a ~2 ms matrix product in the same evaluation (the GPU's own
    // time, as in a draft round where the tail queues behind the stages): medians of 15.
    if args.iter().any(|a| a == "--tail-bench") {
        use mlx_rs::{ops::indexing::IndexOp, Array, Dtype};
        let (v, r, hd, b) = (129280i32, 256i32, 5120i32, 3i32);
        let embed = mlx_rs::random::normal::<f32>(&[v, r], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let head = mlx_rs::random::normal::<f32>(&[v, r], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        let conf = mlx_rs::random::normal::<f32>(&[hd + r, 1], None, None, None)?;
        let big_a = mlx_rs::random::normal::<f32>(&[4096, 4096], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&embed, &head, &conf, &big_a])?;
        let median = |f: &dyn Fn(bool) -> Result<Vec<Array>, Exception>| -> Result<f64, Exception> {
            let once = |tail: bool| -> Result<f64, Exception> {
                let big = big_a.matmul(&big_a)?;
                let mut outs = vec![big];
                if tail {
                    outs.extend(f(true)?);
                }
                let t = Instant::now();
                mlx_rs::transforms::eval(outs.iter())?;
                Ok(t.elapsed().as_secs_f64() * 1e3)
            };
            for _ in 0..3 {
                once(true)?;
                once(false)?;
            }
            let mut with: Vec<f64> = Vec::new();
            let mut without: Vec<f64> = Vec::new();
            for _ in 0..15 {
                with.push(once(true)?);
                without.push(once(false)?);
            }
            with.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
            without.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
            Ok(with[7] - without[7])
        };
        for n in [1i32, 5, 10, 16] {
            let logits = mlx_rs::random::normal::<f32>(&[n * b, v], None, None, None)?;
            let hout = mlx_rs::random::normal::<f32>(&[n * b, hd], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let bias_pre = mlx_rs::random::normal::<f32>(&[n, v], None, None, None)?;
            let lasts: Vec<i32> = (0..n).map(|i| (i * 7919) % v).collect();
            let keys: Vec<Option<u64>> = (0..n * b).map(|i| Some(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1))).collect();
            mlx_rs::transforms::eval([&logits, &hout, &bias_pre])?;
            // parts: 0 the whole tail, 1 without the head products (a fixed bias), 2 the head products alone, 3 the noise alone
            let tail = |part: u8| -> Result<Vec<Array>, Exception> {
                let noise = if part == 0 || part == 1 || part == 3 { Some(deepseek_v41_mlx::noise::rows(&keys, 0, v)?.reshape(&[n, b, v])?) } else { None };
                if part == 3 {
                    return Ok(vec![noise.expect("noise")]);
                }
                let inv_t = Array::from_slice(&vec![1.0f32 / 0.7; n as usize], &[n, 1]);
                let logits3 = logits.reshape(&[n, b, v])?;
                let hout3 = hout.reshape(&[n, b, -1])?;
                let mut cur = Array::from_slice(&lasts, &[n]);
                let mut outs = Vec::new();
                for k in 0..b {
                    let e = embed.take_axis(&cur, 0)?;
                    let bias = if part == 1 { bias_pre.clone() } else { e.matmul(head.t())?.as_dtype(Dtype::Float32)? };
                    if part == 2 {
                        // the head products alone, chained through their own best column so they stay in order
                        let at = mlx_rs::ops::indexing::argmax_axis(&bias.index((.., 0..64)), -1, true)?.as_dtype(Dtype::Int32)?;
                        cur = at.reshape(&[n])?;
                        outs.push(bias.index((.., 0..1)));
                        continue;
                    }
                    let mut row = logits3.index((.., k, ..)).add(&bias)?;
                    if let Some(nz) = &noise {
                        row = row.multiply(&inv_t)?.add(nz.index((.., k, ..)))?;
                    }
                    let c = mlx_rs::ops::concatenate_axis(&[hout3.index((.., k, ..)).as_dtype(Dtype::Float32)?, e.as_dtype(Dtype::Float32)?], -1)?.matmul(&conf)?;
                    let at = mlx_rs::ops::indexing::argmax_axis(&row, -1, true)?.as_dtype(Dtype::Int32)?.add(Array::from_slice(&[0i32], &[1]))?;
                    cur = at.reshape(&[n])?;
                    outs.push(cur.reshape(&[n, 1])?);
                    outs.push(c.reshape(&[n, 1])?);
                }
                Ok(vec![mlx_rs::ops::concatenate_axis(&outs, 1)?])
            };
            let whole = median(&|_| tail(0))?;
            let no_head = median(&|_| tail(1))?;
            let heads = median(&|_| tail(2))?;
            let noise = median(&|_| tail(3))?;
            println!("tail-bench: {n} slots x {b} positions: whole tail {whole:.3} ms | without the head products {no_head:.3} | the head products alone {heads:.3} (read {:.0} MB) | the noise alone {noise:.3}", 3.0 * v as f64 * r as f64 * 2.0 / 1e6);
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        std::process::exit(0);
    }
    // `--pick-bench`: a decode block's index pick alone on random inputs (no model), by context length: the k3 scores
    // of 1-6 rows against every key and the top-k selection at an encoder source (ratio 2) and at the decoder's
    // candidate source (ratio 1, which also chooses 2,048 blocks of 8), then a later decoder layer's scores over those
    // blocks and its pick; medians of 30 timed runs, each evaluated alone
    if args.iter().any(|a| a == "--pick-bench") {
        use mlx_rs::{Array, Dtype};
        let f = deepseek_v41_mlx::attn_fused::FusedAttn::new()?;
        // 24 launches to an evaluation (an evaluation's own round trip is ~0.25 ms), ms a launch: median of 9
        let time = |f: &dyn Fn() -> Result<Array, Exception>| -> Result<f64, Exception> {
            let batch = || -> Result<f64, Exception> {
                let outs: Vec<Array> = (0..24).map(|_| f()).collect::<Result<_, _>>()?;
                let t = Instant::now();
                mlx_rs::transforms::eval(outs.iter())?;
                Ok(t.elapsed().as_secs_f64() * 1e3 / 24.0)
            };
            batch()?;
            let mut v: Vec<f64> = (0..9).map(|_| batch()).collect::<Result<_, _>>()?;
            v.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
            Ok(v[v.len() / 2])
        };
        let g = deepseek_v41_mlx::dec_topk::Geom { k: 512, bs: 8, kb: 2048 };
        let ctxs: Vec<i32> = std::env::var("DSV41_PB_CTX").unwrap_or_else(|_| "57344,163840".into()).split(',').map(|x| x.parse().expect("a context")).collect();
        for &ctx in &ctxs {
            for (ratio, source) in [(2i32, false), (1, true)] {
                let n = ctx / ratio;
                let keys = mlx_rs::random::normal::<f32>(&[n, 128], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
                keys.eval()?;
                let mut line = format!("pick-bench: context {ctx}, ratio {ratio} ({n} keys{}): rows scores + pick ms", if source { ", candidate source" } else { "" });
                let mut after = String::new();
                for rows in [1i32, 2, 3, 4, 6] {
                    let q = mlx_rs::random::normal::<f32>(&[rows, 32, 128], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
                    let iw = mlx_rs::random::normal::<f32>(&[rows, 32], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
                    mlx_rs::transforms::eval([&q, &iw])?;
                    let p0 = ctx;
                    let s_ms = time(&|| Ok(f.idx_score.scores(&q, &iw, &keys, p0, ratio)?.expect("k3 serves these shapes")))?;
                    let sc = f.idx_score.scores(&q, &iw, &keys, p0, ratio)?.expect("k3 serves these shapes");
                    sc.eval()?;
                    let k_ms = time(&|| Ok(f.dec_topk.select(g, &sc, None, p0, ratio, source)?.expect("the pick serves these shapes").0))?;
                    let both = time(&|| Ok(f.dec_topk.select(g, &f.idx_score.scores(&q, &iw, &keys, p0, ratio)?.expect("k3"), None, p0, ratio, source)?.expect("pick").0))?;
                    line.push_str(&format!(" | {rows}: {s_ms:.3} + {k_ms:.3} (one eval {both:.3})"));
                    if source {
                        let (_, blocks) = f.dec_topk.select(g, &sc, None, p0, ratio, true)?.expect("the pick serves these shapes");
                        let cand = blocks.expect("a candidate source's blocks");
                        cand.eval()?;
                        let gs = time(&|| Ok(f.idx_score.scores_gather(&q, &iw, &keys, p0, ratio, &cand)?.expect("the gathered k3 serves these shapes")))?;
                        let gsc = f.idx_score.scores_gather(&q, &iw, &keys, p0, ratio, &cand)?.expect("gathered k3");
                        gsc.eval()?;
                        let gk = time(&|| Ok(f.dec_topk.select(g, &gsc, Some(&cand), p0, ratio, false)?.expect("the gathered pick").0))?;
                        after.push_str(&format!(" | {rows}: {gs:.3} + {gk:.3}"));
                    }
                }
                println!("{line}");
                if source {
                    println!("pick-bench: context {ctx}, a later decoder layer over the source's blocks: rows scores + pick ms{after}");
                }
            }
        }
        return Ok(());
    }
    let usage = "usage: dsv41-rank <model_dir> <engram_consts> <token ids> [--new N] [--layers N] [--alone]";
    let (dir, consts, ids) = (args.get(1).expect(usage), args.get(2).expect(usage), args.get(3).expect(usage));
    let opt = |name: &str, d: usize| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d);
    // `@path`: the ids from that file (a long prompt's ids do not fit an ssh command line)
    let text = match ids.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path).expect("the ids file"),
        None => ids.clone(),
    };
    let ids: Vec<i32> = text.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("a token id")).collect();
    // launcher test hook: `DSV41_FAIL_RANK=r` makes rank r panic before it joins (rank4.sh must end the run at once)
    if let (Ok(f), Ok(r)) = (std::env::var("DSV41_FAIL_RANK"), std::env::var("MLX_RANK")) {
        if f == r {
            panic!("DSV41_FAIL_RANK: rank {r} fails before joining (a launcher test)");
        }
    }
    let group = if args.iter().any(|a| a == "--alone") { None } else { Some(Group::init("jaccl")?) };
    // the launchers (rank4.sh, serve4.sh windows) wait for this line from every rank before trusting a start
    if let Some(g) = &group {
        eprintln!("[group] joined as rank {} of {}", g.rank(), g.size());
    }
    // `--alone --shard-of N` (timing only: the values are wrong): this Mac holds rank 0's shard of an N-rank group and
    // sums with nobody, so many layers fit on one Mac and a step costs what a rank's does without the cross-Mac sum.
    let (rank, size) = group.as_ref().map(|g| (g.rank(), g.size())).unwrap_or((0, opt("--shard-of", 1) as i32));
    let t = Instant::now();
    let model = RankModel::open(dir, consts, rank, size, opt("--layers", 40))?;
    eprintln!("[wired] {}", deepseek_v41_mlx::model::apply_wired_policy());
    eprintln!("[rank {rank}/{size}] resident in {:.1} s", t.elapsed().as_secs_f64());
    // `--chunk-check N`: the prompt read whole against `extend_chunked` in calls of N tokens, with the calls' Engram
    // rows read ahead and (`DSV41_PROMPT_AHEAD=0` being read once a process) read in each call: last-row logits.
    if let Some(n) = args.iter().position(|a| a == "--chunk-check").and_then(|i| args.get(i + 1)).map(|v| v.parse::<usize>().expect("N")) {
        use mlx_rs::ops::indexing::IndexOp;
        let last = |l: &mlx_rs::Array| l.index((l.shape()[0] - 1.., ..)).as_dtype(mlx_rs::Dtype::Float32);
        let t0 = std::time::Instant::now();
        let mut a = model.session();
        let la = last(&model.extend(&mut a, &ids, group.as_ref())?)?;
        la.eval()?;
        let t_whole = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut b = model.session();
        let lb = last(&model.extend_chunked(&mut b, &ids, group.as_ref(), n)?)?;
        lb.eval()?;
        let t_chunked = t1.elapsed().as_secs_f64();
        let t2 = std::time::Instant::now();
        let mut c = model.session();
        let lc = last(&model.extend_chunked(&mut c, &ids, group.as_ref(), n)?)?;
        lc.eval()?;
        let t_again = t2.elapsed().as_secs_f64();
        let cmp = |p: &mlx_rs::Array, q: &mlx_rs::Array| -> Result<(f32, f32), Exception> {
            let d = p.subtract(q)?.abs()?.max(None)?;
            let sc = q.abs()?.max(None)?;
            mlx_rs::transforms::eval([&d, &sc])?;
            Ok((d.item::<f32>(), d.item::<f32>() / sc.item::<f32>()))
        };
        let (d1, r1) = cmp(&lb, &la)?;
        let (d2, r2) = cmp(&lc, &lb)?;
        if rank == 0 {
            println!("chunk check, {} tokens in calls of {n}: whole {t_whole:.2} s, chunked {t_chunked:.2} s, chunked again {t_again:.2} s; chunked vs whole differ by {d1:.3e} ({r1:.2e} of the largest), the two chunked reads by {d2:.3e} ({r2:.2e}); first tokens {} / {} / {}",
                ids.len(), RankModel::greedy(&la)?, RankModel::greedy(&lb)?, RankModel::greedy(&lc)?);
        }
        leave();
    }
    // `--split-check K`: the prompt read whole against read as ids[..K] then (in a clone of that session, as the
    // serving cache does) ids[K..]: the last row's logits compared, then 12 greedy tokens from each
    if let Some(k) = args.iter().position(|a| a == "--split-check").and_then(|i| args.get(i + 1)).map(|v| v.parse::<usize>().expect("K")) {
        let mut a = model.session();
        let la = model.extend(&mut a, &ids, group.as_ref())?;
        let mut b = model.session();
        let _ = model.extend(&mut b, &ids[..k], group.as_ref())?;
        let mut c = b.clone();
        drop(b);
        let lc = model.extend(&mut c, &ids[k..], group.as_ref())?;
        use mlx_rs::ops::indexing::IndexOp;
        let last = |l: &mlx_rs::Array| l.index((l.shape()[0] - 1.., ..)).as_dtype(mlx_rs::Dtype::Float32);
        let (x, y) = (last(&la)?, last(&lc)?);
        let d = x.subtract(&y)?.abs()?.max(None)?;
        let sc = x.abs()?.max(None)?;
        mlx_rs::transforms::eval([&d, &sc])?;
        let (ta, tc) = (RankModel::greedy(&la)?, RankModel::greedy(&lc)?);
        let sorted = mlx_rs::ops::sort(&x.reshape(&[-1])?)?;
        sorted.eval()?;
        let v = sorted.as_slice::<f32>();
        if rank == 0 {
            println!("split at {k} of {}: last-row logits differ by {:.3e} at most ({:.2e} of the largest {:.2}); first tokens {ta} / {tc}; margin of the top two {:.4}", ids.len(), d.item::<f32>(), d.item::<f32>() / sc.item::<f32>(), sc.item::<f32>(), v[v.len() - 1] - v[v.len() - 2]);
        }
        // `DSV41_SPLIT_STEPWISE=1`: also ids[..K] whole then ids[K..] one token a call, and (with
        // `DSV41_SPLIT_ALL_STEPS=1`) every token one a call from the start: the incremental references
        if std::env::var("DSV41_SPLIT_STEPWISE").is_ok() {
            let mut e = model.session();
            let _ = model.extend(&mut e, &ids[..k], group.as_ref())?;
            let mut le = None;
            for &t in &ids[k..] {
                le = Some(model.extend(&mut e, &[t], group.as_ref())?);
            }
            let le = le.expect("a token after K");
            let ze = last(&le)?;
            let cmp = |p: &mlx_rs::Array, q: &mlx_rs::Array| -> Result<(f32, f32), Exception> {
                let d = p.subtract(q)?.abs()?.max(None)?;
                let sc = q.abs()?.max(None)?;
                mlx_rs::transforms::eval([&d, &sc])?;
                Ok((d.item::<f32>(), d.item::<f32>() / sc.item::<f32>()))
            };
            let (d1, r1) = cmp(&y, &ze)?;
            let (d2, r2) = cmp(&x, &ze)?;
            if rank == 0 {
                println!("against ids[..K] whole + ids[K..] one a call: the split differs by {d1:.3e} ({r1:.2e}), the whole read by {d2:.3e} ({r2:.2e}); its first token {}", RankModel::greedy(&le)?);
            }
            if std::env::var("DSV41_SPLIT_ALL_STEPS").is_ok() {
                let mut f = model.session();
                let mut lf = None;
                for &t in ids.iter() {
                    lf = Some(model.extend(&mut f, &[t], group.as_ref())?);
                }
                let zf = last(&lf.expect("tokens"))?;
                let (d3, r3) = cmp(&x, &zf)?;
                let (d4, r4) = cmp(&y, &zf)?;
                let (d5, r5) = cmp(&ze, &zf)?;
                if rank == 0 {
                    println!("against every token one a call: the whole read differs by {d3:.3e} ({r3:.2e}), the split by {d4:.3e} ({r4:.2e}), the split read one a call after K by {d5:.3e} ({r5:.2e})");
                }
            }
        }
        // `DSV41_SPLIT_TWICE=1`: the whole read again in a fresh session (four Macs: the large sums' order varies,
        // so this is the spread two identical reads show)
        if std::env::var("DSV41_SPLIT_TWICE").is_ok() {
            let mut g = model.session();
            let lg = model.extend(&mut g, &ids, group.as_ref())?;
            let w = last(&lg)?;
            let d = x.subtract(&w)?.abs()?.max(None)?;
            mlx_rs::transforms::eval([&d])?;
            if rank == 0 {
                println!("the whole read twice: differ by {:.3e} ({:.2e} of the largest); first tokens {ta} / {}", d.item::<f32>(), d.item::<f32>() / sc.item::<f32>(), RankModel::greedy(&lg)?);
            }
        }
        let (mut ga, mut gc) = (vec![ta], vec![tc]);
        for _ in 0..11 {
            let na = model.next_token(&mut a, &[*ga.last().expect("a")], group.as_ref())?;
            ga.push(na);
            let nc = model.next_token(&mut c, &[*gc.last().expect("c")], group.as_ref())?;
            gc.push(nc);
        }
        if rank == 0 {
            let first = ga.iter().zip(&gc).position(|(p, q)| p != q);
            println!("12 greedy tokens: {}", match first { None => "the same".to_string(), Some(i) => format!("part at token {i}") });
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--draft-bench N` (with DSV41_DSPARK=1): N drafts on a session that read the prompt, each timed whole and by its
    // final wait (the rest is building the graph on the host), the graph tallied (DSV41_GRAPH_COUNT=1)
    if let Some(n) = args.iter().position(|a| a == "--draft-bench").and_then(|i| args.get(i + 1)).map(|v| v.parse::<usize>().expect("N")) {
        use deepseek_v41_mlx::model::{Batch, Sampling, DRAFT_NS};
        let mut batch = Batch::new(&model, 2)?;
        let mut s = model.session();
        let first = model.extend(&mut s, &ids, group.as_ref())?;
        let t0 = RankModel::greedy(&first)?;
        batch.enter(&model, 0, &mut s)?;
        let sampling = Sampling { temperature: std::env::var("DSV41_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0), seed: 7 };
        for _ in 0..5 {
            model.draft_with(&batch, 0, s.position, t0, &sampling, group.as_ref())?;
        }
        for a in &DRAFT_NS {
            a.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let _ = deepseek_v41_mlx::model::graph_count::report();
        let t = Instant::now();
        for _ in 0..n {
            model.draft_with(&batch, 0, s.position, t0, &sampling, group.as_ref())?;
        }
        let wall = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        let ld = |k: usize| DRAFT_NS[k].load(std::sync::atomic::Ordering::Relaxed) as f64;
        if rank == 0 {
            println!("{n} drafts: {wall:.2} ms each (wall); inside draft_with {:.2} ms, of it the final wait {:.2} ms (building on the host {:.2} ms)", ld(0) / 1e6 / ld(2), ld(1) / 1e6 / ld(2), (ld(0) - ld(1)) / 1e6 / ld(2));
            if let Some(r) = deepseek_v41_mlx::model::graph_count::report() {
                println!("graph over the {n} drafts: {}", r.chars().take(1500).collect::<String>());
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `DSV41_TIMELINE_LAYERS=1`: the first trial's phases (its decode steps too) carry layer numbers, as later trials' do
    deepseek_v41_mlx::model::timeline::set_layers_marked(std::env::var("DSV41_TIMELINE_LAYERS").is_ok());
    let mut s = model.session();
    let t = Instant::now();
    // `DSV41_PROMPT_CHUNK=n`: the trials read their prompts in calls of n tokens (`extend_chunked`); 0 or unset: one call
    // the server's calls (16,384 tokens; 0: one call): a 160K prompt read in one call left 131 GB active and 96 GB
    // parked on each Mac and the decode timings after it stalled (windows 124-126, 2026-11-29)
    let chunk: usize = std::env::var("DSV41_PROMPT_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(16_384);
    let mut next = RankModel::greedy(&model.extend_chunked(&mut s, &ids, group.as_ref(), chunk)?)?;
    let read = t.elapsed().as_secs_f64();
    let mut out = vec![next];
    let t = Instant::now();
    // `--sessions N`: N sessions decode together on `step_many` (each prompt is the ids rotated by 97 x its number, so
    // the contexts differ and the rows do not share experts by construction); `--check-batch` runs session 0 alone the
    // same number of steps on `next_token` and compares its tokens.
    // `--logit-check`: the first batched step's logits of a session, (a) alone in a batch of one, (b) in a batch of
    // four identical sessions, (c) and (d) in two batches of four whose other three sessions differ: (c) = (d) bit for
    // bit means no session's rows leak into another's; (a) against (b) is what the batch's wider launches change.
    if args.iter().any(|a| a == "--logit-check") {
        let rot = |k: usize| {
            let mut p = ids.clone();
            p.rotate_left((97 * k) % ids.len());
            p
        };
        let run = |which: &[usize]| -> Result<mlx_rs::Array, Exception> {
            let mut ss: Vec<_> = which.iter().map(|_| model.session()).collect();
            let mut first = Vec::new();
            for (s, &k) in ss.iter_mut().zip(which) {
                first.push(RankModel::greedy(&model.extend(s, &rot(k), group.as_ref())?)?);
            }
            let (l, trace) = model.step_many_traced(&mut ss, &first, group.as_ref())?;
            let l = l.as_dtype(mlx_rs::Dtype::Float32)?;
            l.eval()?;
            for t in &trace {
                t.eval()?;
            }
            TRACES.with(|v| v.borrow_mut().push(trace));
            Ok(l)
        };
        use mlx_rs::ops::indexing::IndexOp;
        let a = run(&[0])?;
        let b = run(&[0, 0, 0, 0])?;
        let c = run(&[0, 1, 2, 3])?;
        let d = run(&[0, 4, 5, 6])?;
        let row = |x: &mlx_rs::Array| x.index((0..1, ..)).reshape(&[-1]).expect("row 0");
        let (a0, b0, c0, d0) = (row(&a), row(&b), row(&c), row(&d));
        let report = |name: &str, x: &mlx_rs::Array, y: &mlx_rs::Array| -> Result<(), Exception> {
            let diff = x.subtract(y)?.abs()?.max(None)?;
            let scale = x.abs()?.max(None)?;
            let ne = x.ne(y)?.as_dtype(mlx_rs::Dtype::Int32)?.sum(None)?;
            mlx_rs::transforms::eval([&diff, &scale, &ne])?;
            println!("{name}: {} of {} logits differ, largest {:.3e} ({:.2e} of the largest logit)", ne.item::<i32>(), x.size(), diff.item::<f32>(), diff.item::<f32>() / scale.item::<f32>());
            Ok(())
        };
        if rank == 0 {
            report("batch of one vs four identical", &a0, &b0)?;
            report("batch of one vs four different", &a0, &c0)?;
            report("two batches of four, same row 0, other rows differ", &c0, &d0)?;
            TRACES.with(|v| -> Result<(), Exception> {
                let v = v.borrow();
                let mut line = String::new();
                for (layer, (x, y)) in v[0].iter().zip(&v[1]).enumerate() {
                    let d = x.subtract(y)?.abs()?.max(None)?;
                    let sc = x.abs()?.max(None)?;
                    mlx_rs::transforms::eval([&d, &sc])?;
                    line.push_str(&format!(" {layer}:{:.1e}", d.item::<f32>() / sc.item::<f32>()));
                }
                println!("stream of row 0 after each layer, batch of one vs four identical (relative to its largest value):{line}");
                Ok(())
            })?;
            let s = mlx_rs::ops::sort_axis(&a0, -1)?;
            s.eval()?;
            let v = s.as_slice::<f32>();
            println!("row 0 alone: top logit {:.4}, second {:.4} (margin {:.4})", v[v.len() - 1], v[v.len() - 2], v[v.len() - 1] - v[v.len() - 2]);
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--stacked-check N`: N sessions (rotated prompts) decode `--new` tokens on the per-session batch and, from fresh
    // sessions, on the stacked batch: the two must give the same tokens, session for session.
    if std::env::var("DSV41_PROMPT_PROFILE").is_ok() && rank == 0 {
        // printed after the prompt below (see the `prompt of` line)
    }
    // `--dspark`: greedy DSpark rounds for `--new` tokens after the prompt (DSV41_DSPARK=1), then the same number of
    // tokens decoded a row at a time from a fresh session; prints both rates, the acceptance and where the texts part.
    if args.iter().any(|a| a == "--dspark") {
        use deepseek_v41_mlx::model::Batch;
        let want = opt("--new", 64);
        // `DSV41_TEMP=t DSV41_SEED=n`: sampled (keyed) instead of greedy, the plain reference with the same keys
        let sampling = deepseek_v41_mlx::model::Sampling {
            temperature: std::env::var("DSV41_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            seed: std::env::var("DSV41_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7),
        };
        let mut batch = Batch::new(&model, 2)?;
        let mut s = model.session();
        let first = model.extend_chunked(&mut s, &ids, group.as_ref(), chunk)?;
        let t0 = model.sample_of(&first, &sampling, &[s.position], group.as_ref())?[0];
        batch.enter(&model, 0, &mut s)?;
        if std::env::var("DSV41_DSPARK_COLD").is_err() {
            model.warm_rounds(&mut batch, 0, &mut s, t0, group.as_ref())?;
        }
        let (mut out, mut t1, mut rounds, mut acc) = (vec![t0], t0, 0usize, 0usize);
        let mut pol = deepseek_v41_mlx::model::RoundPolicy { fixed: std::env::var("DSV41_DSPARK_FIXED").is_ok(), ..Default::default() };
        let mut t_start: Option<Instant> = None;
        let mut warm_tokens = 0;
        // a server stops at end-of-text (token 1): so does this run, unless DSV41_PAST_EOS=1
        let past_eos = std::env::var("DSV41_PAST_EOS").is_ok();
        // `DSV41_DSPARK_ALT=<server switch>`: the switch off and on by turns of 20 rounds (every rank at the same round),
        // each setting's rounds timed apart: (rounds, tokens, seconds, ROUND_NS parts)
        let alt = std::env::var("DSV41_DSPARK_ALT").ok();
        let mut by_cfg = [(0usize, 0usize, 0f64, [0u64; 3]); 2];
        while out.len() < want && (past_eos || !out.contains(&1)) {
            if rounds == 2 {
                t_start = Some(Instant::now());
                warm_tokens = out.len();
                for a in deepseek_v41_mlx::model::ROUND_NS.iter().chain(deepseek_v41_mlx::model::LONE_NS.iter()).chain(deepseek_v41_mlx::model::DRAFT_NS.iter()).chain(deepseek_v41_mlx::model::TIMES.iter()) {
                    a.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let cfg = match &alt {
                Some(name) => {
                    let c = (rounds / 20) % 2;
                    if rounds % 20 == 0 && !deepseek_v41_mlx::serve::set_switch(name, c as i64) {
                        return Err(Exception::custom(format!("DSV41_DSPARK_ALT: no switch {name}")));
                    }
                    c
                }
                None => 0,
            };
            let ns0: Vec<u64> = deepseek_v41_mlx::model::ROUND_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
            let tr = Instant::now();
            let (toks, a) = model.dspark_round_with(&mut batch, 0, &mut s, t1, &mut pol, &sampling, group.as_ref())?;
            if rounds >= 2 {
                let e = &mut by_cfg[cfg];
                e.0 += 1;
                e.1 += toks.len();
                e.2 += tr.elapsed().as_secs_f64();
                for (i, a) in deepseek_v41_mlx::model::ROUND_NS.iter().enumerate() {
                    e.3[i] += a.load(std::sync::atomic::Ordering::Relaxed) - ns0[i];
                }
            }
            rounds += 1;
            acc += a;
            let toks: Vec<i32> = if past_eos { toks } else { toks.iter().take_while(|&&t| t != 1).copied().chain(toks.iter().copied().find(|&t| t == 1)).collect() };
            out.extend_from_slice(&toks);
            t1 = *toks.last().expect("a token");
        }
        let ds_rate = t_start.map(|t| (out.len() - warm_tokens) as f64 / t.elapsed().as_secs_f64()).unwrap_or(0.0);
        if let (Some(name), 0) = (&alt, rank) {
            for (c, e) in by_cfg.iter().enumerate() {
                let n = e.0.max(1) as f64;
                println!("dspark-alt: {name}={c}: {} rounds, {:.3} tokens a round, {:.2} ms a round (draft {:.2}, verify {:.2}, rollback+commit {:.2}), {:.1} tok/s",
                    e.0, e.1 as f64 / n, e.2 * 1e3 / n, e.3[0] as f64 / 1e6 / n, e.3[1] as f64 / 1e6 / n, e.3[2] as f64 / 1e6 / n, e.1 as f64 / e.2.max(1e-9));
            }
        }
        // the plain reference on the same stacked path (`DSV41_DSPARK_NOPLAIN=1`: none, for timing labs)
        let noplain = std::env::var("DSV41_DSPARK_NOPLAIN").is_ok();
        deepseek_v41_mlx::model::timeline::mark("plain reference");
        let mut p = model.session();
        if noplain {
            p.position = 0;
        }
        let p0 = if noplain {
            out[0]
        } else {
            let pf = model.extend_chunked(&mut p, &ids, group.as_ref(), chunk)?;
            let p0 = model.sample_of(&pf, &sampling, &[p.position], group.as_ref())?[0];
            batch.enter(&model, 1, &mut p)?;
            p0
        };
        let mut plain = if noplain { out.clone() } else { vec![p0] };
        let mut one = [p];
        let mut tp: Option<Instant> = None;
        while !noplain && plain.len() < out.len() && (past_eos || !plain.contains(&1)) {
            if plain.len() == 9 {
                tp = Some(Instant::now());
            }
            let lg = model.step_batch_logits(&mut batch, &[1], &mut one, &[*plain.last().expect("a token")], group.as_ref())?;
            let nxt = model.sample_of(&lg, &sampling, &[one[0].position], group.as_ref())?;
            plain.push(nxt[0]);
        }
        let plain_rate = tp.map(|t| (plain.len() - 9) as f64 / t.elapsed().as_secs_f64()).unwrap_or(0.0);
        if rank == 0 {
            let first = out.iter().zip(&plain).position(|(a, b)| a != b);
            println!("dspark: {} tokens in {rounds} rounds, {:.2} drafts accepted a round ({:.2} tokens a round), {:.1} tok/s after 2 rounds; plain {:.1} tok/s", out.len(), acc as f64 / rounds as f64, out.len() as f64 / rounds as f64, ds_rate, plain_rate);
            let r = (rounds - 2).max(1) as f64;
            let ms: Vec<String> = ["draft", "verify", "rollback+commit"].iter().zip(&deepseek_v41_mlx::model::ROUND_NS).map(|(n, a)| format!("{n} {:.2}", a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / r)).collect();
            println!("dspark: ms a round after 2 rounds: {}", ms.join(", "));
            let l = |i: usize| deepseek_v41_mlx::model::LONE_NS[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / r;
            let dn = deepseek_v41_mlx::model::DRAFT_NS[2].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
            let d = |i: usize| deepseek_v41_mlx::model::DRAFT_NS[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / dn;
            println!("dspark: host parts a round: draft decision gather {:.3}, verify width gather {:.3}, verify snapshot + graph {:.3}, verify wait + sampling {:.3} ms; a draft {:.3} ms of which its readback {:.3} ms; Engram wait {:.3} ms a round",
                l(0), l(2), l(3), l(4), d(0), d(1), deepseek_v41_mlx::model::TIMES[4].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / r);
            println!("dspark: policy: {} of {rounds} rounds drafted, {} drafts verified, {} accepted ({:.1} predicted), verify cost plain {:.1} ms + {:.1} ms a draft row, draft {:.1} ms", pol.drafted, pol.verified, pol.accepted, pol.predicted, pol.cost.plain_ms(1), pol.cost.row_ms(), pol.draft_ms);
            println!("dspark: texts {}", match first { None => "the same".to_string(), Some(i) => format!("part at token {i}") });
            println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--block-cost`: a verify block of 1 to 6 rows on the stacked path, each timed 12 times (rolled back to nothing
    // kept after each, so every block reads the same state), median ms by rows (after one untimed pass of each width).
    // `--group-logit-check`: the group verify's rows on the batch's stacked state (4 sessions, rotated prompts, blocks of
    // 1 / 3 / 2 / 4 rows): (a) all four; (b) the same with session 3's block changed: sessions 0-2's rows must be bit for
    // bit (a)'s, no session reading another's rows; (c) session 0 alone: its rows against (a)'s (the batched launches).
    // Every block rolled back after it. On one Mac (a tensor group's sums are not order-stable run to run).
    if args.iter().any(|a| a == "--group-logit-check") {
        use deepseek_v41_mlx::model::Batch;
        // `DSV41_GLC_LENS=1,3,2,4` (the default): the sessions' block lengths; then every session in the group against
        // its plain decode calls
        let lens: Vec<usize> = std::env::var("DSV41_GLC_LENS").unwrap_or_else(|_| "1,3,2,4".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
        let n = lens.len();
        let rot = |k: usize| {
            let mut p = ids.clone();
            p.rotate_left((97 * k) % ids.len());
            p
        };
        let mut batch = Batch::new(&model, n as i32)?;
        let (mut ss, mut t0s, mut outside) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..n {
            let mut s = model.session();
            let t = RankModel::greedy(&model.extend_chunked(&mut s, &rot(k), group.as_ref(), chunk)?)?;
            // the plain reference's copy, before the batch takes the session's window rows into its rings
            outside.push(s.clone());
            batch.enter(&model, k as i32, &mut s)?;
            ss.push(s);
            t0s.push(t);
        }
        let targets: Vec<usize> = model.dspark.as_ref().map(|d| d.targets.clone()).unwrap_or_default();
        let block = |k: usize, salt: i32| -> Vec<i32> { (0..lens[k] as i32).map(|j| if j == 0 { t0s[k] } else { 2000 + salt + 97 * j + 13 * k as i32 }).collect() };
        let a_blocks: Vec<Vec<i32>> = (0..n).map(|k| block(k, 0)).collect();
        let mut b_blocks = a_blocks.clone();
        if n == 4 {
            b_blocks[3] = block(3, 5000);
            b_blocks[3][0] = t0s[3] + 1;
        }
        let mut run = |blocks: &[Vec<i32>], which: &[usize]| -> Result<mlx_rs::Array, Exception> {
            let slots: Vec<i32> = which.iter().map(|&k| k as i32).collect();
            let mut sess: Vec<_> = which.iter().map(|&k| ss[k].clone()).collect();
            let snaps: Vec<_> = sess.iter().map(|s| batch.snapshot(s)).collect();
            let bl: Vec<Vec<i32>> = which.iter().map(|&k| blocks[k].clone()).collect();
            let (logits, _) = model.step_block(&mut batch, &slots, &mut sess, &bl, &targets, group.as_ref())?;
            let l = logits.as_dtype(mlx_rs::Dtype::Float32)?;
            l.eval()?;
            for (i, &k) in which.iter().enumerate() {
                batch.rollback(&model, k as i32, &mut sess[i], &snaps[i], &bl[i], 0)?;
            }
            Ok(l)
        };
        use mlx_rs::ops::indexing::IndexOp;
        let all: Vec<usize> = (0..n).collect();
        let la = run(&a_blocks, &all)?;
        let lb = if n == 4 { run(&b_blocks, &all)? } else { la.clone() };
        let lc = run(&a_blocks, &[0])?;
        let r012 = if n == 4 { (lens[0] + lens[1] + lens[2]) as i32 } else { lens[0] as i32 };
        let cmp = |x: &mlx_rs::Array, y: &mlx_rs::Array| -> Result<(f32, f32), Exception> {
            let d = x.subtract(y)?.abs()?.max(None)?;
            let sc = y.abs()?.max(None)?;
            mlx_rs::transforms::eval([&d, &sc])?;
            Ok((d.item::<f32>(), d.item::<f32>() / sc.item::<f32>()))
        };
        let (d_ab, r_ab) = cmp(&la.index((..r012, ..)), &lb.index((..r012, ..)))?;
        let (d_ac, r_ac) = cmp(&la.index((..lens[0] as i32, ..)), &lc)?;
        // (d) the plain reference: each block's tokens a decode call at a time on a clone of the session (no batch)
        let plain = |k: usize| -> Result<mlx_rs::Array, Exception> {
            let mut c = outside[k].clone();
            let mut rows = Vec::new();
            for &t in &a_blocks[k] {
                rows.push(model.extend(&mut c, &[t], group.as_ref())?.as_dtype(mlx_rs::Dtype::Float32)?);
            }
            Ok(mlx_rs::ops::concatenate_axis(&rows, 0)?)
        };
        let l1c = run(&a_blocks, &[1])?;
        let (p0, p1) = (plain(0)?, plain(1)?);
        let (o0, o1) = (lens[0] as i32, (lens[0] + lens[1]) as i32);
        let (d_a0, r_a0) = cmp(&la.index((..o0, ..)), &p0)?;
        let (d_c0, r_c0) = cmp(&lc, &p0)?;
        let (d_a1, r_a1) = cmp(&la.index((o0..o1, ..)), &p1)?;
        let (d_c1, r_c1) = cmp(&l1c, &p1)?;
        // every session's rows in the group against its plain decode calls
        let mut per = String::new();
        let mut off = 0i32;
        for k in 0..n {
            let len = lens[k] as i32;
            let pk = plain(k)?;
            let (_, rk) = cmp(&la.index((off..off + len, ..)), &pk)?;
            per.push_str(&format!(" s{k}({len}):{rk:.1e}"));
            off += len;
        }
        if rank == 0 {
            println!("group-logit-check: lens {lens:?}: each session in the group against plain decode (of the largest):{per}");
            println!("group-logit-check: sessions 0-2 with session 3's block changed: rows differ by {d_ab:.3e} ({r_ab:.2e} of the largest); session 0 alone against in the group: {d_ac:.3e} ({r_ac:.2e})");
            println!("group-logit-check: against plain decode calls: session 0 (1 row) in the group {r_a0:.2e}, alone {r_c0:.2e}; session 1 (3 rows) in the group {r_a1:.2e}, alone {r_c1:.2e} (of the largest; {d_a0:.2e} {d_c0:.2e} {d_a1:.2e} {d_c1:.2e} absolute)");
        }
        // what must hold exactly: no session reads another's rows (sessions 0-2 unchanged when session 3's block
        // changes), and a session alone on the stacked path is plain decode calls bit for bit; a group's rows against
        // plain decode differ by the batched launches' rounding and are reported, not checked
        let leak = d_ab > 0.0;
        let alone = d_c0 > 0.0 || d_c1 > 0.0;
        if rank == 0 {
            println!("group-logit-check: {}{}{}", if leak || alone { "FAIL" } else { "PASS (no leakage; a session alone equals plain decode calls)" },
                if leak { " (a session's rows changed with another session's block)" } else { "" }, if alone { " (a session alone differs from plain decode calls)" } else { "" });
        }
        leave_with(if leak || alone { 1 } else { 0 })
    }
    // `--keep-check`: verify blocks that keep part of their rows, against reading the kept tokens a row at a time
    // (run with DSV41_WO_A_NAX=0: the stacked rows are then exact whatever the launch's rows). Four sessions' true next
    // tokens (single-row steps in another batch) go in as ONE `step_block` of 6 / 4 / 3 / 3 rows keeping 3 / 3 / 3 / 1,
    // rolled back and committed as a group round does (`commit_main_many`); the references read those 3 / 3 / 3 / 1
    // tokens a row at a time (each step's main row committed). Then both decode one more token. Every session's state,
    // its rings (window and stage rings of main rows) and its next logits must be bit-identical.
    if args.iter().any(|a| a == "--keep-check") {
        use deepseek_v41_mlx::model::Batch;
        use mlx_rs::ops::indexing::IndexOp;
        let rot = |k: usize| {
            let mut p = ids.clone();
            p.rotate_left((97 * k) % ids.len());
            p
        };
        let targets: Vec<usize> = model.dspark.as_ref().map(|d| d.targets.clone()).unwrap_or_default();
        // `DSV41_KC_LENS` / `DSV41_KC_KEEPS` (four each): the blocks and what they keep; 16 rows in all take MLX's
        // split-K products on the matrix units in some projections (from 8 rows where M x N >= 16384), so an exact
        // comparison wants 8 rows or fewer (3,2,2,1 keeping 2,1,2,1)
        let four = |k: &str, d: [usize; 4]| -> [usize; 4] {
            let v: Vec<usize> = std::env::var(k).ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
            if v.len() == 4 { [v[0], v[1], v[2], v[3]] } else { d }
        };
        let (lens, keeps) = (four("DSV41_KC_LENS", [6, 4, 3, 3]), four("DSV41_KC_KEEPS", [3, 3, 3, 1]));
        let mut base = Vec::new();
        let mut firsts = Vec::new();
        for k in 0..4 {
            let mut s = model.session();
            firsts.push(RankModel::greedy(&model.extend_chunked(&mut s, &rot(k), group.as_ref(), chunk)?)?);
            base.push(s);
        }
        // the true next tokens: single-row steps in a batch of their own
        let mut gb = Batch::new(&model, 4)?;
        let mut gs: Vec<_> = base.iter().cloned().collect();
        for (k, s) in gs.iter_mut().enumerate() {
            gb.enter(&model, k as i32, s)?;
        }
        let mut toks: Vec<Vec<i32>> = firsts.iter().map(|&t| vec![t]).collect();
        for _ in 0..6 {
            let cur: Vec<Vec<i32>> = toks.iter().map(|t| vec![*t.last().expect("a token")]).collect();
            let (lg, _) = model.step_block(&mut gb, &[0, 1, 2, 3], &mut gs, &cur, &targets, group.as_ref())?;
            let best = model.best_of(&lg, group.as_ref())?;
            for k in 0..4 {
                toks[k].push(best[k]);
            }
        }
        // slots 0-3 the references, 4-7 the blocks
        let mut b = Batch::new(&model, 8)?;
        let mut refs: Vec<_> = base.iter().cloned().collect();
        let mut tests: Vec<_> = base.iter().cloned().collect();
        for k in 0..4 {
            b.enter(&model, k as i32, &mut refs[k])?;
            b.enter(&model, 4 + k as i32, &mut tests[k])?;
        }
        // the references: the kept tokens a row at a time, each step's main row committed
        for step in 0..*keeps.iter().max().expect("four") {
            let live: Vec<usize> = (0..4).filter(|&k| step < keeps[k]).collect();
            let slots: Vec<i32> = live.iter().map(|&k| k as i32).collect();
            let mut ss: Vec<_> = live.iter().map(|&k| refs[k].clone()).collect();
            let pos: Vec<i32> = ss.iter().map(|s| s.position).collect();
            let cur: Vec<Vec<i32>> = live.iter().map(|&k| vec![toks[k][step]]).collect();
            let (_, mh) = model.step_block(&mut b, &slots, &mut ss, &cur, &targets, group.as_ref())?;
            if let Some(mh) = mh {
                let items: Vec<(i32, i32, mlx_rs::Array)> = (0..live.len()).map(|i| (slots[i], pos[i], mh.index((i as i32..i as i32 + 1, ..)))).collect();
                b.commit_main_many(&model, &items)?;
            }
            for (i, &k) in live.iter().enumerate() {
                refs[k] = ss[i].clone();
            }
        }
        // the blocks: one step_block for all four, each rolled back to its keep, the kept main rows committed together
        let slots: Vec<i32> = (4..8).collect();
        let snaps: Vec<_> = tests.iter().map(|s| b.snapshot(s)).collect();
        let pos: Vec<i32> = tests.iter().map(|s| s.position).collect();
        let blocks: Vec<Vec<i32>> = (0..4).map(|k| toks[k][..lens[k]].to_vec()).collect();
        let (_, mh) = model.step_block(&mut b, &slots, &mut tests, &blocks, &targets, group.as_ref())?;
        // as a group round commits: every block row's ring rows made right behind the verify (the default early
        // commit), then the kept ones scattered; `DSV41_COMMIT_LATE=1` checks the late path (`commit_main_many`)
        let prepared = match &mh {
            Some(m) if !deepseek_v41_mlx::model::commit_late() => {
                let at: Vec<i32> = (0..4).flat_map(|k| { let p = pos[k]; (0..lens[k] as i32).map(move |j| p + j) }).collect();
                Some(b.commit_prepare_at(&model, &at, m)?)
            }
            _ => None,
        };
        let (mut commits, mut kept) = (Vec::new(), Vec::new());
        let mut off = 0i32;
        for k in 0..4 {
            if keeps[k] < lens[k] {
                b.rollback(&model, slots[k], &mut tests[k], &snaps[k], &blocks[k], keeps[k])?;
            }
            if let Some(mh) = &mh {
                commits.push((slots[k], pos[k], mh.index((off..off + keeps[k] as i32, ..))));
            }
            kept.push((slots[k], pos[k], off, keeps[k] as i32));
            off += lens[k] as i32;
        }
        match &prepared {
            Some(p) => b.commit_prepared_many(&model, p, &kept)?,
            None => b.commit_main_many(&model, &commits)?,
        }
        if rank == 0 {
            println!("keep-check: the blocks' main rows committed {}", if prepared.is_some() { "early (prepared behind the verify)" } else { "late (commit_main_many)" });
        }
        // fail closed: any state row, ring row or next logit that differs (the comparison lines name what differs)
        let mut bad = false;
        for k in 0..4 {
            let lines: Vec<String> = b.compare(&model, k as i32, &refs[k], 4 + k as i32, &tests[k])?.into_iter().chain(b.compare_rings(&model, k as i32, 4 + k as i32, refs[k].position)?).collect();
            for line in &lines {
                let differs = line.split("differing ").skip(1).any(|t| !t.starts_with("0 "))
                    || (line.contains("layers differ") && !line.contains(": 0 layers"))
                    || (line.contains("rows differ (") && !line.contains(": 0 rows"))
                    || line.contains("history same false")
                    || line.contains("shapes")
                    || line.contains("one missing");
                bad |= differs;
            }
            if rank == 0 {
                println!("keep-check session {k} (block of {}, keeps {}):", lens[k], keeps[k]);
                for line in &lines {
                    println!("  {line}");
                }
            }
        }
        // one more token for all eight: the next logits must agree, session for session
        let all: Vec<i32> = (0..8).collect();
        let mut ss: Vec<_> = refs.iter().cloned().chain(tests.iter().cloned()).collect();
        let cur: Vec<Vec<i32>> = (0..8).map(|i| vec![toks[i % 4][keeps[i % 4]]]).collect();
        let (lg, _) = model.step_block(&mut b, &all, &mut ss, &cur, &targets, group.as_ref())?;
        let lg = lg.as_dtype(mlx_rs::Dtype::Float32)?;
        for k in 0..4 {
            let d = lg.index((k as i32..k as i32 + 1, ..)).subtract(lg.index((4 + k as i32..5 + k as i32, ..)))?.abs()?.max(None)?;
            d.eval()?;
            if rank == 0 {
                println!("keep-check session {k}: next logits, block against rows, largest difference {:.3e}", d.item::<f32>());
            }
            bad |= d.item::<f32>() > 0.0;
        }
        if rank == 0 {
            println!("keep-check: {}", if bad { "FAIL" } else { "PASS (every state row, ring row and next logit bit-identical)" });
        }
        leave_with(if bad { 1 } else { 0 })
    }
    // `--stacked-diff`: session A's verify row alone in a batch against the same state beside three other sessions in
    // another batch (`step_block`, one row each, then two rows each): A's stream after every layer, relative to its
    // largest value; the first layer that differs is where a launch's result for a row depends on the other rows.
    if args.iter().any(|a| a == "--stacked-diff") {
        use deepseek_v41_mlx::model::Batch;
        let rot = |k: usize| {
            let mut p = ids.clone();
            p.rotate_left((97 * k) % ids.len());
            p
        };
        let targets: Vec<usize> = model.dspark.as_ref().map(|d| d.targets.clone()).unwrap_or_default();
        let mut s0 = model.session();
        let t0 = RankModel::greedy(&model.extend_chunked(&mut s0, &rot(0), group.as_ref(), chunk)?)?;
        let mut others = Vec::new();
        let mut lasts = Vec::new();
        for k in 1..4 {
            let mut s = model.session();
            lasts.push(RankModel::greedy(&model.extend_chunked(&mut s, &rot(k), group.as_ref(), chunk)?)?);
            others.push(s);
        }
        for rows in [1usize, 2] {
            let mut b1 = Batch::new(&model, 1)?;
            let mut a = s0.clone();
            b1.enter(&model, 0, &mut a)?;
            let mut b4 = Batch::new(&model, 4)?;
            let mut four = vec![s0.clone()];
            four.extend(others.iter().cloned());
            for (k, s) in four.iter_mut().enumerate() {
                b4.enter(&model, k as i32, s)?;
            }
            let blk = |t: i32| vec![t; rows];
            RankModel::trace_begin();
            let (l1, _) = model.step_block(&mut b1, &[0], std::slice::from_mut(&mut a), &[blk(t0)], &targets, group.as_ref())?;
            let tr1 = RankModel::trace_take();
            RankModel::trace_begin();
            let blocks: Vec<Vec<i32>> = std::iter::once(blk(t0)).chain(lasts.iter().map(|&t| blk(t))).collect();
            let (l4, _) = model.step_block(&mut b4, &[0, 1, 2, 3], &mut four, &blocks, &targets, group.as_ref())?;
            let tr4 = RankModel::trace_take();
            use mlx_rs::ops::indexing::IndexOp;
            let (x, y) = (l1.index((0..1, ..)).as_dtype(mlx_rs::Dtype::Float32)?, l4.index((0..1, ..)).as_dtype(mlx_rs::Dtype::Float32)?);
            let d = x.subtract(&y)?.abs()?.max(None)?;
            let sc = x.abs()?.max(None)?;
            mlx_rs::transforms::eval([&d, &sc])?;
            let mut line = String::new();
            // layer 0's stages first (stream in, its mixes, q, kv, attention out, block out), then every layer's stream
            let names = ["in", "pre", "q", "kv", "acc", "m", "l", "wo_a", "attn", "L0out"];
            for (i, (p, q)) in tr1.iter().zip(&tr4).enumerate() {
                let dd = p.subtract(q)?.abs()?.max(None)?;
                let ss = p.abs()?.max(None)?;
                mlx_rs::transforms::eval([&dd, &ss])?;
                let label = if i < names.len() { names[i].to_string() } else { format!("{}", i - names.len()) };
                line.push_str(&format!(" {label}:{:.1e}", dd.item::<f32>() / ss.item::<f32>()));
            }
            if rank == 0 {
                println!("stacked-diff, {rows} row(s) a session: A's logits alone vs beside three others: largest difference {:.3e} ({:.2e} of the largest)", d.item::<f32>(), d.item::<f32>() / sc.item::<f32>());
                println!("stacked-diff, {rows} row(s): A's stream after each layer:{line}");
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--draft-many-check N`: N sessions (rotated prompts) after a few plain batched steps; the batched drafter
    // (`draft_many_len`, one stage pass for all) against each session drafted alone by it, at blocks of 2 and of the
    // whole block, greedy and keyed (T=1); and a slot alone at the whole block against `draft_with` (the lone drafter).
    if let Some(nn) = args.iter().position(|a| a == "--draft-many-check").and_then(|i| args.get(i + 1)).map(|v| v.parse::<usize>().expect("N")) {
        use deepseek_v41_mlx::model::{Batch, Sampling};
        let ds_block = model.dspark.as_ref().map(|d| d.block).unwrap_or(5);
        let rot = |k: usize| {
            let mut p = ids.clone();
            p.rotate_left((97 * k) % ids.len());
            p
        };
        let mut batch = Batch::new(&model, nn as i32)?;
        let (mut ss, mut lasts) = (Vec::new(), Vec::new());
        for k in 0..nn {
            let mut s = model.session();
            let t = RankModel::greedy(&model.extend_chunked(&mut s, &rot(k), group.as_ref(), chunk)?)?;
            batch.enter(&model, k as i32, &mut s)?;
            ss.push(s);
            lasts.push(t);
        }
        let slots: Vec<i32> = (0..nn as i32).collect();
        for _ in 0..6 {
            let nxt = model.step_batch(&mut batch, &slots, &mut ss, &lasts, group.as_ref())?;
            lasts = nxt;
        }
        let pos: Vec<i32> = ss.iter().map(|s| s.position).collect();
        for (name, t) in [("greedy", 0.0f32), ("keyed T=1", 1.0f32)] {
            let samp: Vec<Sampling> = (0..nn).map(|k| Sampling { temperature: t, seed: 11 + k as u64 }).collect();
            for b in [2, ds_block] {
                let all = model.draft_many_len(&batch, &slots, &pos, &lasts, &samp, b, group.as_ref())?;
                let (mut tok_diff, mut conf_diff) = (Vec::new(), 0.0f32);
                for k in 0..nn {
                    let one = model.draft_many_len(&batch, &slots[k..k + 1], &pos[k..k + 1], &lasts[k..k + 1], &samp[k..k + 1], b, group.as_ref())?;
                    let (ta, ca) = (&all[k].0, &all[k].1);
                    let (t1, c1) = (&one[0].0, &one[0].1);
                    tok_diff.push(ta.iter().zip(t1).position(|(a, b)| a != b));
                    for (a, b) in ca.iter().zip(c1) {
                        conf_diff = conf_diff.max((a - b).abs());
                    }
                }
                if rank == 0 {
                    println!("draft-many-check {name}, block {b}: {nn} slots in one pass against each alone: first differing draft by slot {tok_diff:?}, largest confidence difference {conf_diff:.3e}");
                }
            }
            // a slot alone at the whole block: the batched drafter against the lone one
            let mut lone_diff = Vec::new();
            let mut lc = 0.0f32;
            for k in 0..nn {
                let a = model.draft_many_len(&batch, &slots[k..k + 1], &pos[k..k + 1], &lasts[k..k + 1], &samp[k..k + 1], ds_block, group.as_ref())?;
                let (tl, cl) = model.draft_with(&batch, slots[k], pos[k], lasts[k], &samp[k], group.as_ref())?;
                lone_diff.push(a[0].0.iter().zip(&tl).position(|(x, y)| x != y));
                for (x, y) in a[0].1.iter().zip(&cl) {
                    lc = lc.max((x - y).abs());
                }
            }
            if rank == 0 {
                println!("draft-many-check {name}: a slot alone at block {ds_block}, batched drafter against the lone one: first differing draft by slot {lone_diff:?}, largest confidence difference {lc:.3e}");
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--group-check N`: N sessions (the prompt rotated by 97 x its number) decode `--new` tokens in DSpark group rounds
    // (`dspark_group_round`), then fresh sessions decode them on plain batched steps: greedy, so every session's tokens
    // must be the same (to bf16 near-ties); both rates and the group policy's numbers printed. `DSV41_DSPARK_FIXED=1`
    // verifies every draft (full blocks and rollbacks every round).
    if let Some(nn) = args.iter().position(|a| a == "--group-check").and_then(|i| args.get(i + 1)).map(|v| v.parse::<usize>().expect("N")) {
        use deepseek_v41_mlx::model::{Batch, RoundPolicy, Sampling, GROUP_ROUND_NS};
        let want = opt("--new", 64);
        let rot = |k: usize| {
            let mut p = ids.clone();
            p.rotate_left((97 * k) % ids.len());
            p
        };
        let slots: Vec<i32> = (0..nn as i32).collect();
        // `DSV41_GC_TEMP=t`: every session sampled at temperature t with its own keys (seed 100 + k), the group rounds and
        // the plain reference alike (keyed sampling: equal logits give equal tokens); unset: greedy
        let greedy: Vec<Sampling> = match std::env::var("DSV41_GC_TEMP").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(t) => (0..nn).map(|k| Sampling { temperature: t, seed: 100 + k as u64 }).collect(),
            None => vec![Sampling::greedy(); nn],
        };
        let read = |batch: &mut Batch| -> Result<(Vec<deepseek_v41_mlx::model::Session>, Vec<i32>), Exception> {
            let (mut ss, mut lasts) = (Vec::new(), Vec::new());
            for k in 0..nn {
                let mut s = model.session();
                let t = RankModel::greedy(&model.extend_chunked(&mut s, &rot(k), group.as_ref(), chunk)?)?;
                batch.enter(&model, k as i32, &mut s)?;
                ss.push(s);
                lasts.push(t);
            }
            Ok((ss, lasts))
        };
        let mut batch = Batch::new(&model, nn as i32)?;
        let (mut ss, mut lasts) = read(&mut batch)?;
        let mut outs: Vec<Vec<i32>> = lasts.iter().map(|&t| vec![t]).collect();
        let mut gp = RoundPolicy { fixed: std::env::var("DSV41_DSPARK_FIXED").is_ok(), ..Default::default() };
        // `DSV41_GROUP_NEVER_SKIP=1`: no rest rounds (the server's `group_never_skip` switch)
        if std::env::var("DSV41_GROUP_NEVER_SKIP").is_ok() {
            deepseek_v41_mlx::policy::NEVER_SKIP.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // `DSV41_GROUP_VERIFY_EACH=1`: each session's block verified alone (the server's `group_verify_each`)
        if std::env::var("DSV41_GROUP_VERIFY_EACH").is_ok() {
            deepseek_v41_mlx::policy::VERIFY_EACH.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let (mut rounds, mut t_start, mut n0) = (0usize, None, 0usize);
        while outs.iter().any(|o| o.len() < want) {
            if rounds == 2 {
                t_start = Some(Instant::now());
                n0 = outs.iter().map(|o| o.len()).sum();
                for a in GROUP_ROUND_NS.iter().chain(deepseek_v41_mlx::model::TIMES.iter()) {
                    a.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let toks = model.dspark_group_round(&mut batch, &slots, &mut ss, &lasts, &greedy, &mut gp, group.as_ref())?;
            for k in 0..nn {
                outs[k].extend_from_slice(&toks[k]);
                lasts[k] = *toks[k].last().expect("a token");
            }
            rounds += 1;
        }
        let g_rate = t_start.map(|t| (outs.iter().map(|o| o.len()).sum::<usize>() - n0) as f64 / t.elapsed().as_secs_f64()).unwrap_or(0.0);
        drop(ss);
        drop(batch);
        let mut pb = Batch::new(&model, nn as i32)?;
        deepseek_v41_mlx::model::timeline::mark("plain reads");
        let (mut ps, mut plast) = read(&mut pb)?;
        deepseek_v41_mlx::model::timeline::mark("plain batched");
        let mut plain: Vec<Vec<i32>> = plast.iter().map(|&t| vec![t]).collect();
        let (mut tp, mut p0) = (None, 0usize);
        while plain[0].len() < want {
            if plain[0].len() == 9 {
                tp = Some(Instant::now());
                p0 = plain[0].len();
            }
            let lg = model.step_batch_logits(&mut pb, &slots, &mut ps, &plast, group.as_ref())?;
            let rows: Vec<(Sampling, i32)> = ps.iter().enumerate().map(|(k, s)| (greedy[k], s.position)).collect();
            let nxt = model.sample_rows(&lg, &rows, group.as_ref())?;
            for k in 0..nn {
                plain[k].push(nxt[k]);
                plast[k] = nxt[k];
            }
        }
        let p_rate = tp.map(|t| ((plain[0].len() - p0) * nn) as f64 / t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let differ: Vec<Option<usize>> = (0..nn).map(|k| (0..want.min(outs[k].len()).min(plain[k].len())).find(|&i| outs[k][i] != plain[k][i])).collect();
        if rank == 0 {
            let timed = rounds.saturating_sub(2).max(1) as f64;
            let ms = |i: usize| GROUP_ROUND_NS[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / timed;
            println!("group-check: {nn} sessions, {want} tokens each: first differing token by session {differ:?} {}", if differ.iter().any(|d| d.is_some()) { "FAIL" } else { "PASS" });
            println!(
                "group-check: {rounds} group rounds, {:.2} drafts accepted a round a session ({} of {} verified), {g_rate:.1} tok/s in all after 2 rounds; plain batched {p_rate:.1} tok/s",
                gp.accepted as f64 / (rounds * nn) as f64,
                gp.accepted,
                gp.verified
            );
            println!(
                "group-check: ms a round: draft {:.2}, verify {:.2} (Engram wait {:.2}), rollback+commit {:.2}; group cost plain {nn}: {:.1} ms, a row {:.2} ms; drafting gain {:.1} ms, spent {:.1} ms, skipped {}",
                ms(0),
                deepseek_v41_mlx::model::TIMES[4].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / timed,
                ms(1),
                ms(2),
                gp.cost.plain_ms(nn),
                gp.cost.row_ms(),
                gp.drafting.gain,
                gp.drafting.spent,
                gp.drafting.skipped
            );
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave_with(if differ.iter().any(|d| d.is_some()) { 1 } else { 0 })
    }
    // `--block-cost-slots N`: a group verify's price: N sessions (the prompt read once, the session cloned) in the batch,
    // each with a block of r rows (r = 1, 2, 3), one `step_block` for all of them, median ms of 12 (after one untimed);
    // every block rolled back to nothing kept after it, so each rep reads the same state.
    if let Some(n) = args.iter().position(|a| a == "--block-cost-slots").and_then(|i| args.get(i + 1)).map(|v| v.parse::<usize>().expect("N")) {
        use deepseek_v41_mlx::model::Batch;
        let mut batch = Batch::new(&model, n as i32)?;
        let mut s0 = model.session();
        let t0 = RankModel::greedy(&model.extend_chunked(&mut s0, &ids, group.as_ref(), chunk)?)?;
        prof_snapshot("read");
        let mut ss: Vec<_> = (0..n).map(|_| s0.clone()).collect();
        drop(s0);
        for (k, s) in ss.iter_mut().enumerate() {
            batch.enter(&model, k as i32, s)?;
        }
        let targets: Vec<usize> = model.dspark.as_ref().map(|d| d.targets.clone()).unwrap_or_default();
        let slots: Vec<i32> = (0..n as i32).collect();
        let mut line = String::new();
        // `DSV41_LAYER_SYNC=1|2`: each timed step's layer times (and with 2 its sparse layers' attention halves) by rows
        let (mut lsum, mut half, mut lsteps) = (vec![vec![0u64; 64]; 4], vec![0u64; 4], vec![0usize; 4]);
        for r in 1..=3usize {
            let mut times = Vec::new();
            for rep in 0..13 {
                let before: Vec<u64> = deepseek_v41_mlx::model::LAYER_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                let half0 = deepseek_v41_mlx::model::ATTN_HALF_NS.load(std::sync::atomic::Ordering::Relaxed);
                let snaps: Vec<_> = ss.iter().map(|s| batch.snapshot(s)).collect();
                // `DSV41_BLOCK_DISTINCT=1`: a different token in every row of every block (new n-grams each rep, as drafts
                // bring them) instead of the first token repeated
                let blocks: Vec<Vec<i32>> = if std::env::var("DSV41_BLOCK_DISTINCT").is_ok() {
                    (0..n).map(|k| (0..r).map(|j| 1000 + ((rep * 7919 + k * 104_729 + j * 31) % 120_000) as i32).collect()).collect()
                } else {
                    (0..n).map(|_| vec![t0; r]).collect()
                };
                let t = Instant::now();
                let (logits, _) = model.step_block(&mut batch, &slots, &mut ss, &blocks, &targets, group.as_ref())?;
                let _ = model.best_of(&logits, group.as_ref())?;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if rep > 0 {
                    for (l, a) in deepseek_v41_mlx::model::LAYER_NS.iter().enumerate() {
                        lsum[r][l] += a.load(std::sync::atomic::Ordering::Relaxed) - before[l];
                    }
                    half[r] += deepseek_v41_mlx::model::ATTN_HALF_NS.load(std::sync::atomic::Ordering::Relaxed) - half0;
                    lsteps[r] += 1;
                }
                for (k, s) in ss.iter_mut().enumerate() {
                    batch.rollback(&model, k as i32, s, &snaps[k], &blocks[k], 0)?;
                }
                if rep > 0 {
                    times.push(ms);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
            line.push_str(&format!(" {n}x{r}:{:.2}", times[times.len() / 2]));
        }
        if rank == 0 {
            let wait = deepseek_v41_mlx::model::TIMES[4].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / 39.0;
            println!("block-cost-slots: median ms by sessions x rows each:{line}; Engram wait {wait:.2} ms a step (mean)");
            prof_snapshot("end");
            if std::env::var("DSV41_LAYER_SYNC").is_ok() {
                let nl = opt("--layers", 40);
                for r in 1..=3usize {
                    let k = lsteps[r].max(1) as f64;
                    let total: f64 = lsum[r].iter().take(nl).map(|&x| x as f64).sum::<f64>() / 1e6 / k;
                    let attn = half[r] as f64 / 1e6 / k;
                    let per: Vec<String> = lsum[r].iter().take(nl).enumerate().map(|(l, &x)| format!("{l}:{:.2}", x as f64 / 1e6 / k)).collect();
                    println!("block-cost-slots layers {n}x{r}: {total:.2} ms a step over the layers, sparse layers' attention halves {attn:.2} ms; by layer {}", per.join(" "));
                }
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--take-bench`: the prompt expert path's row copy (`x.take_axis(row_of)` in moe.rs: each token's row once per pick,
    // in expert order) at a 16K call's shapes, alone: ms a copy and GB/s, against the matrix-unit product it feeds.
    if args.iter().any(|a| a == "--take-bench") {
        use mlx_rs::{Array, Dtype};
        for (t, k, dim) in [(16384i32, 6i32, 5120i32), (4096, 6, 5120)] {
            let x = mlx_rs::random::normal::<f32>(&[t, dim], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let idx: Vec<u32> = (0..t * k).map(|i| ((i as u64 * 2654435761u64) % t as u64) as u32).collect();
            let row_of = Array::from_slice(&idx, &[t * k]);
            mlx_rs::transforms::eval([&x, &row_of])?;
            let mut best = f64::MAX;
            for _ in 0..12 {
                let t0 = Instant::now();
                let xs = x.take_axis(&row_of, 0)?;
                mlx_rs::transforms::eval([&xs])?;
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            let gb = (t as f64 * k as f64 * dim as f64 * 2.0 * 2.0) / 1e9;
            if rank == 0 {
                println!("take-bench: {t} tokens x {k} picks x {dim}: {best:.2} ms a copy ({:.0} GB/s of read+write, {gb:.2} GB moved)", gb / best * 1e3);
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--switch-check NAME`: the prompt read with the server switch NAME at 0 and at 1 (`serve::set_switch`), alternated
    // three times, a fresh session each: each read timed, the last position's logits against the first read's.
    if let Some(name) = args.iter().position(|a| a == "--switch-check").and_then(|i| args.get(i + 1)).cloned() {
        let mut base: Option<mlx_rs::Array> = None;
        for (i, v) in [0i64, 1, 0, 1, 0, 1].into_iter().enumerate() {
            if !deepseek_v41_mlx::serve::set_switch(&name, v) {
                eprintln!("switch-check: no switch {name}");
                leave_with(2)
            }
            let mut s = model.session();
            let t0 = Instant::now();
            let logits = model.extend_chunked(&mut s, &ids, group.as_ref(), chunk)?;
            mlx_rs::transforms::eval([&logits])?;
            let secs = t0.elapsed().as_secs_f64();
            let top = RankModel::greedy(&logits)?;
            let lf = logits.as_dtype(mlx_rs::Dtype::Float32)?;
            let line = match &base {
                None => {
                    base = Some(lf.clone());
                    String::from("(the reference)")
                }
                Some(b) => {
                    let d = lf.subtract(b)?.abs()?.max(None)?;
                    let sc = b.abs()?.max(None)?;
                    mlx_rs::transforms::eval([&d, &sc])?;
                    format!("largest logit difference {:.3e} of {:.3e}", d.item::<f32>(), sc.item::<f32>())
                }
            };
            if rank == 0 {
                println!("switch-check: read {i}, {name} {v}: {:.3} s for {} tokens, top token {top}; {line}", secs, ids.len());
            }
            drop(s);
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--mapped-check`: the prompt read with the row-map expert product (`moe_mapped`: the rows loaded through the row
    // map inside the matrix-unit kernel, no copy in expert order) off and on, alternated three times, a fresh session
    // each: each read timed, the last position's logits against the first read's (the same arithmetic: expect 0).
    if args.iter().any(|a| a == "--mapped-check") {
        use deepseek_v41_mlx::gather_nax::MOE_MAPPED;
        use std::sync::atomic::Ordering::Relaxed;
        let mut base: Option<mlx_rs::Array> = None;
        for (i, on) in [false, true, false, true, false, true].into_iter().enumerate() {
            MOE_MAPPED.store(on as u8, Relaxed);
            let mut s = model.session();
            let t0 = Instant::now();
            let logits = model.extend_chunked(&mut s, &ids, group.as_ref(), chunk)?;
            mlx_rs::transforms::eval([&logits])?;
            let secs = t0.elapsed().as_secs_f64();
            let top = RankModel::greedy(&logits)?;
            let lf = logits.as_dtype(mlx_rs::Dtype::Float32)?;
            let line = match &base {
                None => {
                    base = Some(lf.clone());
                    String::from("(the reference)")
                }
                Some(b) => {
                    let d = lf.subtract(b)?.abs()?.max(None)?;
                    mlx_rs::transforms::eval([&d])?;
                    format!("largest logit difference {:.3e}", d.item::<f32>())
                }
            };
            if rank == 0 {
                println!("mapped-check: read {i}, moe_mapped {}: {:.3} s for {} tokens, top token {top}; {line}", on as u8, secs, ids.len());
            }
            drop(s);
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--tops-check`: the prompt read with the native scaled-MXFP4 expert product off and on (`moe_tops`, alternated
    // twice, a fresh session each): each read timed, the last position's top token and its logits against the first
    // read's (the native path is fp16 against bf16 rows, so not bit-identical).
    if args.iter().any(|a| a == "--tops-check") {
        use deepseek_v41_mlx::gather_tops::MOE_TOPS;
        use std::sync::atomic::Ordering::Relaxed;
        let mut base: Option<mlx_rs::Array> = None;
        for (i, on) in [false, true, false, true].into_iter().enumerate() {
            MOE_TOPS.store(on as u8, Relaxed);
            let mut s = model.session();
            let t0 = Instant::now();
            let logits = model.extend_chunked(&mut s, &ids, group.as_ref(), chunk)?;
            mlx_rs::transforms::eval([&logits])?;
            let secs = t0.elapsed().as_secs_f64();
            let top = RankModel::greedy(&logits)?;
            let lf = logits.as_dtype(mlx_rs::Dtype::Float32)?;
            let line = match &base {
                None => {
                    base = Some(lf.clone());
                    String::from("(the reference)")
                }
                Some(b) => {
                    let d = lf.subtract(b)?.abs()?.max(None)?;
                    let sc = b.abs()?.max(None)?;
                    mlx_rs::transforms::eval([&d, &sc])?;
                    format!("largest logit difference {:.3e} of {:.3e}", d.item::<f32>(), sc.item::<f32>())
                }
            };
            if rank == 0 {
                println!("tops-check: read {i}, moe_tops {}: {:.2} s for {} tokens, top token {top}; {line}", on as u8, secs, ids.len());
            }
            drop(s);
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--tensorops-check`: Codex's lead (2026-11-30) - the M5 matrix units through Metal TensorOps on MXFP4 weights as
    // shipped (E2M1 values, an E8M0 scale per 32 along K) against fp16 activation rows: does the scaled operand compile
    // and dispatch, does it match MLX's own dequantize + float32 product, and what does one expert's gate+up (1,152 x
    // 5,120) cost against MLX's quantized product on the same rows.
    if args.iter().any(|a| a == "--tensorops-check") {
        use deepseek_v41_mlx::ffi;
        use mlx_rs::{ops::indexing::IndexOp, Array, Dtype};
        // extents must be multiples of 32 elements and strides of 128 bytes (the compiler's metal_tensor): a 32-row tile
        let (n, k, tm, tn) = (1152i32, 5120i32, 32i32, 64i32);
        let source = r"
using scales_plane = metal::tensor_blockwise<metal::tensor_plane_scales, device metal::metal_fp8_ue8m0_format, 32, 1>;
using w_tensor = metal::tensor<device metal::metal_fp4_e2m1_format, metal::dextents<int, 2>, metal::tensor_inline, scales_plane>;
using x_tensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
using y_tensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;
const int tile = int(threadgroup_position_in_grid.x);
w_tensor W((device uchar*)w, metal::dextents<int, 2>(K, N), metal::array<int, 2>({1, K}), scales_plane((device uchar*)sc));
x_tensor X((device half*)x, metal::dextents<int, 2>(K, TM), metal::array<int, 2>({1, K}));
y_tensor Y((device float*)y, metal::dextents<int, 2>(N, TM), metal::array<int, 2>({1, N}));
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TM, TN, mpp::tensor_ops::dynamic_length_v<int>, false, true);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
auto tX = X.slice(0, 0);
auto tW = W.slice(0, tile * TN);
auto tY = Y.slice(tile * TN, 0);
op.run(tX, tW, tY);
";
        let header = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
        let kernel = deepseek_v41_mlx::fastk::MetalKernel::new("dsv41_tops_fp4_check", &["x", "w", "sc"], &["y"], source, header)?;
        let w32 = mlx_rs::random::normal::<f32>(&[n, k], None, None, None)?;
        let (wq, sc) = ffi::quantize_mxfp4(&w32)?;
        let wd = ffi::dequantize_mxfp4(&wq, &sc, Dtype::Float32)?;
        mlx_rs::transforms::eval([&wq, &sc, &wd])?;
        println!("tensorops-check: weights [{n}, {k}] as mxfp4: words {:?} {:?}, scales {:?} {:?}", wq.shape(), wq.dtype(), sc.shape(), sc.dtype());
        let mut worst = 0.0f32;
        for rows in [5i32, 10, 15] {
            let x = mlx_rs::random::normal::<f32>(&[tm, k], None, None, None)?.as_dtype(Dtype::Float16)?;
            let mask = Array::from_slice(&(0..tm).map(|r| if r < rows { 1.0f32 } else { 0.0 }).collect::<Vec<_>>(), &[tm, 1]).as_dtype(Dtype::Float16)?;
            let x = x.multiply(&mask)?;
            let launch = |x: &Array| kernel.apply(&[x, &wq, &sc], &deepseek_v41_mlx::fastk::Launch {
                outputs: &[(&[tm, n], Dtype::Float32)], grid: [n / tn * 128, 1, 1], threadgroup: [128, 1, 1],
                ints: &[("K", k), ("N", n), ("TM", tm), ("TN", tn)], dtypes: &[], bools: &[] });
            let y = launch(&x)?[0].clone();
            let yref = x.as_dtype(Dtype::Float32)?.matmul(&wd.t())?;
            let diff = y.subtract(&yref)?.index((0..rows, ..)).abs()?.max(None)?;
            let big = yref.index((0..rows, ..)).abs()?.max(None)?;
            mlx_rs::transforms::eval([&diff, &big])?;
            let rel = diff.item::<f32>() / big.item::<f32>().max(1e-20);
            worst = worst.max(rel);
            // timing: 64 independent launches a graph, one evaluation, best of 5 graphs; MLX's quantized product alike
            let xs: Vec<Array> = (0..64).map(|i| x.multiply(Array::from_f32(1.0 + i as f32 * 1e-3).as_dtype(Dtype::Float16)?)).collect::<Result<_, _>>()?;
            mlx_rs::transforms::eval(xs.iter().collect::<Vec<_>>())?;
            let xb: Vec<Array> = xs.iter().map(|a| a.index((0..rows, ..)).as_dtype(Dtype::Bfloat16)).collect::<Result<_, _>>()?;
            mlx_rs::transforms::eval(xb.iter().collect::<Vec<_>>())?;
            let mut best = (f64::MAX, f64::MAX);
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                let outs: Vec<Array> = xs.iter().map(|a| Ok(launch(a)?[0].clone())).collect::<Result<_, Exception>>()?;
                mlx_rs::transforms::eval(outs.iter().collect::<Vec<_>>())?;
                best.0 = best.0.min(t0.elapsed().as_secs_f64() * 1e6 / 64.0);
                let t1 = std::time::Instant::now();
                let outs: Vec<Array> = xb.iter().map(|a| ffi::qmm(a, &wq, &sc, 32, 4, "mxfp4")).collect::<Result<_, _>>()?;
                mlx_rs::transforms::eval(outs.iter().collect::<Vec<_>>())?;
                best.1 = best.1.min(t1.elapsed().as_secs_f64() * 1e6 / 64.0);
            }
            if rank == 0 {
                println!("tensorops-check: {rows} rows (tile of {tm}): max |diff| {:.3e} of {:.3e} ({rel:.2e}); us a launch: TensorOps {:.1}, MLX mxfp4 qmm {:.1} (one pass over 2.95 MB = ~3 us at 1 TB/s)", diff.item::<f32>(), big.item::<f32>(), best.0, best.1);
            }
        }
        if rank == 0 {
            println!("tensorops-check: {}", if worst < 2e-2 { "COMPILES, DISPATCHES, MATCHES (relative error < 2e-2)" } else { "MISMATCH" });
        }
        // Throughput over many experts in ONE launch (a routed stage reads dozens): E experts' gate+up banks, threadgroup
        // (expert, column tile), the same 32-row activation tile; against the bandwidth time of the bytes read.
        let source_many = r"
using scales_plane = metal::tensor_blockwise<metal::tensor_plane_scales, device metal::metal_fp8_ue8m0_format, 32, 1>;
using w_tensor = metal::tensor<device metal::metal_fp4_e2m1_format, metal::dextents<int, 2>, metal::tensor_inline, scales_plane>;
using x_tensor = metal::tensor<device half, metal::dextents<int, 2>, metal::tensor_inline>;
using y_tensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;
const int tile = int(threadgroup_position_in_grid.x) % (N / TN);
const int e = int(threadgroup_position_in_grid.x) / (N / TN);
w_tensor W((device uchar*)w + size_t(e) * N * (K / 2), metal::dextents<int, 2>(K, N), metal::array<int, 2>({1, K}), scales_plane((device uchar*)sc + size_t(e) * N * (K / 32)));
x_tensor X((device half*)x, metal::dextents<int, 2>(K, TM), metal::array<int, 2>({1, K}));
y_tensor Y((device float*)y + size_t(e) * TM * N, metal::dextents<int, 2>(N, TM), metal::array<int, 2>({1, N}));
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TM, TN, mpp::tensor_ops::dynamic_length_v<int>, false, true);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<SG>> op;
auto tX = X.slice(0, 0);
auto tW = W.slice(0, tile * TN);
auto tY = Y.slice(tile * TN, 0);
op.run(tX, tW, tY);
";
        let many = deepseek_v41_mlx::fastk::MetalKernel::new("dsv41_tops_fp4_many", &["x", "w", "sc"], &["y"], source_many, header)?;
        let e = 48i32;
        let wbig = mlx_rs::random::normal::<f32>(&[e * n, k], None, None, None)?;
        let (wq_b, sc_b) = ffi::quantize_mxfp4(&wbig)?;
        mlx_rs::transforms::eval([&wq_b, &sc_b])?;
        let x = mlx_rs::random::normal::<f32>(&[tm, k], None, None, None)?.as_dtype(Dtype::Float16)?;
        mlx_rs::transforms::eval([&x])?;
        for (tn2, sg) in [(128i32, 4i32), (256, 4), (384, 4), (128, 8), (256, 8)] {
            let run = || many.apply(&[&x, &wq_b, &sc_b], &deepseek_v41_mlx::fastk::Launch {
                outputs: &[(&[e, tm, n], Dtype::Float32)], grid: [e * (n / tn2) * 32 * sg, 1, 1], threadgroup: [32 * sg, 1, 1],
                ints: &[("K", k), ("N", n), ("TM", tm), ("TN", tn2), ("SG", sg)], dtypes: &[], bools: &[] });
            let y0 = run()?[0].clone();
            mlx_rs::transforms::eval([&y0])?;
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t0 = std::time::Instant::now();
                let ys: Vec<Array> = (0..8).map(|_| Ok(run()?[0].clone())).collect::<Result<_, Exception>>()?;
                mlx_rs::transforms::eval(ys.iter().collect::<Vec<_>>())?;
                best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 8.0);
            }
            let mb = e as f64 * n as f64 * k as f64 / 2.0 * (1.0 + 1.0 / 16.0) / 1e6;
            if rank == 0 {
                println!("tensorops-check: {e} experts x [{n}, {k}] mxfp4 in one launch, TN {tn2}, {sg} simdgroups: {best:.0} us = {:.2} TB/s of weights ({mb:.0} MB; ~1 TB/s is the memory's pace)", mb / best);
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--head-split-check`: the multi-row head launch on 11 to 16 random bf16 rows, in one launch against two balanced
    // launches (as `DSV41_HEAD_TILE` splits them): every logit must be the same bit for bit.
    if args.iter().any(|a| a == "--head-split-check") {
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        let ends = model.ends();
        let (_, w) = ends.head16.as_ref().ok_or_else(|| Exception::custom("no bf16 head"))?;
        let dim = w.shape()[1];
        let mut bad = 0i64;
        for r in 11..=16i32 {
            let x = mlx_rs::random::normal::<f32>(&[r, dim], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
            let one = ends.logits_with_rows(&x, w)?;
            let n0 = r / 2 + r % 2;
            let a = ends.logits_with_rows(&x.index((0..n0, ..)), w)?;
            let b = ends.logits_with_rows(&x.index((n0..r, ..)), w)?;
            let two = mlx_rs::ops::concatenate_axis(&[a, b], 0)?;
            let ne = one.ne(&two)?.as_dtype(Dtype::Int32)?.sum(None)?;
            let big = one.abs()?.max(None)?;
            mlx_rs::transforms::eval([&ne, &big])?;
            let n = ne.item::<i32>() as i64;
            bad += n;
            if rank == 0 {
                println!("head-split-check: {r} rows ({n0} + {}): {n} of {} logits differ (largest |logit| {:.2})", r - n0, r as i64 * w.shape()[0] as i64, big.item::<f32>());
            }
        }
        if rank == 0 {
            println!("head-split-check: {}", if bad == 0 { "PASS (bit for bit)" } else { "FAIL" });
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    if args.iter().any(|a| a == "--block-cost") {
        use deepseek_v41_mlx::model::Batch;
        let mut batch = Batch::new(&model, 1)?;
        let mut s = model.session();
        let t0 = RankModel::greedy(&model.extend_chunked(&mut s, &ids, group.as_ref(), chunk)?)?;
        prof_snapshot("read");
        batch.enter(&model, 0, &mut s)?;
        let targets: Vec<usize> = model.dspark.as_ref().map(|d| d.targets.clone()).unwrap_or_default();
        if rank == 0 {
            let (a, c, p) = deepseek_v41_mlx::model::mlx_memory();
            println!("block-cost: MLX memory after the read: active {a:.1} GB, parked {c:.1} GB, peak {p:.1} GB");
        }
        let mut line = String::new();
        let (mut lsum, mut lsteps) = (vec![0u64; 64], 0usize);
        for r in 1..=6usize {
            let mut times = Vec::new();
            for rep in 0..13 {
                let snap = batch.snapshot(&s);
                let block = vec![t0; r];
                let before: Vec<u64> = deepseek_v41_mlx::model::LAYER_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
                let t = Instant::now();
                let (logits, _) = model.step_block(&mut batch, &[0], std::slice::from_mut(&mut s), &[block.clone()], &targets, group.as_ref())?;
                let _ = model.best_of(&logits, group.as_ref())?;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if rep > 0 && (r == 2 || r == 3) {
                    for (l, a) in deepseek_v41_mlx::model::LAYER_NS.iter().enumerate() {
                        lsum[l] += a.load(std::sync::atomic::Ordering::Relaxed) - before[l];
                    }
                    lsteps += 1;
                }
                batch.rollback(&model, 0, &mut s, &snap, &block, 0)?;
                if rep > 0 {
                    times.push(ms);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
            line.push_str(&format!(" {r}:{:.2}", times[times.len() / 2]));
            if r == 3 && std::env::var("DSV41_LAYER_SYNC").is_ok() && rank == 0 {
                // `DSV41_LAYER_SYNC=1`: the 2- and 3-row blocks' 24 timed steps, ms a step by layer
                let per: Vec<String> = lsum.iter().take(opt("--layers", 40)).enumerate().map(|(l, ns)| format!("{l}:{:.3}", *ns as f64 / 1e6 / lsteps.max(1) as f64)).collect();
                println!("layer-cost: ms a step by layer (2- and 3-row blocks, {lsteps} steps): {}", per.join(" "));
            }
        }
        if rank == 0 {
            println!("block-cost: median ms by rows:{line}");
            prof_snapshot("end");
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--parts-check`: a prompt read in one go (`extend_chunked`) against the same calls read one part at a time
    // (`extend_calls`, every part but the last deferring its decoder tail), as boundary admission reads a long prompt:
    // the last logits must be the same bits (one Mac alone is deterministic)
    if args.iter().any(|a| a == "--parts-check") {
        use mlx_rs::ops::indexing::IndexOp;
        let widths = deepseek_v41_mlx::model::prompt_call_widths(ids.len(), chunk);
        let last = |l: &mlx_rs::Array| l.index((l.shape()[0] - 1.., ..)).as_dtype(mlx_rs::Dtype::Float32);
        let mut a = model.session();
        let la = last(&model.extend_chunked(&mut a, &ids, group.as_ref(), chunk)?)?;
        la.eval()?;
        let mut b = model.session();
        let mut off = 0;
        let mut lb = None;
        // each part reads the next part's first-call rows behind its last call, as the server's parts do
        let mut carried = None;
        for (i, &w) in widths.iter().enumerate() {
            let next = widths.get(i + 1).map(|&nw| &ids[off + w..off + w + nw]);
            let (l, c) = model.extend_calls_ahead(&mut b, &ids[off..off + w], &[w], group.as_ref(), i + 1 < widths.len(), carried.take(), next)?;
            carried = c;
            off += w;
            lb = Some(l);
        }
        let lb = last(&lb.expect("a part"))?;
        let d = la.subtract(&lb)?.abs()?.max(None)?;
        let scale = la.abs()?.max(None)?;
        mlx_rs::transforms::eval([&d, &scale])?;
        let (dv, sv) = (d.item::<f32>(), scale.item::<f32>());
        let (ta, tb) = (RankModel::greedy(&la)?, RankModel::greedy(&lb)?);
        if rank == 0 {
            println!("parts check, {} tokens in calls {:?}: one go vs one part a call differ by {dv:.3e} ({:.2e} of the largest); first tokens {ta} / {tb} {}",
                ids.len(), widths, dv / sv.max(1e-30), if dv == 0.0 && ta == tb { "PASS" } else { "FAIL" });
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        if dv != 0.0 || ta != tb {
            leave_with(1);
        }
        leave()
    }
    // `--verify-check`: session A decodes 10 tokens a row at a time; session B (same prompt, another slot) reads A's
    // first six tokens as ONE block (a verify), keeps 3 (rolls the rest back), then decodes a row at a time: its block
    // logits' best tokens must be A's next tokens and its continuation A's (to bf16 near-ties).
    if args.iter().any(|a| a == "--verify-check") {
        use deepseek_v41_mlx::model::Batch;
        let mut batch = Batch::new(&model, 2)?;
        let (mut a, mut b) = (model.session(), model.session());
        let t0 = RankModel::greedy(&model.extend(&mut a, &ids, group.as_ref())?)?;
        let t0b = RankModel::greedy(&model.extend(&mut b, &ids, group.as_ref())?)?;
        batch.enter(&model, 0, &mut a)?;
        batch.enter(&model, 1, &mut b)?;
        let mut seq = vec![t0];
        let a_steps = if args.iter().any(|x| x == "--verify-state") { 3 } else { 10 };
        {
            let mut one = [a];
            for _ in 0..a_steps {
                let nxt = model.step_batch(&mut batch, &[0], &mut one, &[*seq.last().expect("a token")], group.as_ref())?;
                seq.push(nxt[0]);
            }
            let [x] = one;
            a = x;
        }
        let block: Vec<i32> = if a_steps == 3 { let mut v = seq.clone(); v.extend([seq[3]; 2]); v.truncate(6); v } else { seq[..6].to_vec() };
        let snap = batch.snapshot(&b);
        let mut one = [b];
        let (logits, mh) = model.step_block(&mut batch, &[1], &mut one, &[block.clone()], &[], group.as_ref())?;
        let best = model.best_of(&logits, group.as_ref())?;
        let keep = 3;
        let [mut bb] = one;
        batch.rollback(&model, 1, &mut bb, &snap, &block, keep)?;
        if a_steps == 3 {
            // A has read 3 tokens a row at a time and B the block then rolled back to 3: their states must agree
            for line in batch.compare(&model, 0, &a, 1, &bb)? {
                if rank == 0 {
                    println!("verify-state: {line}");
                }
            }
            use std::io::Write;
            let _ = std::io::stdout().flush();
            leave()
        }
        let mut cont = vec![seq[keep]];
        let mut one = [bb];
        for _ in 0..6 {
            let nxt = model.step_batch(&mut batch, &[1], &mut one, &[*cont.last().expect("a token")], group.as_ref())?;
            cont.push(nxt[0]);
        }
        if rank == 0 {
            println!("verify-check: prompt tokens A {t0} B {t0b}; A's tokens {:?}", seq);
            println!("verify-check: block {:?} -> best per row {:?} (A's next: {:?}); main rows {}", block, best, &seq[1..7], mh.is_some());
            println!("verify-check: after keeping {keep} and rolling back, B continues {:?}; A from there {:?}", &cont[1..], &seq[keep + 1..keep + 7]);
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let _ = &a;
        leave()
    }
    let nstack = opt("--stacked-check", 0);
    if nstack > 0 {
        let steps = opt("--new", 16);
        let prompts: Vec<Vec<i32>> = (0..nstack).map(|si| {
            let mut p = ids.clone();
            let k = (97 * si) % p.len();
            p.rotate_left(k);
            p
        }).collect();
        let mut outs: Vec<Vec<Vec<i32>>> = Vec::new();
        for stacked in [false, true] {
            let mut sessions: Vec<_> = (0..nstack).map(|_| model.session()).collect();
            let mut next = Vec::with_capacity(nstack);
            for (si, sess) in sessions.iter_mut().enumerate() {
                next.push(RankModel::greedy(&model.extend(sess, &prompts[si], group.as_ref())?)?);
            }
            let slots: Vec<i32> = (0..nstack as i32).collect();
            let mut batch = if stacked { Some(deepseek_v41_mlx::model::Batch::new(&model, nstack as i32)?) } else { None };
            if let Some(b) = batch.as_mut() {
                for (i, s) in sessions.iter_mut().enumerate() {
                    b.enter(&model, i as i32, s)?;
                }
            }
            let mut o: Vec<Vec<i32>> = next.iter().map(|&t| vec![t]).collect();
            for _ in 1..steps {
                next = match batch.as_mut() {
                    Some(b) => model.step_batch(b, &slots, &mut sessions, &next, group.as_ref())?,
                    None => model.step_many(&mut sessions, &next, group.as_ref())?,
                };
                for (v, &t) in o.iter_mut().zip(&next) {
                    v.push(t);
                }
            }
            if let Some(b) = batch.as_mut() {
                // out of the batch and one more token alone: the state handed back must carry on as the batch would
                let mut extra = Vec::new();
                for (i, s) in sessions.iter_mut().enumerate() {
                    b.leave(&model, i as i32, s)?;
                    extra.push(model.next_token(s, &[next[i]], group.as_ref())?);
                }
                outs.push(o);
                outs.push(extra.into_iter().map(|t| vec![t]).collect());
            } else {
                let mut extra = Vec::new();
                for (i, s) in sessions.iter_mut().enumerate() {
                    extra.push(model.next_token(s, &[next[i]], group.as_ref())?);
                }
                outs.push(o);
                outs.push(extra.into_iter().map(|t| vec![t]).collect());
            }
        }
        if rank == 0 {
            let first: Vec<Option<usize>> = outs[0].iter().zip(&outs[2]).map(|(a, b)| a.iter().zip(b).position(|(x, y)| x != y)).collect();
            println!("stacked against per-session batch, {nstack} sessions, {steps} tokens: first differing token by session {first:?}; the token after leaving the batch: {}", if outs[1] == outs[3] { "the same".to_string() } else { format!("differs ({:?} vs {:?})", outs[1], outs[3]) });
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    let nsess = opt("--sessions", 0);
    if nsess > 0 {
        let mut sessions: Vec<_> = (0..nsess).map(|_| model.session()).collect();
        let prompts: Vec<Vec<i32>> = (0..nsess).map(|si| {
            let mut p = ids.clone();
            let k = if args.iter().any(|a| a == "--same-prompt") { 0 } else { (97 * si) % p.len() };
            p.rotate_left(k);
            p
        }).collect();
        let mut next: Vec<i32> = Vec::with_capacity(nsess);
        for (si, sess) in sessions.iter_mut().enumerate() {
            next.push(RankModel::greedy(&model.extend(sess, &prompts[si], group.as_ref())?)?);
        }
        let steps = opt("--new", 16);
        let mut outs: Vec<Vec<i32>> = next.iter().map(|&t| vec![t]).collect();
        let mut t0: Option<Instant> = None;
        let slots: Vec<i32> = (0..nsess as i32).collect();
        let mut batch = if args.iter().any(|a| a == "--stacked") { Some(deepseek_v41_mlx::model::Batch::new(&model, nsess as i32)?) } else { None };
        if let Some(b) = batch.as_mut() {
            for (i, s) in sessions.iter_mut().enumerate() {
                b.enter(&model, i as i32, s)?;
            }
        }
        for i in 1..steps {
            if i == 9 {
                t0 = Some(Instant::now());
                deepseek_v41_mlx::model::STEP_ISSUE_NS.store(0, std::sync::atomic::Ordering::Relaxed);
                for a in &deepseek_v41_mlx::attn::BATCH_HOST_NS {
                    a.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                let _ = deepseek_v41_mlx::model::graph_count::report();
            }
            next = match batch.as_mut() {
                Some(b) => model.step_batch(b, &slots, &mut sessions, &next, group.as_ref())?,
                None => model.step_many(&mut sessions, &next, group.as_ref())?,
            };
            for (o, &tk) in outs.iter_mut().zip(&next) {
                o.push(tk);
            }
        }
        if let (Some(t0), true) = (t0, rank == 0) {
            let (done, secs) = (steps.saturating_sub(9), t0.elapsed().as_secs_f64());
            let issue = deepseek_v41_mlx::model::STEP_ISSUE_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / done as f64;
            if let Some(r) = deepseek_v41_mlx::model::graph_count::report() {
                println!("graph count over {done} batched steps: {r}");
            }
            let parts: Vec<String> = ["projections", "compressor", "pick", "ring", "launches", "experts", "async_eval (all layers)", "Engram waits"].iter().zip(&deepseek_v41_mlx::attn::BATCH_HOST_NS).map(|(n, a)| format!("{n} {:.2}", a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / done as f64)).collect();
            println!("host ms a step in sparse layers: {}", parts.join(", "));
            println!("{nsess} sessions, {done} steps after the first 8: {:.3} ms a step ({issue:.3} ms of it issuing on the host), {:.1} tok/s in all ({:.1} a session)", secs * 1e3 / done as f64, (done * nsess) as f64 / secs, done as f64 / secs);
        }
        if rank == 0 && args.iter().any(|a| a == "--same-prompt") {
            // identical sessions must decode identically, whatever their row in the batch
            let same: Vec<Option<usize>> = outs.iter().map(|o| o.iter().zip(&outs[0]).position(|(a, b)| a != b)).collect();
            println!("same prompt in every session: first token differing from session 0, by session: {same:?}");
        }
        if args.iter().any(|a| a == "--check-batch") {
            let mut s0 = model.session();
            let mut tk = RankModel::greedy(&model.extend(&mut s0, &prompts[0], group.as_ref())?)?;
            let mut alone = vec![tk];
            while alone.len() < outs[0].len() {
                tk = model.next_token(&mut s0, &[tk], group.as_ref())?;
                alone.push(tk);
            }
            if rank == 0 {
                let first = alone.iter().zip(&outs[0]).position(|(a, b)| a != b);
                println!("session 0 in the batch against alone: {}", match first { None => format!("the same {} tokens", alone.len()), Some(i) => format!("differs at token {i}") });
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // `--chain N` (timing only): after 8 ordinary steps, N more steps repeating the last token, built as ONE graph in
    // which each step's logits feed the next step's input times zero, and evaluated once: a step's cost without a
    // wait a step (single-Mac rates with one wait a step are not additive: the waits dominate them).
    let chain = opt("--chain", 0);
    if chain > 0 {
        for _ in 0..8 {
            next = model.next_token(&mut s, &[next], group.as_ref())?;
        }
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            let mut prev: Option<mlx_rs::Array> = None;
            for _ in 0..chain {
                prev = Some(model.extend_lazy(&mut s, &[next], group.as_ref(), prev.as_ref())?);
            }
            let built = t.elapsed().as_secs_f64();
            prev.expect("chain").eval()?;
            let ms = t.elapsed().as_secs_f64() * 1e3 / chain as f64;
            if ms < best {
                best = ms;
                if rank == 0 { println!("chain of {chain} steps: {ms:.3} ms a step ({:.3} of it building the graph on the host)", built * 1e3 / chain as f64); }
            }
        }
        use std::io::Write;
        let _ = std::io::stdout().flush();
        leave()
    }
    // the first 8 steps carry every kernel's first compile: the steady rate is taken after them
    let mut warm: Option<(Instant, usize)> = None;
    // `--rows N` (timing only): every decode step reads N tokens (the last token N times), a verify's or a batched
    // step's width on one session; the rate is then rows a second.
    let rows = opt("--rows", 1).clamp(1, 16);
    for i in 1..opt("--new", 16) {
        if rows > 1 {
            if i == 9 {
                warm = Some((Instant::now(), out.len()));
                for t in deepseek_v41_mlx::model::TIMES.iter() {
                    t.store(0, std::sync::atomic::Ordering::Relaxed);
                }
            }
            next = model.next_token(&mut s, &vec![next; rows], group.as_ref())?;
            out.push(next);
            continue;
        }
        if i == 9 {
            warm = Some((Instant::now(), out.len()));
            // the host timers count from here (the first steps carry each kernel's first compile)
            for t in deepseek_v41_mlx::model::TIMES.iter() {
                t.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let _ = deepseek_v41_mlx::model::graph_count::report();
        }
        next = model.next_token(&mut s, &[next], group.as_ref())?;
        out.push(next);
    }
    if let (Some(r), true, Some((_, n0))) = (deepseek_v41_mlx::model::graph_count::report(), rank == 0, warm) {
        println!("graph count over the {} decode steps after the first 8: {r}", out.len() - n0);
    }
    if let (Some((w, n0)), true) = (warm, rank == 0) {
        if rows > 1 {
            let steps = out.len() - n0;
            println!("after the first 8 steps: {steps} steps of {rows} rows in {:.2} s: {:.3} ms a step, {:.1} rows a second", w.elapsed().as_secs_f64(), w.elapsed().as_secs_f64() * 1e3 / steps as f64, (steps * rows) as f64 / w.elapsed().as_secs_f64());
        }
        println!("after the first 8 steps: {} tokens in {:.2} s ({:.1} tok/s)", out.len() - n0, w.elapsed().as_secs_f64(), (out.len() - n0) as f64 / w.elapsed().as_secs_f64());
    }
    if args.iter().any(|a| a == "--check") {
        // The same tokens read in ONE call by a fresh session: each position's best token and how far the two
        // paths' logits are apart, beside the margin between the best and the second token (a near tie explains a
        // different pick; a difference larger than the margin on a clear pick is a state fault).
        use mlx_rs::{ops::indexing::IndexOp, Dtype};
        let mut all = ids.clone();
        all.extend(&out[..out.len() - 1]);
        let mut fresh = model.session();
        fresh.all_logits = true;
        let whole = model.extend(&mut fresh, &all, group.as_ref())?;
        let mut step = model.session();
        let mut worst = 0.0f32;
        for (i, &tok) in all.iter().enumerate() {
            let l = model.extend(&mut step, &[tok], group.as_ref())?.index(0);
            let w = whole.index(i as i32);
            let d = l.subtract(&w)?.abs()?.max(None)?.item::<f32>();
            let sorted = mlx_rs::ops::sort(&w)?;
            let n = sorted.shape()[0];
            let margin = sorted.index(n - 1).subtract(sorted.index(n - 2))?.item::<f32>();
            let (a, b) = (mlx_rs::ops::indexing::argmax(&l, None)?.as_dtype(Dtype::Int32)?.item::<i32>(), mlx_rs::ops::indexing::argmax(&w, None)?.as_dtype(Dtype::Int32)?.item::<i32>());
            worst = worst.max(d);
            if rank == 0 { println!("position {i:3}: one token a call picks {a:6}, one call picks {b:6}{}; largest logit difference {d:.4}, margin to the second token {margin:.4}", if a == b { "" } else { "  DIFFERENT" }); }
        }
        if rank == 0 { println!("largest logit difference over {} positions: {worst:.4}", all.len()); }
    }
    if rank == 0 {
        println!("generated: {}", out.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        if std::env::var("DSV41_PROMPT_PROFILE").is_ok() {
            let names = ["attn mixing", "attention", "attn write-back", "ffn mixing", "router+experts", "expert sum", "ffn write-back"];
            let v: Vec<String> = names.iter().zip(&deepseek_v41_mlx::block::PROMPT_STAGE_NS).map(|(n, a)| format!("{n} {:.1}", a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6)).collect();
            println!("prompt stages, ms summed over the sparse layers: {}", v.join(", "));
            let names = ["compressor", "index pick", "projections", "weighted sums", "output projections"];
            let v: Vec<String> = names.iter().zip(&deepseek_v41_mlx::attn::ATTN_STAGE_NS).map(|(n, a)| format!("{n} {:.1}", a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6)).collect();
            println!("inside the sparse layers' attention, ms summed: {}", v.join(", "));
            let names = ["router", "sort+copy", "gate/up", "activation", "down", "shared", "combine"];
            let v: Vec<String> = names.iter().zip(&deepseek_v41_mlx::moe::MOE_STAGE_NS).map(|(n, a)| format!("{n} {:.1}", a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6)).collect();
            println!("inside the expert half (all layers), ms summed: {}", v.join(", "));
        }
        println!("prompt of {} tokens read in {read:.2} s; {} further tokens in {:.2} s ({:.1} tok/s)", ids.len(), out.len() - 1, t.elapsed().as_secs_f64(), (out.len() - 1) as f64 / t.elapsed().as_secs_f64().max(1e-9));
    }
    // `--repeat N`: N - 1 more trials of the same prompt and length in fresh sessions, each compared with the first
    // (four Macs with deterministic sums must give the same tokens every time).
    // `--trim N`: trial k reads the prompt without its last (k - 1) * N tokens (a new length each trial);
    // `--other <file>`: the trials read that file's ids instead (cut to the prompt's length): new text, same shapes.
    let trim = opt("--trim", 0);
    let other: Option<Vec<i32>> = args.iter().position(|a| a == "--other").and_then(|i| args.get(i + 1)).map(|f| {
        std::fs::read_to_string(f).expect("the --other ids file").split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("a token id")).collect()
    });
    let mut sums_ref: Option<Vec<(String, [f32; 2])>> = None;
    for trial in 2..=opt("--repeat", 1) {
        // `DSV41_DENSE_ALT=1`: the dense prompt projections off in even trials, on in odd ones (trial 1 on: the copies made)
        if std::env::var("DSV41_DENSE_ALT").is_ok() {
            deepseek_v41_mlx::moe::DENSE_ON.store((trial % 2 == 1) as u8, std::sync::atomic::Ordering::Relaxed);
            if rank == 0 {
                println!("trial {trial}: dense prompt projections {}", if trial % 2 == 1 { "on" } else { "off" });
            }
        }
        let base = other.as_ref().unwrap_or(&ids);
        let n = ids.len().saturating_sub(trim * (trial - 1)).min(base.len());
        let tids = &base[..n];
        let mut s2 = model.session();
        deepseek_v41_mlx::model::timeline::set_prefix(&format!("t{trial} "));
        // `DSV41_TIMELINE_LAYERS=1`: the trials' prompt phases carry their layer numbers too
        deepseek_v41_mlx::model::timeline::set_layers_marked(std::env::var("DSV41_TIMELINE_LAYERS").is_ok());
        use deepseek_v41_mlx::model::layer_sums;
        if layer_sums::on() {
            let _ = layer_sums::take()?;
        }
        let tr = Instant::now();
        let mut tok = RankModel::greedy(&model.extend_chunked(&mut s2, tids, group.as_ref(), chunk)?)?;
        let read2 = tr.elapsed().as_secs_f64();
        if layer_sums::on() {
            let v = layer_sums::take()?;
            match &sums_ref {
                None => {
                    if rank == 0 {
                        let tail: Vec<String> = v.iter().rev().take(3).rev().map(|(n, x)| format!("{n} {:?}", x)).collect();
                        println!("trial {trial}: {} layer sums kept as the reference; the last: {}", v.len(), tail.join(", "));
                    }
                    sums_ref = Some(v);
                }
                Some(r) => {
                    let differ: Vec<usize> = (0..v.len().min(r.len())).filter(|&i| v[i].1 != r[i].1 || v[i].0 != r[i].0).collect();
                    if rank == 0 {
                        match differ.first() {
                            None => println!("trial {trial}: all {} layer sums equal the reference", v.len()),
                            Some(&i) => println!("trial {trial}: {} of {} layer sums differ; the first at {} ({:?} vs {:?}), then {}", differ.len(), v.len(), v[i].0, v[i].1, r[i].1,
                                differ.iter().skip(1).take(6).map(|&j| v[j].0.clone()).collect::<Vec<_>>().join(", ")),
                        }
                    }
                }
            }
        }
        let mut again = vec![tok];
        while again.len() < out.len() {
            tok = model.next_token(&mut s2, &[tok], group.as_ref())?;
            again.push(tok);
        }
        if rank == 0 {
            let first = again.iter().zip(&out).position(|(a, b)| a != b);
            println!("trial {trial}: prompt of {n} tokens read in {read2:.2} s; {}", match first { None => "the same tokens as trial 1".to_string(), Some(i) => format!("differs from trial 1 at token {i}") });
        }
    }
    if rank == 0 && std::env::var("DSV41_SUM_CHECK").is_ok() {
        use std::sync::atomic::Ordering::Relaxed;
        println!("sum check: {} of {} decode sums differed from the fixed-order sum", deepseek_v41_mlx::model::BAD.load(Relaxed), deepseek_v41_mlx::model::CHECKED.load(Relaxed));
    }
    if rank == 0 {
        let t: Vec<f64> = deepseek_v41_mlx::model::TIMES.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect();
        println!("host time over the decode steps after the first 8, ms: engram hash lookups {:.0}, waiting for engram rows {:.0}, engram layers evaluated apart {:.0} (only with DSV41_TIME_ENGRAM), step up to the final evaluation {:.0} (includes those), final evaluation {:.0}", t[0], t[4], t[1], t[2], t[3]);
    }
    // Leave without the group's teardown: a worker rank otherwise waits in it for peers that are gone, and the
    // launcher only returns at its timeout.
    use std::io::Write;
    let _ = std::io::stdout().flush();
    leave()
}
