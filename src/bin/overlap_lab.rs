//! Can one GPU overlap decode rows with a prompt chunk? Two threads, each with its own MLX GPU stream, run the real
//! expert layer of one tensor-parallel shard: thread A the fused decode-width layer (`moe_fused.rs`, `--rows` rows,
//! chains of `--depth` launches an evaluation: bound by reading each row's experts), thread B the wide stock-op layer
//! over `--wide` rows (bound by its matrix products). Each alone, then both at once, then two of a kind.
//!
//!   dsv41-overlap-lab <model_dir> [--layer 5] [--shard 0/4] [--rows 6] [--wide 2048] [--depth 200] [--secs 4]
//!
//! `--sums A,B`: the decode question with the cross-Mac sums in it. Every layer of a chain ends in a hop to a CPU stream
//! and back (A thousand multiplications there for a chain of one tile, B thousand for one of two, stand in for the
//! exchange; the hand-off is MLX's own, run with MLX_METAL_FAST_SYNCH=1 as the serving cluster does), and the next
//! layer's launch waits for it. Calibrate A and B so a hop costs what a sum of that many rows costs in a graph. One stream doing
//! two six-row tiles and one hop a layer (how twelve rows run today) against two streams, each with its own CPU
//! stream, doing one tile and one hop a layer. Prints row-layers a second; 0 is the same chains with no hop.
//!
//! `--one-launch` (add `--check-only` for the value checks alone): one stream, no hop: a step's 7 to 16 rows as mlx-serve tiles them (six rows a launch at most) against one
//! launch for all rows (the kernels take the row count as a template argument), with a check that the values agree.
//!
//! `--hcstage [--side-ops N]`: mlx-serve's fused mHC stage with expand as the server launches it against the same
//! kernel with several mix logits a projection threadgroup (`kernels/hc_stage_kp.metal`). Needs no checkpoint.
//!
//! `--hcin` (with a model folder and `--layer`): a sublayer's whole input stage (`FusedMixes::input_stage_launch`)
//! against the two calls it replaces and the reference chain: values, mixing weights, us a stage.
//!
//! `--prenorm`: the mHC input stage (collapse, then RMSNorm) as one launch (`hc::hc_pre_norm_launch`) against the
//! reference chain: value differences, and us a stage in a chain of dependent stages. Needs no checkpoint.
//!
//! `--beside` (with `--sums A,B`): that decode chain of two tiles and a hop a layer on one stream, a wide pass on
//! another, each alone and both at once.

use std::{
    sync::{atomic::{AtomicBool, Ordering}, Arc, Barrier},
    time::Instant,
};

use deepseek_v41_mlx::{moe_fused::FusedMoe, weights::Checkpoint};
use mlx_rs::{error::Exception, ops::{concatenate_axis, indexing::IndexOp}, with_new_default_stream, Array, Device, Dtype, Stream};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Decode,
    Wide,
    /// A decode chain with a hop after every layer: this many six-row tiles a layer.
    Tp(i32),
    /// A decode chain on the GPU alone (no hop): these row counts as one launch each, a layer.
    Rows(&'static [i32]),
    /// `Rows` with a hop to the CPU stream and back after every layer (the cross-Mac sum's stand-in), as a serving
    /// step has: each layer's launches then start after a GPU-side wait instead of straight after the layer before.
    RowsHop(&'static [i32]),
    /// Two tiles a layer and one hop, as `Tp(2)`, but the second tile's launch goes to a second GPU stream: the
    /// layers stay in step (one sum a layer for all rows), only the two tiles of a layer may overlap.
    Split,
}

struct Opts {
    model_dir: String,
    layer: usize,
    shard: (i32, i32),
    rows: i32,
    wide: i32,
    depth: usize,
    secs: f64,
    /// Thousands of CPU-stream multiplications a hop, for chains of one tile and of two (0: no hop).
    hop: (usize, usize),
}

/// The stand-in for a cross-Mac sum: MLX hands `x` over to the CPU stream `cpu` (a copy there), `konst.len()`
/// multiplications there take the time an exchange would, and the [1, 1] result goes back to the GPU stream as a
/// collective's does. `konst` empty: no hop, the chain stays on the GPU.
fn hop(x: &Array, cpu: &Stream, konst: &Array) -> Result<Array, Exception> {
    if konst.size() == 0 {
        return Ok(x.clone());
    }
    let call = |f: &dyn Fn(*mut mlx_sys::mlx_array) -> i32| -> Result<Array, Exception> {
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            if f(&mut res) != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("a CPU-stream op of the hop failed"));
            }
            Ok(Array::from_ptr(res))
        }
    };
    let (lo, hi, st) = ([0i32, 0], [1i32, 1], [1i32, 1]);
    let first = |a: &Array| call(&|r| unsafe { mlx_sys::mlx_slice(r, a.as_ptr(), lo.as_ptr(), 2, hi.as_ptr(), 2, st.as_ptr(), 2, cpu.as_ptr()) });
    let cast = |a: &Array, d: Dtype| call(&|r| unsafe { mlx_sys::mlx_astype(r, a.as_ptr(), d.into(), cpu.as_ptr()) });
    let c = call(&|r| unsafe { mlx_sys::mlx_copy(r, x.as_ptr(), cpu.as_ptr()) })?;
    let d = cast(&first(&c)?, Dtype::Float32)?;
    let big = call(&|r| unsafe { mlx_sys::mlx_multiply(r, konst.as_ptr(), d.as_ptr(), cpu.as_ptr()) })?; // [1, n]
    cast(&first(&big)?, Dtype::Bfloat16)
}

fn rows_of(n: i32, seed: u64) -> Result<Array, Exception> {
    let mut s = seed | 1;
    let data: Vec<f32> = (0..n as usize * 5120)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        })
        .collect();
    Array::from_slice(&data, &[n, 5120]).as_dtype(Dtype::Bfloat16)
}

/// What a worker runs: built and evaluated on the main thread (a checkpoint's lazy loads do not finish on a stream a
/// new thread makes), then moved to the worker, which only launches on its own GPU stream.
struct Job {
    kind: Kind,
    moe: deepseek_v41_mlx::moe::MoeLayer,
    fused: FusedMoe,
    x: Array,
    /// What a hop multiplies on the CPU stream (its length sets the hop's time).
    konst: Array,
}
// The lab's own promise: a job is used by one thread at a time (built here, then run there).
unsafe impl Send for Job {}

/// One layer over `inp`'s rows as an mlx-serve step runs it: every row routed once (the router's two launches over
/// all rows), then the up and down launches for each of `tiles` (row counts, in row order), joined. The job's layer
/// has `skip_quant` set: mlx-serve does not round the activations to FP8.
fn tiled(j: &Job, inp: &Array, tiles: &[i32]) -> Result<Array, Exception> {
    let (idx, wts) = j.fused.route(inp, j.moe.top_k)?;
    let mut lo = 0;
    let mut parts = Vec::new();
    for &t in tiles {
        parts.push(j.fused.forward_routed(&j.moe, &inp.index((lo..lo + t, ..)), &idx.index((lo..lo + t, ..)), &wts.index((lo..lo + t, ..)))?);
        lo += t;
    }
    if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        concatenate_axis(&parts, 0)
    }
}

fn step(o: &Opts, j: &Job, cpu: &Stream, gpu2: &Stream) -> Result<(), Exception> {
    match j.kind {
        Kind::Rows(tiles) => {
            let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16)?;
            let mut prev: Option<Array> = None;
            for _ in 0..o.depth {
                let inp = match &prev {
                    Some(p) => j.x.add(p.index((0..1, 0..1)).multiply(&zero)?)?,
                    None => j.x.clone(),
                };
                prev = Some(tiled(j, &inp, tiles)?);
            }
            prev.expect("depth > 0").eval()
        }
        Kind::RowsHop(tiles) => {
            let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16)?;
            let mut prev: Option<Array> = None;
            for _ in 0..o.depth {
                let inp = match &prev {
                    Some(p) => j.x.add(p.index((0..1, 0..1)).multiply(&zero)?)?,
                    None => j.x.clone(),
                };
                prev = Some(hop(&tiled(j, &inp, tiles)?, cpu, &j.konst)?);
            }
            prev.expect("depth > 0").eval()
        }
        Kind::Split => {
            let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16)?;
            let mut prev: Option<Array> = None;
            for _ in 0..o.depth {
                let inp = match &prev {
                    Some(p) => j.x.add(p.index((0..1, 0..1)).multiply(&zero)?)?,
                    None => j.x.clone(),
                };
                let a = j.fused.forward(&j.moe, &inp.index((0..o.rows, ..)))?;
                let xb = inp.index((o.rows..2 * o.rows, ..));
                let b = with_new_default_stream(gpu2.clone(), || j.fused.forward(&j.moe, &xb))?;
                let z = concatenate_axis(&[a, b], 0)?;
                prev = Some(hop(&z, cpu, &j.konst)?);
            }
            prev.expect("depth > 0").eval()
        }
        Kind::Tp(tiles) => {
            let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16)?;
            let mut prev: Option<Array> = None;
            for _ in 0..o.depth {
                // The same fresh rows every layer, so they keep choosing different experts; the layer before enters
                // as a zero, which is what makes this layer's launches wait for its hop.
                let inp = match &prev {
                    Some(p) => j.x.add(p.index((0..1, 0..1)).multiply(&zero)?)?,
                    None => j.x.clone(),
                };
                let parts = (0..tiles).map(|t| j.fused.forward(&j.moe, &inp.index((t * o.rows..(t + 1) * o.rows, ..)))).collect::<Result<Vec<_>, _>>()?;
                let z = if tiles == 1 { parts[0].clone() } else { concatenate_axis(&parts, 0)? };
                prev = Some(hop(&z, cpu, &j.konst)?);
            }
            prev.expect("depth > 0").eval()
        }
        Kind::Decode => {
            let mut y = j.x.clone();
            for _ in 0..o.depth {
                y = j.fused.forward(&j.moe, &y)?;
            }
            y.eval()
        }
        Kind::Wide => j.moe.partial(&j.x, true)?.eval(),
    }
}

fn job(o: &Opts, kind: Kind, seed: u64) -> Result<Job, Exception> {
    let mut ckpt = Checkpoint::open(&o.model_dir)?;
    let moe = ckpt.moe_layer(o.layer, 6, 1.5, 10.0)?.shard(o.shard.0, o.shard.1)?;
    let mut fused = FusedMoe::new(&moe)?;
    fused.skip_quant = matches!(kind, Kind::Rows(_) | Kind::RowsHop(_)); // the server's flavour for the tile comparison; the other modes as measured before
    let x = rows_of(
        match kind {
            Kind::Decode => o.rows,
            Kind::Wide => o.wide,
            Kind::Tp(tiles) => tiles * o.rows,
            Kind::Split => 2 * o.rows,
            Kind::Rows(tiles) | Kind::RowsHop(tiles) => tiles.iter().sum(),
        },
        seed,
    )?;
    x.eval()?;
    let k = match kind {
        Kind::Tp(1) => o.hop.0,
        Kind::Tp(_) | Kind::Split | Kind::RowsHop(_) => o.hop.1,
        _ => 0,
    };
    let konst = Array::from_slice(&vec![1.0f32; k * 1000], &[k as i32 * 1000]);
    konst.eval()?;
    let j = Job { kind, moe, fused, x, konst };
    step(o, &j, &Stream::new_with_device(&Device::cpu()), &Stream::new_with_device(&Device::gpu()))?; // weights resident, kernels compiled (on the main thread's streams)
    Ok(j)
}

fn run(o: &Arc<Opts>, kinds: &[Kind]) -> Vec<f64> {
    let jobs: Vec<Job> = kinds.iter().enumerate().map(|(i, &k)| job(o, k, 0x9E37_79B9 + i as u64 * 7919).expect("job")).collect();
    let start = Arc::new(Barrier::new(kinds.len() + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let handles: Vec<_> = jobs
        .into_iter()
        .map(|j| {
            let (o, start, stop) = (o.clone(), start.clone(), stop.clone());
            std::thread::spawn(move || {
                with_new_default_stream(Stream::new_with_device(&Device::gpu()), || -> Result<(u64, f64), String> {
                    let cpu = Stream::new_with_device(&Device::cpu()); // this worker's own CPU stream for its hops
                    let gpu2 = Stream::new_with_device(&Device::gpu()); // and a second GPU stream (used by `Split` only)
                    step(&o, &j, &cpu, &gpu2).map_err(|e| format!("{e:?}"))?; // this stream's first pass
                    start.wait();
                    let t = Instant::now();
                    let mut n = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        step(&o, &j, &cpu, &gpu2).map_err(|e| format!("{e:?}"))?;
                        n += 1;
                    }
                    Ok((n, t.elapsed().as_secs_f64()))
                })
            })
        })
        .collect();
    start.wait();
    std::thread::sleep(std::time::Duration::from_secs_f64(o.secs));
    stop.store(true, Ordering::Relaxed);
    handles
        .into_iter()
        .zip(kinds)
        .map(|(h, &k)| {
            let (n, secs) = h.join().expect("worker thread").expect("worker");
            // decode: fused layer launches a second; wide: rows a second; a chain with hops: row-layers a second
            match k {
                Kind::Decode => n as f64 * o.depth as f64 / secs,
                Kind::Wide => n as f64 * o.wide as f64 / secs,
                Kind::Tp(tiles) => n as f64 * o.depth as f64 * (tiles * o.rows) as f64 / secs,
                Kind::Split => n as f64 * o.depth as f64 * (2 * o.rows) as f64 / secs,
                Kind::Rows(_) | Kind::RowsHop(_) => n as f64 * o.depth as f64 / secs, // layers a second
            }
        })
        .collect()
}

/// Values of `got` that differ from `want`, and the largest difference in steps (ulps) of `want`'s value in its type
/// (bf16: 8 significant bits; float32: 24).
fn ulps(got: &Array, want: &Array) -> Result<(usize, f32), Exception> {
    let bits = if want.dtype() == Dtype::Float32 && got.dtype() == Dtype::Float32 { 23 } else { 7 };
    let (g, w) = (got.as_dtype(Dtype::Float32)?.flatten(None, None)?, want.as_dtype(Dtype::Float32)?.flatten(None, None)?);
    mlx_rs::transforms::eval([&g, &w])?;
    let (g, w) = (g.as_slice::<f32>(), w.as_slice::<f32>());
    let (mut n, mut worst) = (0usize, 0.0f32);
    for (a, b) in g.iter().zip(w) {
        if a != b {
            n += 1;
            let step = 2.0f32.powi(b.abs().max(1e-30).log2().floor() as i32 - bits);
            worst = worst.max((a - b).abs() / step);
        }
    }
    Ok((n, worst))
}

fn wqb(o: &Opts) -> Result<(), Exception> {
    use deepseek_v41_mlx::{hc::{rms_norm, FusedMixes}, in_proj::InProj, quant::quantize_activation, wq_b::WqB};
    let mut ckpt = Checkpoint::open(&o.model_dir)?;
    let block = ckpt.sparse_block(o.layer)?;
    let (a, hc, w, eps) = (&block.attn, &block.attn_hc, &block.attn_norm_weight, block.ffn.norm_eps);
    let b = &a.base;
    let wp = a.indexer.as_ref().map(|i| i.weights_proj_t.transpose_axes(&[1, 0])).transpose()?;
    let ip = InProj::new(&b.wq_a, &b.wkv, hc, w, eps, wp.as_ref(), None, false)?;
    let idx = a.indexer.as_ref().map(|i| (&i.wq_b, i.heads, i.dim, &b.rope));
    let k = WqB::new(&b.wq_b, &b.q_norm, &b.kv_norm, &b.rope, b.n_heads, b.head_dim, idx, b.norm_eps, hc.hc_eps, hc.sinkhorn_iters as i32)?;
    let split = FusedMixes::new(hc)?;
    let dim = w.shape()[0];
    for rows in [1, 2, 6] {
        let (k1, k2) = mlx_rs::random::split(&mlx_rs::random::key(500 + rows as u64)?, 2)?;
        let x = mlx_rs::random::normal::<f32>(&[rows, hc.n, dim], None, Some(1.2), Some(&k1))?.as_dtype(Dtype::Bfloat16)?;
        let pre = mlx_rs::random::uniform::<f32, f32>(0.05, 0.9, &[rows, hc.n], Some(&k2))?;
        let p = ip.run(&x, &pre)?;
        let pos: Vec<i32> = (0..rows).map(|r| 700 + r).collect();
        let got = k.run(&p.qa, &p.kv, &p.z, &pos)?;
        // the server's flavour on the same qa, kv, z: norms as MLX's rms_norm on bf16, the query latent not rounded
        let norm = |v: &Array, g: &Array| -> Result<Array, Exception> {
            let f = v.as_dtype(Dtype::Float32)?;
            let inv = f.multiply(&f)?.mean_axis(-1, true)?.add(Array::from_slice(&[b.norm_eps], &[1]))?.rsqrt()?;
            f.multiply(inv)?.as_dtype(Dtype::Bfloat16)?.multiply(g.as_dtype(Dtype::Bfloat16)?)
        };
        let (cos, sin) = b.rope.table(pos.iter().copied());
        let qr = norm(&p.qa, &b.q_norm)?;
        let q = b.rope.apply(&b.wq_b.project(&qr)?.reshape(&[rows, b.n_heads, b.head_dim])?, &cos, &sin, false)?;
        let kvn = norm(&p.kv, &b.kv_norm)?.reshape(&[rows, 1, b.head_dim])?;
        let kv_row = quantize_activation(&b.rope.apply(&kvn, &cos, &sin, false)?.reshape(&[rows, b.head_dim])?)?;
        let m = split.split_only(&p.z)?;
        let plain = b.head_dim - b.rope.dim;
        let mut pairs: Vec<(&str, Array, Array)> = vec![
            ("q before the rope tail", got.q.index((.., .., 0..plain)), q.index((.., .., 0..plain))),
            ("q rope tail", got.q.index((.., .., plain..)), q.index((.., .., plain..))),
            ("kv_row", got.kv_row.clone(), kv_row),
            ("pre", got.pre.clone(), m.pre),
            ("post", got.post.clone(), m.post),
            ("comb", got.comb.clone(), m.comb),
        ];
        if let (Some(qi), Some(ix)) = (&got.q_idx, &a.indexer) {
            let qq = b.rope.apply(&ix.wq_b.project(&qr)?.reshape(&[rows, ix.heads, ix.dim])?, &cos, &sin, false)?;
            let fp4 = deepseek_v41_mlx::quant::quantize_activation_fp4(&qq, 32, false)?.as_dtype(Dtype::Float32)?;
            pairs.push(("q_idx vs FP4-rounded", qi.clone(), fp4));
            pairs.push(("q_idx vs unrounded", qi.clone(), qq.as_dtype(Dtype::Float32)?));
        }
        let mut line = format!("{rows} row(s), values differing / largest difference over mean |value|:");
        for (name, g, wv) in &pairs {
            let (n, _) = ulps(g, wv)?;
            let (gf, wf) = (g.as_dtype(Dtype::Float32)?, wv.as_dtype(Dtype::Float32)?);
            line += &format!(" {name} {n}/{} {:.1e};", wv.size(), gf.subtract(&wf)?.abs()?.max(None)?.item::<f32>() / wf.abs()?.mean(None)?.item::<f32>());
        }
        println!("{line}");
        if rows > 1 {
            let mut worst = 0usize;
            for r in 0..rows {
                let one = k.run(&p.qa.index((r..r + 1, ..)), &p.kv.index((r..r + 1, ..)), &p.z.index((r..r + 1, ..)), &pos[r as usize..r as usize + 1])?;
                worst += ulps(&got.q.index((r..r + 1, .., ..)), &one.q)?.0 + ulps(&got.kv_row.index((r..r + 1, ..)), &one.kv_row)?.0 + ulps(&got.comb.index((r..r + 1, .., ..)), &one.comb)?.0;
                if let (Some(x), Some(y)) = (&got.q_idx, &one.q_idx) { worst += ulps(&x.index((r..r + 1, .., ..)), y)?.0; }
            }
            println!("   a row alone vs in the batch: {worst} values differ (q, kv_row, comb, q_idx)");
        }
    }
    // us a call in a chain of dependent calls: the launch against the ops it replaces (q norm, expansion, rope; the
    // key/value row's norm, rope and rounding; the split), each fed the same in_proj outputs
    let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16)?;
    for rows in [1, 2, 6] {
        let (k1, k2) = mlx_rs::random::split(&mlx_rs::random::key(900 + rows as u64)?, 2)?;
        let x = mlx_rs::random::normal::<f32>(&[rows, hc.n, dim], None, Some(1.2), Some(&k1))?.as_dtype(Dtype::Bfloat16)?;
        let pre = mlx_rs::random::uniform::<f32, f32>(0.05, 0.9, &[rows, hc.n], Some(&k2))?;
        let p = ip.run(&x, &pre)?;
        mlx_rs::transforms::eval([&p.qa, &p.kv, &p.z])?;
        let pos: Vec<i32> = (0..rows).map(|r| 700 + r).collect();
        let (cos, sin) = b.rope.table(pos.iter().copied());
        let mut us = [0.0f64; 3];
        for (mode, slot) in us.iter_mut().enumerate() {
            deepseek_v41_mlx::quant::set_fast(true);
            let mut best = f64::MAX;
            for _ in 0..4 {
                let clock = Instant::now();
                let mut prev: Option<Array> = None;
                for _ in 0..o.depth {
                    let qa = match &prev { Some(pv) => p.qa.add(pv.multiply(&zero)?)?, None => p.qa.clone() };
                    let acc = if mode == 2 {
                        let w = k.run(&qa, &p.kv, &p.z, &pos)?;
                        let mut acc = w.q.index((0..1, 0, 0..1)).add(w.kv_row.index((0..1, 0..1)))?.add(w.comb.index((0..1, 0, 0..1)).as_dtype(Dtype::Bfloat16)?)?;
                        if let Some(qi) = &w.q_idx { acc = acc.add(qi.index((0..1, 0, 0..1)).as_dtype(Dtype::Bfloat16)?)?; }
                        acc
                    } else {
                        // mode 0: the reference's ops (latent rounded to FP8); mode 1: the server's flavour as ops
                        let qr = rms_norm(&qa, &b.q_norm, b.norm_eps)?;
                        let qin = if mode == 0 { quantize_activation(&qr)? } else { qr.clone() };
                        let q = b.rope.apply(&b.wq_b.project(&qin)?.reshape(&[rows, b.n_heads, b.head_dim])?, &cos, &sin, false)?;
                        let kvn = rms_norm(&p.kv, &b.kv_norm, b.norm_eps)?.reshape(&[rows, 1, b.head_dim])?;
                        let kv_row = quantize_activation(&b.rope.apply(&kvn, &cos, &sin, false)?.reshape(&[rows, b.head_dim])?)?;
                        let m = split.split_only(&p.z)?;
                        let mut acc = q.index((0..1, 0, 0..1)).add(kv_row.index((0..1, 0..1)))?.add(m.comb.index((0..1, 0, 0..1)).as_dtype(Dtype::Bfloat16)?)?;
                        if let Some(ix) = &a.indexer {
                            let qq = b.rope.apply(&ix.wq_b.project(&qin)?.reshape(&[rows, ix.heads, ix.dim])?, &cos, &sin, false)?;
                            acc = acc.add(deepseek_v41_mlx::quant::quantize_activation_fp4(&qq, 32, false)?.index((0..1, 0, 0..1)).as_dtype(Dtype::Bfloat16)?)?;
                        }
                        acc
                    };
                    prev = Some(acc.reshape(&[1, 1])?);
                }
                prev.expect("depth").eval()?;
                best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
            }
            deepseek_v41_mlx::quant::set_fast(false);
            *slot = best;
        }
        println!("{rows} row(s): reference ops {:6.1} us a call, the same without the latent's rounding {:6.1}, the launch {:6.1}", us[0], us[1], us[2]);
    }
    Ok(())
}

fn inproj(o: &Opts) -> Result<(), Exception> {
    use deepseek_v41_mlx::{hc::{hc_pre_ops, rms_norm}, in_proj::InProj};
    let mut ckpt = Checkpoint::open(&o.model_dir)?;
    let (attn, hc_own, w_own, eps) = if o.layer < 2 {
        let b = ckpt.window_block(o.layer)?;
        (deepseek_v41_mlx::attn::SparseAttention { base: b.attn, compressor: None, indexer: None, ratio: 0, index_topk: 0, candidate: None }, b.attn_hc, b.attn_norm_weight, b.ffn.norm_eps)
    } else {
        let b = ckpt.sparse_block(o.layer)?;
        (b.attn, b.attn_hc, b.attn_norm_weight, b.ffn.norm_eps)
    };
    let (a, hc, w) = (&attn, &hc_own, &w_own);
    let wp = a.indexer.as_ref().map(|i| i.weights_proj_t.transpose_axes(&[1, 0])).transpose()?;
    let cw = match &a.compressor {
        Some(c) => Some(match &c.wgate_t {
            Some(g) => mlx_rs::ops::concatenate_axis(&[c.wkv_t.transpose_axes(&[1, 0])?, g.transpose_axes(&[1, 0])?], 0)?,
            None => c.wkv_t.transpose_axes(&[1, 0])?,
        }),
        None => None,
    };
    let ip = InProj::new(&a.base.wq_a, &a.base.wkv, hc, w, eps, wp.as_ref(), cw.as_ref(), a.ratio > 1)?;
    println!("layer {}: ratio {}, weights_proj rows {}, compressor rows {}", o.layer, a.ratio, wp.as_ref().map(|x| x.shape()[0]).unwrap_or(0), cw.as_ref().map(|x| x.shape()[0]).unwrap_or(0));
    let dim = w.shape()[0];
    let inputs = |rows: i32, seed: u64| -> Result<(Array, Array), Exception> {
        let (k1, k2) = mlx_rs::random::split(&mlx_rs::random::key(seed)?, 2)?;
        let h = mlx_rs::random::normal::<f32>(&[rows, hc.n, dim], None, Some(1.2), Some(&k1))?.as_dtype(Dtype::Bfloat16)?;
        let pre = mlx_rs::random::uniform::<f32, f32>(0.05, 0.9, &[rows, hc.n], Some(&k2))?;
        mlx_rs::transforms::eval([&h, &pre])?;
        Ok((h, pre))
    };
    let chain = |x: &Array, pre: &Array| -> Result<Vec<Array>, Exception> {
        let rows = x.shape()[0];
        // the server's flavour of the norm (MLX's rms_norm on bf16): the scaled value rounds to bf16, then the gain multiplies in bf16
        let h = if std::env::var("DSV41_LAB_REF_NORM").is_ok() {
            rms_norm(&hc_pre_ops(x, pre)?, w, eps)?
        } else {
            let hb = hc_pre_ops(x, pre)?.as_dtype(Dtype::Float32)?;
            let inv = hb.multiply(&hb)?.mean_axis(-1, true)?.add(Array::from_slice(&[eps], &[1]))?.rsqrt()?;
            hb.multiply(inv)?.as_dtype(Dtype::Bfloat16)?.multiply(w.as_dtype(Dtype::Bfloat16)?)?
        };
        let mut v = vec![h.clone(), a.base.wq_a.project(&h)?, a.base.wkv.project(&h)?];
        if let Some(i) = &a.indexer { v.push(h.matmul(&i.weights_proj_t)?); }
        if let Some(c) = &a.compressor {
            v.push(match &c.wgate_t {
                Some(g) => { let f = h.as_dtype(Dtype::Float32)?; mlx_rs::ops::concatenate_axis(&[f.matmul(c.wkv_t.as_dtype(Dtype::Float32)?)?, f.matmul(g.as_dtype(Dtype::Float32)?)?], 1)? }
                None => h.matmul(&c.wkv_t)?,
            });
        }
        let flat = x.reshape(&[rows, -1])?.as_dtype(Dtype::Float32)?;
        let inv = flat.multiply(&flat)?.mean_axis(-1, true)?.add(Array::from_slice(&[hc.norm_eps], &[1]))?.rsqrt()?;
        let n = hc.n as usize;
        let s3: Vec<f32> = hc.scale.as_dtype(Dtype::Float32)?.as_slice::<f32>().to_vec();
        let mut sc = vec![s3[0]; n]; sc.extend(std::iter::repeat(s3[1]).take(n)); sc.extend(std::iter::repeat(s3[2]).take(n * n));
        v.push(flat.matmul(&hc.fn_t)?.multiply(inv)?.multiply(Array::from_slice(&sc, &[sc.len() as i32]))?.add(&hc.base)?);
        Ok(v)
    };
    let fused = |x: &Array, pre: &Array| -> Result<Vec<Array>, Exception> {
        let r = ip.run(x, pre)?;
        let mut v = vec![r.h, r.qa, r.kv];
        if let Some(i) = r.iw { v.push(i); }
        if let Some(c) = r.comp { v.push(c); }
        v.push(r.z);
        Ok(v)
    };
    let mut names = vec!["h", "qa", "kv"];
    if a.indexer.is_some() { names.push("iw"); }
    if a.compressor.is_some() { names.push("comp"); }
    names.push("z");
    for rows in [1, 2, 6] {
        let (x, pre) = inputs(rows, 300 + rows as u64)?;
        let (got, want) = (fused(&x, &pre)?, chain(&x, &pre)?);
        let mut line = format!("{rows} row(s), launch vs chain, values differing / largest difference over the output's mean |value|:");
        for (i, name) in names.iter().enumerate() {
            let (n, _) = ulps(&got[i], &want[i])?;
            let (g, wv) = (got[i].as_dtype(Dtype::Float32)?, want[i].as_dtype(Dtype::Float32)?);
            let rel = g.subtract(&wv)?.abs()?.max(None)?.item::<f32>() / wv.abs()?.mean(None)?.item::<f32>();
            line += &format!(" {name} {n}/{} {rel:.1e};", want[i].size());
        }
        println!("{line}");
        if let (Some(ci), Some(c)) = (names.iter().position(|n| *n == "comp"), &a.compressor) {
            let (g, wv) = (got[ci].as_dtype(Dtype::Float32)?, want[ci].as_dtype(Dtype::Float32)?);
            let half = g.shape()[1] / if c.wgate_t.is_some() { 2 } else { 1 };
            let rel = |lo: i32, hi: i32| -> Result<f32, Exception> { Ok(g.index((.., lo..hi)).subtract(wv.index((.., lo..hi)))?.abs()?.max(None)?.item::<f32>() / wv.index((.., lo..hi)).abs()?.mean(None)?.item::<f32>()) };
            println!("   comp: largest difference over mean |value|: first half {:.2e}, rest {:.2e}; stored wkv {:?} {:?}", rel(0, half)?, if half < g.shape()[1] { rel(half, g.shape()[1])? } else { 0.0 }, c.wkv_t.shape(), c.wkv_t.dtype());
        }
        if rows > 1 {
            // does a row's result depend on the rows beside it? each row alone against the same row in the batch
            let (mut worst_l, mut worst_c) = (vec![0.0f32; names.len()], vec![0.0f32; names.len()]);
            for r in 0..rows {
                let (xr, pr) = (x.index((r..r + 1, .., ..)), pre.index((r..r + 1, ..)));
                let (gl, gc) = (fused(&xr, &pr)?, chain(&xr, &pr)?);
                for i in 0..names.len() {
                    worst_l[i] = worst_l[i].max(ulps(&got[i].index((r..r + 1, ..)), &gl[i])?.1);
                    worst_c[i] = worst_c[i].max(ulps(&want[i].index((r..r + 1, ..)), &gc[i])?.1);
                }
            }
            println!("   a row alone vs in the batch, largest difference in steps: launch {:?}, chain {:?}", worst_l, worst_c);
        }
    }
    let zero = Array::from_slice(&[0.0f32], &[1, 1, 1]).as_dtype(Dtype::Bfloat16)?;
    for rows in [1, 2, 6] {
        let (x, pre) = inputs(rows, 400 + rows as u64)?;
        let mut us = [0.0f64; 2];
        for (mode, slot) in us.iter_mut().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let clock = Instant::now();
                let mut prev: Option<Array> = None;
                for _ in 0..o.depth {
                    let xx = match &prev { Some(p) => x.add(p.multiply(&zero)?)?, None => x.clone() };
                    let v = if mode == 0 { chain(&xx, &pre)? } else { fused(&xx, &pre)? };
                    let mut acc = v[0].index((0..1, 0..1));
                    for t in &v[1..] { acc = acc.add(t.index((0..1, 0..1)).as_dtype(Dtype::Bfloat16)?)?; }
                    prev = Some(acc.reshape(&[1, 1, 1])?);
                }
                prev.expect("depth").eval()?;
                best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
            }
            *slot = best;
        }
        println!("{rows} row(s): op chain {:6.1} us a call, the launches {:6.1} us", us[0], us[1]);
    }
    Ok(())
}

fn hcstage(o: &Opts, args: &[String]) -> Result<(), Exception> {
    use deepseek_v41_mlx::fastk::{Launch, MetalKernel};
    const INS: [&str; 10] = ["x", "y", "spost", "scomb", "cpre", "w", "fn", "scale", "base", "eps"];
    const OUTS: [&str; 3] = ["h_out", "z", "x1"];
    let orig = MetalKernel::new("lab_hc_stage_x", &INS, &OUTS, concat!(include_str!("../kernels/hc_stage_head.metal"), include_str!("../kernels/hc_stage_load_expand.metal"), include_str!("../kernels/hc_stage_tail.metal")), "")?;
    let kpk = MetalKernel::new("lab_hc_stage_kp", &INS, &OUTS, include_str!("../kernels/hc_stage_kp.metal"), "")?;
    let (hc, dim, tg, mix) = (4, 5120, 1024, 24);
    let side_ops: usize = args.iter().position(|a| a == "--side-ops").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(0);
    let key = |i: u64| mlx_rs::random::key(7000 + i).unwrap();
    let inputs = |rows: i32| -> Result<Vec<Array>, Exception> {
        let x = mlx_rs::random::normal::<f32>(&[rows, hc, dim], None, Some(1.1), Some(&key(1)))?.as_dtype(Dtype::Bfloat16)?;
        let y = mlx_rs::random::normal::<f32>(&[rows, dim], None, Some(0.7), Some(&key(2)))?.as_dtype(Dtype::Bfloat16)?;
        let spost = mlx_rs::random::uniform::<f32, f32>(0.2, 1.8, &[rows, hc], Some(&key(3)))?;
        let scomb = mlx_rs::random::uniform::<f32, f32>(0.05, 0.45, &[rows, hc, hc], Some(&key(4)))?;
        let cpre = mlx_rs::random::uniform::<f32, f32>(0.05, 0.9, &[rows, hc], Some(&key(5)))?;
        let w = mlx_rs::random::uniform::<f32, f32>(0.3, 1.7, &[dim], Some(&key(6)))?.as_dtype(Dtype::Bfloat16)?;
        let fnw = mlx_rs::random::normal::<f32>(&[mix, hc * dim], None, Some(0.02), Some(&key(7)))?;
        let scale = mlx_rs::random::uniform::<f32, f32>(0.01, 0.2, &[mix], Some(&key(8)))?;
        let base = mlx_rs::random::normal::<f32>(&[mix], None, Some(0.5), Some(&key(9)))?;
        let eps = Array::from_slice(&[1e-6f32, 1e-6], &[2]);
        let v = vec![x, y, spost, scomb, cpre, w, fnw, scale, base, eps];
        mlx_rs::transforms::eval(v.iter())?;
        Ok(v)
    };
    // kp == 0: the server's kernel and geometry
    let launch = |ins: &[Array], x: &Array, kp: i32| -> Result<Vec<Array>, Exception> {
        let rows = x.shape()[0];
        let mut refs: Vec<&Array> = ins.iter().collect();
        refs[0] = x;
        let shapes: [&[i32]; 3] = [&[rows, dim], &[rows, mix], &[rows, hc, dim]];
        let outs = [(shapes[0], Dtype::Bfloat16), (shapes[1], Dtype::Float32), (shapes[2], Dtype::Bfloat16)];
        if kp == 0 {
            orig.apply(&refs, &Launch { outputs: &outs, grid: [(mix + 1) * tg, rows, 1], threadgroup: [tg, 1, 1], ints: &[("TG", tg), ("HC", hc), ("ND", dim / tg)], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })
        } else {
            kpk.apply(&refs, &Launch { outputs: &outs, grid: [(mix / kp + 1) * tg, rows, 1], threadgroup: [tg, 1, 1], ints: &[("TG", tg), ("HC", hc), ("ND", dim / tg), ("KP", kp)], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })
        }
    };
    let kps = [1, 2, 4, 6, 8, 12, 24];
    // values: every form against the server's kernel
    {
        let ins = inputs(12)?;
        let want = launch(&ins, &ins[0], 0)?;
        let mut line = String::from("values against the server's kernel (h_out, z, x1 differing):");
        for kp in kps {
            let got = launch(&ins, &ins[0], kp)?;
            let mut n = [0i64; 3];
            for i in 0..3 {
                let d = got[i].as_dtype(Dtype::Float32)?.subtract(want[i].as_dtype(Dtype::Float32)?)?.abs()?;
                n[i] = d.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>() as i64;
            }
            line += &format!(" KP={kp}: {}/{}/{}", n[0], n[1], n[2]);
        }
        println!("{line}");
    }
    let side_w: Vec<Array> = (0..40)
        .map(|i| {
            let w = mlx_rs::random::normal::<f32>(&[4096, 1024], None, Some(0.02), Some(&key(100 + i))).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
            w.eval().unwrap();
            w
        })
        .collect();
    let zero = Array::from_slice(&[0.0f32], &[1, 1, 1]).as_dtype(Dtype::Bfloat16)?;
    for rows in [1, 5, 6, 10, 12, 16] {
        let ins = inputs(rows)?;
        let sx = ins[1].index((.., 0..4096));
        let time = |kp: i32| -> Result<f64, Exception> {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let clock = Instant::now();
                let mut prev: Option<Array> = None;
                let mut acc: Option<Array> = None;
                for l in 0..o.depth {
                    let x = match &prev {
                        Some(p) => ins[0].add(p.multiply(&zero)?)?,
                        None => ins[0].clone(),
                    };
                    for k in 0..side_ops {
                        let sxl = sx.add(x.index((0..1, 0..1, 0..1)).reshape(&[1, 1])?.multiply(&zero.reshape(&[1, 1])?)?)?;
                        let y = sxl.matmul(&side_w[(l * side_ops + k) % side_w.len()])?.index((0..1, 0..1));
                        acc = Some(match acc { Some(a) => a.add(&y)?, None => y });
                    }
                    let out = launch(&ins, &x, kp)?;
                    // the next stage waits for all three results
                    prev = Some(out[0].index((0..1, 0..1)).add(out[1].index((0..1, 0..1)).as_dtype(Dtype::Bfloat16)?)?.reshape(&[1, 1, 1])?.add(out[2].index((0..1, 0..1, 0..1)))?);
                }
                let last = prev.expect("depth > 0");
                match &acc {
                    Some(a) => mlx_rs::transforms::eval([&last, a])?,
                    None => last.eval()?,
                }
                best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
            }
            Ok(best)
        };
        let base = time(0)?;
        let mut line = format!("{rows:2} rows{}: the server's launch (25 threadgroups a row) {base:6.1} us", if side_ops > 0 { format!(" with {side_ops} side products a layer") } else { String::new() });
        for kp in [2, 4, 6, 8, 12] {
            line += &format!(" | KP={kp} {:6.1}", time(kp)?);
        }
        println!("{line}");
    }
    Ok(())
}

fn hcin(o: &Opts) -> Result<(), Exception> {
    use deepseek_v41_mlx::hc::{hc_pre_norm_launch, hc_pre_ops, rms_norm, FusedMixes, Mixes};
    let mut ckpt = Checkpoint::open(&o.model_dir)?;
    let block = ckpt.sparse_block(o.layer)?;
    let (hc, w, eps) = (&block.attn_hc, &block.attn_norm_weight, block.ffn.norm_eps);
    let fmix = FusedMixes::new(hc)?;
    let (n, dim) = (hc.n, w.shape()[0]);
    // `--three`: three launches around MLX's projection; `--one`: one launch on one threadgroup a row; default: two
    // launches, the first on several threadgroups a row
    let form = if std::env::args().any(|a| a == "--three") { 3 } else if std::env::args().any(|a| a == "--one") { 1 } else { 2 };
    println!("the input stage as {}", match form { 3 => "three launches around MLX's projection (hc_in, matmul, hc_split2)", 1 => "ONE launch on one threadgroup a row (hc_in2)", _ => "two launches, the first on seven threadgroups a row (hc_in3, hc_split2)" });
    let stage = |h: &Array, pre: &Array| match form {
        3 => fmix.input_stage_launch(hc, h, pre, w, eps),
        1 => fmix.input_stage_one(hc, h, pre, w, eps),
        _ => fmix.input_stage_two(hc, h, pre, w, eps),
    };
    let inputs = |rows: i32, seed: u64| -> Result<(Array, Array), Exception> {
        let key = mlx_rs::random::key(seed)?;
        let (k1, k2) = mlx_rs::random::split(&key, 2)?;
        let h = mlx_rs::random::normal::<f32>(&[rows, n, dim], None, Some(1.2), Some(&k1))?.as_dtype(Dtype::Bfloat16)?;
        let pre = mlx_rs::random::uniform::<f32, f32>(0.05, 0.9, &[rows, n], Some(&k2))?;
        mlx_rs::transforms::eval([&h, &pre])?;
        Ok((h, pre))
    };
    let zero = Array::from_slice(&[0.0f32], &[1]);
    let count = |a: &Array| -> Result<i64, Exception> { Ok(a.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>() as i64) };
    // [x differing from the reference, x by more than one step, x differing from the two fused calls, coefficients
    // differing from the reference, coefficients differing from the two fused calls]
    let (mut tot_x, mut tot_c) = (0i64, 0i64);
    let mut diff = [0i64; 5];
    let mut worst = [0.0f32; 2]; // largest relative coefficient difference: against the reference, against the two fused calls
    let mut worst_abs = [0.0f32; 2]; // and the largest absolute one (the weights are of order 1)
    for (rows, seed) in [(1, 21u64), (6, 22), (16, 23), (64, 24), (256, 25)] {
        let (h, pre) = inputs(rows, seed)?;
        let (x_new, m_new) = stage(&h, &pre)?;
        let (x_ref, m_ref) = (rms_norm(&hc_pre_ops(&h, &pre)?, w, eps)?, hc.mixes(&h)?);
        let (x_old, m_old) = (hc_pre_norm_launch(&h, &pre, w, eps)?, fmix.mixes(hc, &h)?);
        let f = |a: &Array| a.as_dtype(Dtype::Float32);
        let d = f(&x_new)?.subtract(f(&x_ref)?)?.abs()?;
        let step = Array::from_slice(&[2.0f32], &[1]).power(mlx_rs::ops::maximum(f(&x_ref)?.abs()?, Array::from_slice(&[1e-30f32], &[1]))?.log2()?.floor()?.subtract(Array::from_slice(&[7.0f32], &[1]))?)?;
        tot_x += (rows * dim) as i64;
        diff[0] += count(&d.gt(&zero)?)?;
        diff[1] += count(&d.gt(&step)?)?;
        diff[2] += count(&f(&x_new)?.subtract(f(&x_old)?)?.abs()?.gt(&zero)?)?;
        let flat = |m: &Mixes| -> Result<Array, Exception> { mlx_rs::ops::concatenate_axis(&[m.pre.reshape(&[rows, -1])?, m.post.reshape(&[rows, -1])?, m.comb.reshape(&[rows, -1])?], 1) };
        let (c_new, c_ref, c_old) = (flat(&m_new)?, flat(&m_ref)?, flat(&m_old)?);
        tot_c += (rows * (2 + n) * n) as i64;
        for (i, other) in [&c_ref, &c_old].into_iter().enumerate() {
            let dc = c_new.subtract(other)?.abs()?;
            diff[3 + i] += count(&dc.gt(&zero)?)?;
            let rel = dc.divide(mlx_rs::ops::maximum(other.abs()?, Array::from_slice(&[1e-30f32], &[1]))?)?.max(None)?.item::<f32>();
            worst[i] = worst[i].max(rel);
            worst_abs[i] = worst_abs[i].max(dc.max(None)?.item::<f32>());
        }
    }
    println!("sublayer input: {} of {tot_x} values differ from the reference chain ({:.4}%), {} by more than one step of the stream's dtype; {} differ from the two fused calls", diff[0], 100.0 * diff[0] as f64 / tot_x as f64, diff[1], diff[2]);
    println!("mixing weights: {} of {tot_c} differ from the reference chain (largest difference {:.2e} absolute, {:.2e} relative to the weight); {} differ from the two fused calls (largest {:.2e} absolute, {:.2e} relative)", diff[3], worst_abs[0], worst[0], diff[4], worst_abs[1], worst[1]);
    for rows in [1, 6, 12] {
        let (h, pre) = inputs(rows, 200 + rows as u64)?;
        let zero3 = Array::from_slice(&[0.0f32], &[1, 1, 1]).as_dtype(Dtype::Bfloat16)?;
        let mut us = [0.0f64; 2];
        for (mode, slot) in us.iter_mut().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let clock = Instant::now();
                let mut prev: Option<Array> = None;
                for _ in 0..o.depth {
                    let hh = match &prev {
                        Some(p) => h.add(p.multiply(&zero3)?)?,
                        None => h.clone(),
                    };
                    let (x, m) = if mode == 0 { (hc_pre_norm_launch(&hh, &pre, w, eps)?, fmix.mixes(hc, &hh)?) } else { stage(&hh, &pre)? };
                    // both results feed the next stage, as a sublayer uses both
                    prev = Some(x.index((0..1, 0..1)).add(m.comb.index((0..1, 0..1, 0..1)).reshape(&[1, 1])?.as_dtype(Dtype::Bfloat16)?)?.reshape(&[1, 1, 1])?);
                }
                prev.expect("depth > 0").eval()?;
                best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
            }
            *slot = best;
        }
        println!("{rows:2} rows: collapse+norm launch and the mixes' op chain {:6.1} us a stage, the input stage on its launches {:6.1} us ({:+.1} us)", us[0], us[1], us[1] - us[0]);
    }
    Ok(())
}

fn dense(o: &Opts) -> Result<(), Exception> {
    let layers = 40usize;
    let key = mlx_rs::random::key(20261126)?;
    let mut was = Vec::new();
    let mut wbs = Vec::new();
    for l in 0..layers {
        let (ka, kb) = mlx_rs::random::split(&mlx_rs::random::split(&key, 2 * layers as i32)?.0, 2)?; // any two keys
        let _ = l;
        // stored as [out, in] like the kept copies; the product takes the transposed view
        let wa = mlx_rs::random::normal::<f32>(&[2, 1024, 4096], None, Some(0.02), Some(&ka))?.as_dtype(Dtype::Bfloat16)?;
        let wb = mlx_rs::random::normal::<f32>(&[5120, 2048], None, Some(0.02), Some(&kb))?.as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&wa, &wb])?;
        was.push(wa);
        wbs.push(wb);
    }
    println!("{layers} layers of weights: wo_a {} MiB and wo_b {} MiB a layer in bf16", 2 * 1024 * 4096 * 2 / (1 << 20), 5120 * 2048 * 2 / (1 << 20));
    for rows in [1, 3, 5, 6, 10, 12, 16] {
        let x = mlx_rs::random::normal::<f32>(&[2, rows, 4096], None, None, None)?.as_dtype(Dtype::Bfloat16)?;
        x.eval()?;
        let zero = Array::from_slice(&[0.0f32], &[1, 1, 1]).as_dtype(Dtype::Bfloat16)?;
        let mut us = [0.0f64; 3];
        for (mode, slot) in us.iter_mut().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let clock = Instant::now();
                let mut prev: Option<Array> = None;
                for d in 0..o.depth {
                    let (wa, wb) = (&was[d % layers], &wbs[d % layers]);
                    let h = match &prev {
                        Some(p) => x.add(p.index((0..1, 0..1)).reshape(&[1, 1, 1])?.multiply(&zero)?)?,
                        None => x.clone(),
                    };
                    // wo_a: each group's rows against its [4096 -> 1024] weight; wo_b on the joined [rows, 2048]
                    let a = if mode == 2 { h.index((.., .., 0..1024)) } else { h.matmul(wa.transpose_axes(&[0, 2, 1])?)? }; // [2, rows, 1024]
                    let a = a.transpose_axes(&[1, 0, 2])?.reshape(&[rows, 2048])?;
                    prev = Some(if mode == 0 { a.matmul(wb.transpose_axes(&[1, 0])?)? } else { a.index((.., 0..1024)) });
                }
                prev.expect("depth > 0").eval()?;
                best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
            }
            *slot = best;
        }
        println!("{rows:2} rows: wo_a + wo_b {:6.1} us a layer; wo_a alone {:6.1}; the chain with neither product {:6.1}  =>  wo_a about {:5.1}, wo_b about {:5.1}", us[0], us[1], us[2], us[1] - us[2], us[0] - us[1]);
    }
    Ok(())
}

fn prenorm(o: &Opts) -> Result<(), Exception> {
    use deepseek_v41_mlx::hc::{hc_pre_launch, hc_pre_norm_launch, hc_pre_ops, rms_norm};
    let (n, dim, eps) = (4, 5120, 1e-6f32);
    let rnd = |count: usize, seed: u64, lo: f32, hi: f32| -> Vec<f32> {
        let mut s = seed | 1;
        (0..count)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                lo + (hi - lo) * ((s >> 40) as f32 / (1u64 << 24) as f32)
            })
            .collect()
    };
    let inputs = |rows: i32, seed: u64| -> Result<(Array, Array, Array), Exception> {
        let x = Array::from_slice(&rnd((rows * n * dim) as usize, seed, -3.0, 3.0), &[rows, n, dim]).as_dtype(Dtype::Bfloat16)?;
        let pre = Array::from_slice(&rnd((rows * n) as usize, seed + 1, 0.05, 0.9), &[rows, n]);
        let w = Array::from_slice(&rnd(dim as usize, seed + 2, 0.2, 2.0), &[dim]).as_dtype(Dtype::Bfloat16)?;
        mlx_rs::transforms::eval([&x, &pre, &w])?;
        Ok((x, pre, w))
    };
    // Values: one launch against the reference chain on stock ops, and against the chain with the collapse's launch.
    let (mut total, mut differ, mut far, mut differ_l) = (0i64, 0i64, 0i64, 0i64);
    for (rows, seed) in [(1, 11u64), (6, 12), (16, 13), (64, 14), (256, 15)] {
        let (x, pre, w) = inputs(rows, seed)?;
        let got = hc_pre_norm_launch(&x, &pre, &w, eps)?.as_dtype(Dtype::Float32)?;
        let want = rms_norm(&hc_pre_ops(&x, &pre)?, &w, eps)?.as_dtype(Dtype::Float32)?;
        let want_l = rms_norm(&hc_pre_launch(&x, &pre)?, &w, eps)?.as_dtype(Dtype::Float32)?;
        let d = got.subtract(&want)?.abs()?;
        // one step of the stream's dtype at the reference's magnitude: 2^(floor(log2 |v|) - 7)
        let step = Array::from_slice(&[2.0f32], &[1]).power(mlx_rs::ops::maximum(want.abs()?, Array::from_slice(&[1e-30f32], &[1]))?.log2()?.floor()?.subtract(Array::from_slice(&[7.0f32], &[1]))?)?;
        let zero = Array::from_slice(&[0.0f32], &[1]);
        let c = |a: &Array| -> Result<i64, Exception> { Ok(a.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>() as i64) };
        total += (rows * dim) as i64;
        differ += c(&d.gt(&zero)?)?;
        far += c(&d.gt(&step)?)?;
        differ_l += c(&got.subtract(&want_l)?.abs()?.gt(&zero)?)?;
    }
    println!("values: {differ} of {total} differ from the reference chain ({:.4}%), {far} by more than one step of the stream's dtype; {differ_l} differ from the chain with the collapse's launch", 100.0 * differ as f64 / total as f64);
    // Cost: a chain of dependent stages on one stream (each stage's stream is the first one's plus a zero taken
    // from the stage before), the chain as the crate runs it today (collapse launch, then RMSNorm on stock ops)
    // against the one launch.
    for rows in [1, 6, 12] {
        let (x, pre, w) = inputs(rows, 100 + rows as u64)?;
        let zero = Array::from_slice(&[0.0f32], &[1, 1, 1]).as_dtype(Dtype::Bfloat16)?;
        let mut us = [0.0f64; 2];
        for (mode, slot) in us.iter_mut().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let clock = Instant::now();
                let mut prev: Option<Array> = None;
                for _ in 0..o.depth {
                    let h = match &prev {
                        Some(p) => x.add(p.index((0..1, 0..1)).reshape(&[1, 1, 1])?.multiply(&zero)?)?,
                        None => x.clone(),
                    };
                    prev = Some(if mode == 0 { rms_norm(&hc_pre_launch(&h, &pre)?, &w, eps)? } else { hc_pre_norm_launch(&h, &pre, &w, eps)? });
                }
                prev.expect("depth > 0").eval()?;
                best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
            }
            *slot = best;
        }
        println!("{rows:2} rows: collapse launch + RMSNorm on stock ops {:6.1} us a stage, one launch {:6.1} us ({:+.1} us)", us[0], us[1], us[1] - us[0]);
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-overlap-lab <model_dir> [--layer N] [--shard r/s] [--rows R] [--wide W] [--depth D] [--secs S]").clone();
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let shard = opt("--shard").unwrap_or_else(|| "0/4".into());
    let (r, n) = shard.split_once('/').expect("--shard r/s");
    let o = Arc::new(Opts {
        model_dir,
        layer: opt("--layer").map(|v| v.parse().unwrap()).unwrap_or(5),
        shard: (r.parse().unwrap(), n.parse().unwrap()),
        rows: opt("--rows").map(|v| v.parse().unwrap()).unwrap_or(6),
        wide: opt("--wide").map(|v| v.parse().unwrap()).unwrap_or(2048),
        depth: opt("--depth").map(|v| v.parse().unwrap()).unwrap_or(200),
        secs: opt("--secs").map(|v| v.parse().unwrap()).unwrap_or(4.0),
        hop: opt("--sums")
            .map(|v| {
                let (a, b) = v.split_once(',').unwrap_or((v.as_str(), v.as_str()));
                (a.parse().unwrap(), b.parse().unwrap())
            })
            .unwrap_or((0, 0)),
    });
    if args.iter().any(|a| a == "--wqb") {
        // The ported `wq_b` launch after the ported `in_proj`, against the reference ops on the same inputs.
        wqb(&o).expect("wqb");
        return;
    }
    if args.iter().any(|a| a == "--inproj") {
        // The ported `in_proj` launches against the op chain (bf16 flavour: no FP8 rounding of the activation), with a
        // real layer's weights: values of every output, then us a call in a chain of dependent calls.
        inproj(&o).expect("inproj");
        return;
    }
    if args.iter().any(|a| a == "--hcstage") {
        // mlx-serve's fused mHC stage with expand (`hc_stage_x`: the launch a saved GPU profile shows at 134-198 us
        // each, 12-19% of a decode step's GPU time) as the server launches it (1 + 24 threadgroups a row, each
        // rebuilding the expanded stream) against the same kernel with KP mix logits a projection threadgroup
        // (1 + 24 / KP threadgroups a row): values, then us a launch in a chain of dependent stages. No checkpoint.
        hcstage(&o, &args).expect("hcstage");
        return;
    }
    if args.iter().any(|a| a == "--hcin") {
        // A sublayer's whole input stage (`FusedMixes::input_stage_launch`) against the two calls it replaces and
        // against the reference chain, with a real layer's hyper-connection weights: values, then us a stage.
        hcin(&o).expect("hcin");
        return;
    }
    if args.iter().any(|a| a == "--dense") {
        // What the attention output projections cost at decode width as mlx-serve runs them since u90: dense bf16
        // copies and MLX's product. One rank's shapes on four Macs: wo_a two groups of [1024, 4096], wo_b
        // [5120, 2048]; forty layers' weights in turn (random: only the cost matters), a chain of dependent stages.
        dense(&o).expect("dense");
        return;
    }
    if args.iter().any(|a| a == "--prenorm") {
        // The mHC input stage (collapse the copies, then RMSNorm) as one launch against the reference chain: how far
        // the values are apart, and what a stage costs in a chain of dependent stages on one stream. No checkpoint.
        prenorm(&o).expect("prenorm");
        return;
    }
    if args.iter().any(|a| a == "--one-launch") {
        // One GPU stream, no hop: a step's rows as mlx-serve tiles them (at most six a launch, as even as they come)
        // against one launch for all of them, and against two wider tiles where that is a third way.
        const CASES: &[(&[i32], &[&[i32]])] = &[
            (&[4, 3], &[&[7]]),
            (&[4, 4], &[&[8]]),
            (&[5, 5], &[&[10]]),
            (&[6, 6], &[&[12]]),
            (&[5, 5, 4], &[&[14], &[7, 7]]),
            (&[6, 5, 5], &[&[16], &[8, 8]]),
            (&[5, 5, 5, 5], &[&[20], &[10, 10]]),
            (&[6, 6, 6, 6], &[&[24], &[12, 12]]),
            (&[6, 6, 5, 5, 5, 5], &[&[32], &[16, 16]]),
        ];
        // The same rows through both ways give the same values?
        for (tiles, rows) in [(&[6, 6][..], 12), (&[6, 5, 5][..], 16), (&[4, 3][..], 7), (&[6, 6, 6, 6][..], 24), (&[6, 6, 5, 5, 5, 5][..], 32)] {
            let j = job(&o, Kind::Rows(match rows { 12 => &[6, 6], 16 => &[6, 5, 5], 24 => &[6, 6, 6, 6], 32 => &[6, 6, 5, 5, 5, 5], _ => &[4, 3] }), 0x51ED_270B + rows as u64).expect("job");
            let (a, b) = (tiled(&j, &j.x, tiles).expect("tiles"), tiled(&j, &j.x, &[rows]).expect("one launch"));
            let d = a.as_dtype(Dtype::Float32).unwrap().subtract(b.as_dtype(Dtype::Float32).unwrap()).unwrap().abs().unwrap();
            let differ = d.gt(Array::from_slice(&[0.0f32], &[1])).unwrap().as_dtype(Dtype::Int32).unwrap().sum(None).unwrap();
            let size = a.as_dtype(Dtype::Float32).unwrap().abs().unwrap().mean(None).unwrap();
            println!("{rows} rows as {tiles:?} against one launch: {} of {} values differ (largest difference {:.3e}; mean |value| {:.3e})", differ.item::<i32>(), rows * 5120, d.max(None).unwrap().item::<f32>(), size.item::<f32>());
        }
        if args.iter().any(|a| a == "--dups") {
            // What rows that pick the SAME experts cost: twelve rows in one launch, made of 12, 6, 3 or 1 different
            // rows repeated (a repeated row routes to the same six experts), against six and three different rows.
            // If a repeated pick is nearly free, the GPU's caches already do what a kernel that reads each chosen
            // expert once would do.
            let j = job(&o, Kind::Rows(&[12]), 0xD0_0D).expect("job");
            let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16).unwrap();
            let time = |x: &Array, rows: i32| -> f64 {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let clock = Instant::now();
                    let mut prev: Option<Array> = None;
                    for _ in 0..o.depth {
                        let inp = match &prev {
                            Some(p) => x.add(p.index((0..1, 0..1)).multiply(&zero).unwrap()).unwrap(),
                            None => x.clone(),
                        };
                        prev = Some(tiled(&j, &inp, &[rows]).unwrap());
                    }
                    prev.unwrap().eval().unwrap();
                    best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
                }
                best
            };
            for distinct in [12, 6, 3, 1] {
                let base = j.x.index((0..distinct, ..));
                let copies: Vec<Array> = (0..12 / distinct).map(|_| base.clone()).collect();
                let x = concatenate_axis(&copies, 0).unwrap();
                x.eval().unwrap();
                println!("12 rows in one launch, {distinct:2} different rows ({} picks of {} different experts at most): {:6.1} us a layer", 12 * 6, distinct * 6, time(&x, 12));
            }
            for rows in [6, 3, 1] {
                let x = j.x.index((0..rows, ..));
                println!("{rows:2} different rows in one launch: {:6.1} us a layer", time(&x, rows));
            }
            return;
        }
        if args.iter().any(|a| a == "--compile") {
            // What a row count costs the first time it is launched (its two kernels are compiled then) against the
            // second time: what a serving step would stall for once, for every new row count, without a warm-up.
            let j = job(&o, Kind::Rows(&[16]), 0xC0_FFEE).expect("job");
            for rows in 7..=16 {
                let x = j.x.index((0..rows, ..));
                let mut ms = [0.0f64; 2];
                for slot in ms.iter_mut() {
                    let clock = Instant::now();
                    tiled(&j, &x, &[rows]).expect("launch").eval().expect("eval");
                    *slot = clock.elapsed().as_secs_f64() * 1e3;
                }
                println!("{rows:2} rows in one launch: first use {:7.2} ms, second {:5.2} ms", ms[0], ms[1]);
            }
            return;
        }
        if args.iter().any(|a| a == "--check-only") {
            return;
        }
        if args.iter().any(|a| a == "--side") {
            // Why the serving step showed no gain from one wide launch: is the launch's advantage only that it leaves
            // less of the GPU idle around it? Give the chain SIDE WORK, as a serving step has (state updates, the next
            // stage's mixes, the indexer: launches that do not depend on the expert stage and that the GPU may run
            // beside it): `--side-ops` independent products a layer (bf16 [rows, 4096] x [4096, 1024], each on its own
            // weight), consumed only at the end of the chain. If tiles and one launch then cost the same, the wide
            // launch only filled what the lone chain left idle.
            let side_ops: usize = args.iter().position(|a| a == "--side-ops").and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(4);
            let j = job(&o, Kind::Rows(&[16]), 0x51DE).expect("job");
            let ws: Vec<Array> = (0..40)
                .map(|i| {
                    let w = mlx_rs::random::normal::<f32>(&[4096, 1024], None, Some(0.02), Some(&mlx_rs::random::key(900 + i).unwrap())).unwrap().as_dtype(Dtype::Bfloat16).unwrap();
                    w.eval().unwrap();
                    w
                })
                .collect();
            let zero = Array::from_slice(&[0.0f32], &[1, 1]).as_dtype(Dtype::Bfloat16).unwrap();
            let time = |tiles: &[i32], side: usize| -> f64 {
                let rows: i32 = tiles.iter().sum();
                let x = j.x.index((0..rows, ..));
                let sx = j.x.index((0..rows, 0..4096));
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let clock = Instant::now();
                    let mut prev: Option<Array> = None;
                    let mut acc: Option<Array> = None;
                    for l in 0..o.depth {
                        let inp = match &prev {
                            Some(p) => x.add(p.index((0..1, 0..1)).multiply(&zero).unwrap()).unwrap(),
                            None => x.clone(),
                        };
                        // side work of this layer: depends on the layer's input only, nothing waits for it
                        for k in 0..side {
                            let sxl = sx.add(inp.index((0..1, 0..1)).multiply(&zero).unwrap()).unwrap();
                            let y = sxl.matmul(&ws[(l * side + k) % ws.len()]).unwrap().index((0..1, 0..1));
                            acc = Some(match acc { Some(a) => a.add(&y).unwrap(), None => y });
                        }
                        prev = Some(tiled(&j, &inp, tiles).unwrap());
                    }
                    let last = prev.unwrap();
                    match &acc {
                        Some(a) => mlx_rs::transforms::eval([&last, a]).unwrap(),
                        None => last.eval().unwrap(),
                    }
                    best = best.min(clock.elapsed().as_secs_f64() * 1e6 / o.depth as f64);
                }
                best
            };
            for (tiles, wide) in [(&[5, 5][..], &[10][..]), (&[6, 6][..], &[12][..]), (&[5, 5, 4][..], &[14][..])] {
                let rows: i32 = tiles.iter().sum();
                let (a0, b0) = (time(tiles, 0), time(wide, 0));
                let (a1, b1) = (time(tiles, side_ops), time(wide, side_ops));
                let (a2, b2) = (time(tiles, 2 * side_ops), time(wide, 2 * side_ops));
                println!("{rows:2} rows, us a layer, tiles / one launch: alone {a0:6.1} / {b0:6.1} ({:+5.1}) | with {side_ops} side products a layer {a1:6.1} / {b1:6.1} ({:+5.1}) | with {} {a2:6.1} / {b2:6.1} ({:+5.1})", b0 - a0, b1 - a1, 2 * side_ops, b2 - a2);
            }
            return;
        }
        if args.iter().any(|a| a == "--hop") {
            // The same comparison with a hop after every layer (`--sums A,B` sets its CPU work; needs
            // MLX_METAL_FAST_SYNCH=1 to be the serving cluster's hand-off). ONLY on a GPU that may be left pinned:
            // a process killed inside such a wait never exits.
            for (tiles, wide) in [(&[4, 4][..], &[8][..]), (&[5, 5][..], &[10][..]), (&[6, 6][..], &[12][..]), (&[5, 5, 4][..], &[14][..]), (&[6, 5, 5][..], &[16][..])] {
                let (t, w): (&'static [i32], &'static [i32]) = (Box::leak(tiles.to_vec().into_boxed_slice()), Box::leak(wide.to_vec().into_boxed_slice()));
                let rows: i32 = t.iter().sum();
                let (a0, b0) = (run(&o, &[Kind::Rows(t)])[0], run(&o, &[Kind::Rows(w)])[0]);
                let (a1, b1) = (run(&o, &[Kind::RowsHop(t)])[0], run(&o, &[Kind::RowsHop(w)])[0]);
                println!("{rows:2} rows: no hop: tiles {:6.1} us a layer, one launch {:6.1} ({:+5.1} us) | a hop a layer: tiles {:6.1}, one launch {:6.1} ({:+5.1} us)", 1e6 / a0, 1e6 / b0, 1e6 / b0 - 1e6 / a0, 1e6 / a1, 1e6 / b1, 1e6 / b1 - 1e6 / a1);
            }
            return;
        }
        for (tiles, others) in CASES {
            let rows: i32 = tiles.iter().sum();
            let base = run(&o, &[Kind::Rows(tiles)])[0];
            let mut line = format!("{rows:2} rows: tiles {tiles:?} {:6.1} us a layer", 1e6 / base);
            for w in others.iter() {
                let v = run(&o, &[Kind::Rows(w)])[0];
                line += &format!(" | {w:?} {:6.1} us ({:+5.1}%)", 1e6 / v, 100.0 * (base / v - 1.0));
            }
            println!("{line}");
        }
        return;
    }
    if args.iter().any(|a| a == "--beside") {
        // A prompt-style wide pass beside decode rows, the decode chain as it really runs: fresh rows every layer,
        // two tiles and one hop a layer (`--sums A,B` sets the hop).
        let rows = o.rows as f64;
        let dec = run(&o, &[Kind::Tp(2)])[0];
        let wide = run(&o, &[Kind::Wide])[0];
        let both = run(&o, &[Kind::Tp(2), Kind::Wide]);
        println!("decode rows alone (two {}-row tiles and a hop a layer): {dec:8.0} row-layers a second ({:6.1} us a layer)", o.rows, 2e6 * rows / dec);
        println!("wide chunk alone ({} rows a pass):                    {wide:8.0} rows a second ({:.2} ms a pass)", o.wide, o.wide as f64 / wide * 1e3);
        println!("both at once: decode {:8.0} ({:3.0}% of alone), wide {:8.0} ({:3.0}% of alone): together {:3.0}%", both[0], 100.0 * both[0] / dec, both[1], 100.0 * both[1] / wide, 100.0 * (both[0] / dec + both[1] / wide));
        return;
    }
    if args.iter().any(|a| a == "--sums") {
        let rows = o.rows as f64;
        let one1 = run(&o, &[Kind::Tp(1)])[0];
        let one2 = run(&o, &[Kind::Tp(2)])[0];
        let two: f64 = run(&o, &[Kind::Tp(1), Kind::Tp(1)]).iter().sum();
        let two2: f64 = run(&o, &[Kind::Tp(2), Kind::Tp(2)]).iter().sum();
        println!("hop = {},000 CPU-stream multiplications a layer for one tile, {},000 for two ({} rows a tile)", o.hop.0, o.hop.1, o.rows);
        println!("  one stream, one tile a layer:   {one1:8.0} row-layers a second ({:6.1} us a layer)", 1e6 * rows / one1);
        println!("  one stream, two tiles a layer:  {one2:8.0} row-layers a second ({:6.1} us a layer)", 2e6 * rows / one2);
        println!("  two streams, one tile each:     {two:8.0} row-layers a second ({:+5.1}% against one stream with two tiles)", 100.0 * (two / one2 - 1.0));
        println!("  two streams, two tiles each:    {two2:8.0} row-layers a second ({:+5.1}% against one stream with two tiles)", 100.0 * (two2 / one2 - 1.0));
        let split = run(&o, &[Kind::Split])[0];
        println!("  layers in step, second tile on a second GPU stream: {split:8.0} row-layers a second ({:6.1} us a layer, {:+5.1}% against one stream with two tiles)", 2e6 * rows / split, 100.0 * (split / one2 - 1.0));
        return;
    }
    let a = run(&o, &[Kind::Decode])[0];
    let b = run(&o, &[Kind::Wide])[0];
    println!("decode rows alone ({} rows a launch): {a:9.0} fused expert layers a second ({:.1} us a layer)", o.rows, 1e6 / a);
    println!("wide chunk alone ({} rows a pass):    {b:9.0} rows a second through the expert layer ({:.2} ms a pass)", o.wide, o.wide as f64 / b * 1e3);
    let ab = run(&o, &[Kind::Decode, Kind::Wide]);
    println!("both at once: decode {:9.0} ({:3.0}% of alone), wide {:9.0} ({:3.0}% of alone): together {:3.0}%", ab[0], 100.0 * ab[0] / a, ab[1], 100.0 * ab[1] / b, 100.0 * (ab[0] / a + ab[1] / b));
    let aa = run(&o, &[Kind::Decode, Kind::Decode]);
    println!("two decode streams at once: {:9.0} + {:9.0}: together {:3.0}% of one alone", aa[0], aa[1], 100.0 * (aa[0] + aa[1]) / a);
    let bb = run(&o, &[Kind::Wide, Kind::Wide]);
    println!("two wide streams at once:   {:9.0} + {:9.0}: together {:3.0}% of one alone", bb[0], bb[1], 100.0 * (bb[0] + bb[1]) / b);
}
