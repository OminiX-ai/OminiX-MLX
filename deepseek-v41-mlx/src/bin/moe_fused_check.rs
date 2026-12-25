//! The fused decode-width MoE (`moe_fused.rs`) against the stock-op layer (`moe.rs`) on the real checkpoint:
//! how far the outputs are apart and what each costs.
//!
//!   dsv41-moe-fused-check <model_dir> [--layer N] [--shard r/s] [--iters N] [--check <io.safetensors>]
//!
//! `--shard r/s` holds rank r's slice of an s-way tensor-parallel split (what one Mac of a cluster computes).
//! `--check` takes the rows from tensor `x` of a safetensors file instead of pseudo-random ones.

use std::time::Instant;

use deepseek_v41_mlx::{moe_fused::FusedMoe, weights::Checkpoint};
use mlx_rs::{error::Exception, ops::indexing::IndexOp, transforms::eval, Array, Dtype};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (((self.0 >> 40) as f32) + 0.5) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        (-2.0 * self.unit().ln()).sqrt() * (std::f32::consts::TAU * self.unit()).cos()
    }
}

fn io_h(path: &str) -> Result<Array, Exception> {
    let io = Array::load_safetensors(path).map_err(|e| Exception::custom(format!("{e:?}")))?;
    io.get("h").expect("tensor h").as_dtype(Dtype::Bfloat16)
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("usage: dsv41-moe-fused-check <model_dir> [--layer N] [--shard r/s] [--iters N] [--check file]");
    let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let layer: usize = opt("--layer").map(|v| v.parse().unwrap()).unwrap_or(6);
    let iters: usize = opt("--iters").map(|v| v.parse().unwrap()).unwrap_or(200);
    // Calls chained in one graph for the chained timings: 20 is a burst the GPU does not reach full speed in, 1000 is
    // what a decode step's steady stream of launches looks like.
    let chain_depth: usize = opt("--depth").map(|v| v.parse().unwrap()).unwrap_or(20);

    let mut ckpt = Checkpoint::open(model_dir)?;
    let moe = ckpt.moe_layer(layer, 6, 1.5, 10.0)?;
    let moe = match opt("--shard") {
        Some(v) => {
            let (r, n) = v.split_once('/').expect("--shard r/s");
            moe.shard(r.parse().unwrap(), n.parse().unwrap())?
        }
        None => moe,
    };
    // `--experts N` (lab): only the first N experts, in banks N/384 the size, to see what a launch owes to the size
    // of the bank it binds (the router then chooses among those N; outputs are another layer's, timings are the point).
    let moe = match opt("--experts") {
        Some(v) => {
            let n: i32 = v.parse().unwrap();
            let own = |a: Array| -> Array { a.contiguous().unwrap_or(a) };
            let cut = |p: &deepseek_v41_mlx::moe::Packed| deepseek_v41_mlx::moe::Packed { weight: own(p.weight.index((..n, .., ..))), scales: own(p.scales.index((..n, .., ..))), ..p.clone() };
            deepseek_v41_mlx::moe::MoeLayer {
                gate_wt: own(moe.gate_wt.index((.., ..n))),
                gate_bias: own(moe.gate_bias.index(..n)),
                routed: [cut(&moe.routed[0]), cut(&moe.routed[1]), cut(&moe.routed[2])],
                shared: moe.shared.clone(),
                top_k: moe.top_k,
                route_scale: moe.route_scale,
                swiglu_limit: moe.swiglu_limit,
            }
        }
        None => moe,
    };
    let mut resident: Vec<&Array> = vec![&moe.gate_wt, &moe.gate_bias];
    for p in moe.routed.iter().chain(moe.shared.iter()) {
        resident.push(&p.weight);
        resident.push(&p.scales);
    }
    eval(resident)?;
    let t = Instant::now();
    let mut fused = FusedMoe::new(&moe)?;
    println!("layer {layer}: fused gate/up banks built in {:.1} s", t.elapsed().as_secs_f64());
    let glue_stock = args.iter().any(|a| a == "--stock-glue");
    fused.stock_glue = glue_stock;
    fused.skip_quant = args.iter().any(|a| a == "--no-quant");
    if fused.skip_quant {
        println!("no FP8 rounding of activations (the bf16 flavour mlx-serve runs): outputs are compared with the fp8 flavour below, expect them apart");
    }
    println!("router and FP8 rounding: {}", if glue_stock { "MLX's stock ops (the reference's arithmetic)" } else { "fused launches" });

    // The one-launch FP8 rounding against the stock-op one, value for value, over magnitudes from 1e-6 to 1e4.
    {
        use deepseek_v41_mlx::quant::quantize_activation_ops as quantize_activation;
        let mut r = Rng(0xD1B54A32D192ED03);
        let data: Vec<f32> = (0..(512 * 2048) as usize).map(|i| r.normal() * 10f32.powf(-6.0 + 10.0 * ((i / 32) % 97) as f32 / 96.0)).collect();
        let x = Array::from_slice(&data, &[512, 2048]).as_dtype(Dtype::Bfloat16)?;
        let (a, b) = (quantize_activation(&x)?, fused.act_quant(&x)?);
        let differ = a.as_dtype(Dtype::Float32)?.ne(b.as_dtype(Dtype::Float32)?)?.as_dtype(Dtype::Int32)?.sum(None)?;
        println!("FP8 rounding, one launch against stock ops: {} of {} values differ", differ.item::<i32>(), 512 * 2048);
    }
    // The one-launch 4-bit rounding against the stock-op one: both scale kinds, both group sizes.
    {
        use deepseek_v41_mlx::quant::{quantize_activation_fp4_launch, quantize_activation_fp4_ops};
        let mut r = Rng(0x2545F4914F6CDD1D);
        let data: Vec<f32> = (0..(512 * 2048) as usize).map(|i| r.normal() * 10f32.powf(-6.0 + 10.0 * ((i / 32) % 97) as f32 / 96.0)).collect();
        let x = Array::from_slice(&data, &[512, 2048]).as_dtype(Dtype::Bfloat16)?;
        let xf = Array::from_slice(&data, &[512, 2048]);
        for (gs, e4m3) in [(16, true), (32, false), (32, true), (16, false)] {
            for (name, v) in [("bf16", &x), ("f32", &xf)] {
                let (a, b) = (quantize_activation_fp4_ops(v, gs, e4m3)?, quantize_activation_fp4_launch(v, gs, e4m3)?);
                let differ = a.as_dtype(Dtype::Float32)?.ne(b.as_dtype(Dtype::Float32)?)?.as_dtype(Dtype::Int32)?.sum(None)?;
                println!("4-bit rounding (groups of {gs}, {} scale, {name}), one launch against stock ops: {} of {} values differ", if e4m3 { "E4M3" } else { "power-of-two" }, differ.item::<i32>(), 512 * 2048);
            }
        }
    }
    // The fused router against the stock-op one.
    {
        let mut r = Rng(0xA0761D6478BD642F);
        let rows = 512;
        let mut same = 0;
        let mut wmax = 0.0f32;
        for chunk in 0..(rows / 6) {
            let data: Vec<f32> = (0..(6 * (moe.gate_wt.shape()[0])) as usize).map(|_| r.normal()).collect();
            let x = Array::from_slice(&data, &[6, moe.gate_wt.shape()[0]]).as_dtype(Dtype::Bfloat16)?;
            let (i0, w0) = moe.route(&x)?;
            let (i1, w1) = fused.route(&x, moe.top_k)?;
            let eq = i0.eq(&i1)?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>();
            same += eq;
            if eq == 6 * moe.top_k {
                wmax = wmax.max(w0.subtract(&w1)?.abs()?.max(None)?.item::<f32>());
            }
            let _ = chunk;
        }
        println!("router, launches against stock ops: {same} of {} picks equal; largest weight difference where a row's picks agree {wmax:.2e}", (rows / 6) * 6 * moe.top_k);
    }

    let dim = moe.routed[0].weight.shape()[2] * 8;
    let given = match opt("--check") {
        Some(path) => {
            let io = Array::load_safetensors(&path).map_err(|e| Exception::custom(format!("{e:?}")))?;
            Some(io.get("x").expect("tensor x").as_dtype(Dtype::Bfloat16)?)
        }
        None => None,
    };
    let mut rng = Rng(0x9E3779B97F4A7C15);
    for rows in [1i32, 2, 4, 6] {
        let x = match &given {
            Some(g) if g.shape()[0] >= rows => g.index(..rows),
            _ => {
                let data: Vec<f32> = (0..(rows * dim) as usize).map(|_| rng.normal()).collect();
                Array::from_slice(&data, &[rows, dim]).as_dtype(Dtype::Bfloat16)?
            }
        };
        x.eval()?;
        let reference = moe.forward(&x, false)?;
        let y = fused.forward(&moe, &x)?;
        eval([&reference, &y])?;
        let (rf, yf) = (reference.as_dtype(Dtype::Float32)?, y.as_dtype(Dtype::Float32)?);
        let diff = yf.subtract(&rf)?.abs()?;
        let scale = rf.abs()?.max(None)?;
        let mismatched = diff.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?;
        // A bf16 value's step is 2^-7 of its power of two: count the values further than two steps of the reference apart.
        let step = mlx_rs::ops::maximum(rf.abs()?, Array::from_slice(&[1e-30f32], &[1]))?.log2()?.floor()?.subtract(Array::from_slice(&[7.0f32], &[1]))?;
        let far = diff.gt(Array::from_slice(&[2.0f32], &[1]).power(&step)?.multiply(Array::from_slice(&[2.0f32], &[1]))?)?.as_dtype(Dtype::Int32)?.sum(None)?;
        eval([&diff, &scale, &mismatched, &far])?;
        // timing: each call evaluated
        let time = |f: &dyn Fn() -> Result<Array, Exception>| -> Result<f64, Exception> {
            for _ in 0..5 {
                f()?.eval()?;
            }
            let t = Instant::now();
            for _ in 0..iters {
                f()?.eval()?;
            }
            Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
        };
        let ms_ref = time(&|| moe.forward(&x, false))?;
        let ms_fused = time(&|| fused.forward(&moe, &x))?;
        println!(
            "rows {rows}: max |fused - stock| {:.4} (max |stock| {:.2}), {} of {} values differ, {} by more than two bf16 steps | stock {:.3} ms, fused {:.3} ms ({:.1}x)",
            diff.max(None)?.item::<f32>(),
            scale.item::<f32>(),
            mismatched.item::<i32>(),
            rows * dim,
            far.item::<i32>(),
            ms_ref,
            ms_fused,
            ms_ref / ms_fused
        );
    }

    // `--route-dump <file>`: the router's picks and weights for 4,096 made-up rows (every 16th with exact ties among its
    // largest scores), six rows a launch as a decode step has them, to compare two route kernels bit for bit.
    if let Some(path) = opt("--route-dump") {
        let mut idx_all = Vec::new();
        let mut wts_all = Vec::new();
        for call in 0..683 {
            let mut data: Vec<f32> = (0..(6 * dim) as usize).map(|_| rng.normal() * 2.0).collect();
            if call % 16 == 0 {
                for v in data.iter_mut() {
                    *v = (*v * 2.0).round() / 2.0; // coarse values: many equal scores
                }
            }
            let x = Array::from_slice(&data, &[6, dim]).as_dtype(Dtype::Bfloat16)?;
            let (i, w) = fused.route(&x, 6)?;
            eval([&i, &w])?;
            idx_all.extend_from_slice(i.as_slice::<u32>());
            wts_all.extend(w.as_slice::<f32>().iter().map(|v| v.to_bits()));
        }
        let text: Vec<String> = idx_all.iter().zip(&wts_all).map(|(i, w)| format!("{i}:{w:08x}")).collect();
        std::fs::write(&path, text.join("\n")).expect("write the route dump");
        println!("wrote {} picks to {path}", idx_all.len());
        return Ok(());
    }

    // As a decode step runs it: 20 layer calls chained in ONE graph and one evaluation, so a call's cost is its
    // launches and not an evaluation's fixed wait.
    for rows in [1i32, 2, 6] {
        let data: Vec<f32> = (0..(rows * dim) as usize).map(|_| rng.normal()).collect();
        let x = Array::from_slice(&data, &[rows, dim]).as_dtype(Dtype::Bfloat16)?;
        x.eval()?;
        let chain = |f: &dyn Fn(&Array) -> Result<Array, Exception>| -> Result<f64, Exception> {
            let depth = chain_depth;
            let run = || -> Result<(), Exception> {
                let mut y = x.clone();
                for _ in 0..depth {
                    y = f(&y)?;
                }
                y.eval()
            };
            for _ in 0..3 {
                run()?;
            }
            let t = Instant::now();
            let n = (iters / 10).max(5);
            for _ in 0..n {
                run()?;
            }
            Ok(t.elapsed().as_secs_f64() * 1e3 / (n * depth) as f64)
        };
        let ms_stock = chain(&|y| moe.forward(y, false))?;
        let ms_fused = chain(&|y| fused.forward(&moe, y))?;
        println!("chained, rows {rows}: stock {ms_stock:.3} ms a layer, fused {ms_fused:.3} ms a layer ({:.1}x)", ms_stock / ms_fused);
        // The router alone in the same kind of chain (its two launches, gate scores then the choice): the next call's
        // rows depend on its weights through three tiny ops, which are timed alone and subtracted.
        let glue = |y: &Array, w: &Array| -> Result<Array, Exception> { y.add(w.sum_axis(-1, true)?.multiply(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Bfloat16)?) };
        let ones = Array::from_slice(&vec![1.0f32; (rows * 6) as usize], &[rows, 6]);
        let ms_route = chain(&|y| {
            let (_, w) = fused.route(y, 6)?;
            glue(y, &w)
        })?;
        let ms_glue = chain(&|y| glue(y, &ones))?;
        let ms_gate = chain(&|y| glue(y, &fused.gate_logits(y)?))?;
        println!("          of the router: the score launch {:.1} us, the choice {:.1} us", (ms_gate - ms_glue) * 1e3, (ms_route - ms_gate) * 1e3);
        println!("          router alone {:.1} us (with its glue {:.1}, glue {:.1}); so gate/up and down {:.1} us", (ms_route - ms_glue) * 1e3, ms_route * 1e3, ms_glue * 1e3, (ms_fused - (ms_route - ms_glue)) * 1e3);
    }

    // Where a one-row call's time goes: the router, the FP8 activation rounding, and the rest.
    {
        use deepseek_v41_mlx::quant::quantize_activation;
        let data: Vec<f32> = (0..dim as usize).map(|_| rng.normal()).collect();
        let x = Array::from_slice(&data, &[1, dim]).as_dtype(Dtype::Bfloat16)?;
        x.eval()?;
        let n = moe.routed[0].weight.shape()[1];
        let act: Vec<f32> = (0..(7 * n) as usize).map(|_| rng.normal()).collect();
        let act = Array::from_slice(&act, &[1, 7, n]).as_dtype(Dtype::Bfloat16)?;
        act.eval()?;
        let time = |f: &dyn Fn() -> Result<Vec<Array>, Exception>| -> Result<f64, Exception> {
            for _ in 0..5 {
                eval(f()?.iter())?;
            }
            let t = Instant::now();
            for _ in 0..iters {
                eval(f()?.iter())?;
            }
            Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
        };
        let route = time(&|| {
            let (i, w) = moe.route(&x)?;
            Ok(vec![i, w])
        })?;
        let q_in = time(&|| Ok(vec![quantize_activation(&x)?]))?;
        let q_act = time(&|| Ok(vec![quantize_activation(&act)?]))?;
        let whole = time(&|| Ok(vec![fused.forward(&moe, &x)?]))?;
        println!("one row: router {route:.3} ms, FP8 rounding of the input {q_in:.3} ms and of the activation {q_act:.3} ms, whole fused call {whole:.3} ms (the two launches and the glue: {:.3} ms)", whole - route - q_in - q_act);
    }

    // The block's whole second half (mixes, norm, MoE, write back into the stream) against a reference file written
    // by `ffn_reference.py` (h, ap, h_out): the stock-op path is bit-identical to it.
    if let Some(path) = opt("--ffn") {
        let half = ckpt.ffn_half(layer)?;
        let fmix = deepseek_v41_mlx::hc::FusedMixes::new(&half.hc)?;
        {
            let h = io_h(&path)?;
            let (a, b) = (half.hc.mixes(&h)?, fmix.mixes(&half.hc, &h)?);
            let d = |x: &Array, y: &Array| -> Result<f32, Exception> { Ok(x.subtract(y)?.abs()?.max(None)?.item::<f32>()) };
            println!("mixing weights, one launch against stock ops over {} rows: largest difference pre {:.2e}, post {:.2e}, comb {:.2e}", h.shape()[0], d(&a.pre, &b.pre)?, d(&a.post, &b.post)?, d(&a.comb, &b.comb)?);
        }
        let io = Array::load_safetensors(&path).map_err(|e| Exception::custom(format!("{e:?}")))?;
        let h_all = io.get("h").expect("tensor h").as_dtype(Dtype::Bfloat16)?;
        let ap_all = io.get("ap").expect("tensor ap").as_dtype(Dtype::Float32)?;
        let want_all = io.get("h_out").expect("tensor h_out").as_dtype(Dtype::Float32)?;
        for rows in [1i32, 2, 4, 6] {
            let (h, ap, want) = (h_all.index(..rows), ap_all.index(..rows), want_all.index(..rows));
            eval([&h, &ap, &want])?;
            let (stock, _) = half.forward(&h, &ap, false, None)?;
            let (got, _) = half.forward_fused(&fused, Some(&fmix), &h, &ap)?;
            eval([&stock, &got])?;
            let d_stock = stock.as_dtype(Dtype::Float32)?.subtract(&want)?.abs()?;
            let d = got.as_dtype(Dtype::Float32)?.subtract(&want)?.abs()?;
            let differ = d.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?;
            let step = mlx_rs::ops::maximum(want.abs()?, Array::from_slice(&[1e-30f32], &[1]))?.log2()?.floor()?.subtract(Array::from_slice(&[7.0f32], &[1]))?;
            let far = d.gt(Array::from_slice(&[2.0f32], &[1]).power(&step)?.multiply(Array::from_slice(&[2.0f32], &[1]))?)?.as_dtype(Dtype::Int32)?.sum(None)?;
            let time = |f: &dyn Fn() -> Result<Array, Exception>| -> Result<f64, Exception> {
                for _ in 0..5 {
                    f()?.eval()?;
                }
                let t = Instant::now();
                for _ in 0..iters {
                    f()?.eval()?;
                }
                Ok(t.elapsed().as_secs_f64() * 1e3 / iters as f64)
            };
            // Twenty calls chained in one graph (each call's stream and mix feed the next), one evaluation.
            let chain = |f: &dyn Fn(&Array, &Array) -> Result<(Array, Array), Exception>| -> Result<f64, Exception> {
                let depth = 20;
                let run = || -> Result<(), Exception> {
                    let (mut hh, mut pp) = (h.clone(), ap.clone());
                    for _ in 0..depth {
                        let (a, b) = f(&hh, &pp)?;
                        hh = a;
                        pp = b;
                    }
                    hh.eval()
                };
                for _ in 0..3 {
                    run()?;
                }
                let t = Instant::now();
                let n = (iters / 10).max(5);
                for _ in 0..n {
                    run()?;
                }
                Ok(t.elapsed().as_secs_f64() * 1e3 / (n * depth) as f64)
            };
            let _ = &time;
            let ms_stock = chain(&|a, b| half.forward(a, b, false, None))?;
            let ms_fused = chain(&|a, b| half.forward_fused(&fused, Some(&fmix), a, b))?;
            println!(
                "second half, rows {rows}: stock vs reference max {:.4}; fused vs reference max {:.4} (max |reference| {:.1}), {} of {} values differ, {} by more than two bf16 steps | chained: stock {:.3} ms, fused {:.3} ms a call ({:.1}x)",
                d_stock.max(None)?.item::<f32>(),
                d.max(None)?.item::<f32>(),
                want.abs()?.max(None)?.item::<f32>(),
                differ.item::<i32>(),
                rows * 4 * dim,
                far.item::<i32>(),
                ms_stock,
                ms_fused,
                ms_stock / ms_fused
            );
        }
    }
    Ok(())
}
