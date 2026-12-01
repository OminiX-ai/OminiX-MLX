//! Kernel lab for the decode attention (`attn_fused.rs`) on made-up keys: the per-row launch against stock ops, and
//! what a layer's attention costs by rows, requests and splits.
//!
//!   dsv41-attn-lab [--heads 16] [--window 128] [--picks 512] [--cache 50000] [--iters 20] [--depth 40] [--layers 1]
//!
//! `--layers N` gives every chained call its own keys (N sets, used in turn), as the layers of a decode step have: with
//! 1 the same keys are read by every call and stay in the GPU's caches.
//!
//! `--heads 16` is what one Mac of a four-way tensor split computes (64 heads in all). Timings chain `--depth` calls in
//! ONE graph (each call's rows are the next call's queries), as a decode step chains its layers, so a call's cost is
//! its launches and not an evaluation's fixed wait.

use std::time::Instant;

use deepseek_v41_mlx::attn_fused::{fewest_splits, splits_for, AttnRow, FusedAttn, Slot, D, SLOTS};
use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp, maximum},
    transforms::eval,
    Array, Dtype,
};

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
    fn rows(&mut self, n: i32, scale: f32) -> Result<Array, Exception> {
        let data: Vec<f32> = (0..(n * D) as usize).map(|_| self.normal() * scale).collect();
        Array::from_slice(&data, &[n, D]).as_dtype(Dtype::Bfloat16)
    }
}

/// One request's keys.
struct Keys {
    ring: Array,
    comp: Array,
    topk: Array,
    picks: Vec<i32>,
}

/// Stock ops: one row's heads `[heads, 512]` (f32) over its keys in the kernel's order.
#[allow(clippy::too_many_arguments)]
fn reference(q: &Array, keys: &Keys, row: &AttnRow, k: i32, window: i32, cap: i32, scale: f32, sink: &Array) -> Result<Array, Exception> {
    let lo = (row.kpos - window + 1).max(0);
    let ring_idx: Vec<i32> = (lo..=row.kpos).map(|p| p % cap).collect();
    let mut rows = keys.ring.take_axis(Array::from_slice(&ring_idx, &[ring_idx.len() as i32]), 0)?;
    if k > 0 {
        let at = (row.trow * k) as usize;
        let valid: Vec<i32> = keys.picks[at..at + k as usize].iter().copied().filter(|&c| c >= 0 && c < row.nc).collect();
        if !valid.is_empty() {
            rows = concatenate_axis(&[rows, keys.comp.take_axis(Array::from_slice(&valid, &[valid.len() as i32]), 0)?], 0)?;
        }
    }
    let kf = rows.as_dtype(Dtype::Float32)?;
    let s = q.as_dtype(Dtype::Float32)?.matmul(kf.t())?.multiply(Array::from_slice(&[scale], &[1]))?; // [heads, keys]
    let sink = sink.expand_dims(-1)?;
    let top = maximum(s.max_axis(-1, true)?, &sink)?;
    let w = s.subtract(&top)?.exp()?;
    let total = w.sum_axis(-1, true)?.add(sink.subtract(&top)?.exp()?)?;
    w.matmul(&kf)?.divide(total)
}

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: i32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(default);
    let (heads, window, picks, cache) = (opt("--heads", 16), opt("--window", 128), opt("--picks", 512), opt("--cache", 50_000));
    let (iters, depth) = (opt("--iters", 20) as usize, opt("--depth", 40) as usize);
    let layers = opt("--layers", 1).max(1) as usize;
    let cap = window;
    let scale = 1.0 / (D as f32).sqrt();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    // The one-launch rotation against the stock-op chain (both directions), on 96 vectors of 512 values.
    {
        use deepseek_v41_mlx::attn::Rope;
        let rope = Rope::new(64, 10000.0);
        let x = rng.rows(6 * 16, 2.0)?.reshape(&[6, 16, D])?;
        let (cos, sin) = rope.table(1000..1006);
        for inverse in [false, true] {
            let (a, b) = (rope.apply_ops(&x, &cos, &sin, inverse)?, rope.apply_launch(&x, &cos, &sin, inverse)?);
            let differ = a.as_dtype(Dtype::Float32)?.subtract(b.as_dtype(Dtype::Float32)?)?.abs()?.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?;
            println!("rotation as one launch against stock ops ({}): {} of {} values differ", if inverse { "inverse" } else { "forward" }, differ.item::<i32>(), 6 * 16 * D);
        }
    }

    // The stream mixes as launches against their op chains, on 6 rows of a 4-copy, 5,120-wide stream.
    {
        use deepseek_v41_mlx::hc::{hc_post_launch, hc_post_ops, hc_pre_launch, hc_pre_ops, set_post_order};
        let (rows, n, dim) = (6i32, 4i32, 5120i32);
        let mut vals = |count: i32, scale: f32| -> Vec<f32> { (0..count).map(|_| rng.normal() * scale).collect() };
        let x = Array::from_slice(&vals(rows * n * dim, 1.5), &[rows, n, dim]).as_dtype(Dtype::Bfloat16)?;
        let y = Array::from_slice(&vals(rows * dim, 1.0), &[rows, dim]).as_dtype(Dtype::Bfloat16)?;
        let pre = Array::from_slice(&vals(rows * n, 0.5), &[rows, n]);
        let post = Array::from_slice(&vals(rows * n, 0.5), &[rows, n]);
        let comb = Array::from_slice(&vals(rows * n * n, 0.5), &[rows, n, n]);
        let differ = |a: &Array, b: &Array| -> Result<i32, Exception> {
            Ok(a.as_dtype(Dtype::Float32)?.subtract(b.as_dtype(Dtype::Float32)?)?.abs()?.gt(Array::from_slice(&[0.0f32], &[1]))?.as_dtype(Dtype::Int32)?.sum(None)?.item::<i32>())
        };
        println!("stream collapse (hc_pre) as one launch against stock ops: {} of {} values differ", differ(&hc_pre_ops(&x, &pre)?, &hc_pre_launch(&x, &pre)?)?, rows * dim);
        let want = hc_post_ops(&y, &x, &post, &comb)?;
        for (order, label) in [(0, "in order"), (1, "in reverse"), (2, "in pairs"), (3, "fused multiply-adds")] {
            set_post_order(order);
            println!("stream write-back (hc_post) as one launch, products summed {label}: {} of {} values differ", differ(&want, &hc_post_launch(&y, &x, &post, &comb)?)?, rows * n * dim);
        }
        set_post_order(0);
    }

    let fused = FusedAttn::new()?;
    // Six requests' keys, each with its own ring, compressed rows and a pick table of 16 rows.
    let mut keys = Vec::new();
    for _ in 0..SLOTS {
        let ring = rng.rows(cap, 1.0)?;
        let comp = rng.rows(cache, 1.0)?;
        let picks_v: Vec<i32> = (0..16 * picks.max(1)).map(|i| if i % 97 == 5 { -1 } else { (rng.unit() * cache as f32) as i32 }).collect();
        let topk = Array::from_slice(&picks_v, &[16, picks.max(1)]);
        eval([&ring, &comp, &topk])?;
        keys.push(Keys { ring, comp, topk, picks: picks_v });
    }
    let sink_v: Vec<f32> = (0..heads).map(|_| rng.normal() * 0.5).collect();
    let sink = Array::from_slice(&sink_v, &[heads]);
    let queries = |rng: &mut Rng, r: i32| -> Result<Array, Exception> {
        let q = rng.rows(r * heads, 1.5)?.reshape(&[r, heads, D])?;
        q.eval()?;
        Ok(q)
    };
    let slots = |n: usize| -> Vec<Slot> { keys[..n].iter().map(|k| Slot { ring: &k.ring, comp: (picks > 0).then_some(&k.comp), topk: (picks > 0).then_some(&k.topk) }).collect() };
    let total = window + picks;
    // `--splits N` in place of the stock rule (a kernel with 32-key splits wants ceil(keys / 32)).
    let wide = match opt("--splits", 0) {
        0 => splits_for(total).expect("too many keys for one row"),
        n => n,
    };
    let few = fewest_splits(total).unwrap();
    println!("heads {heads}, window {window}, picks {picks} of {cache} cached rows: {total} keys a row, {wide} splits for a lone row, {few} at least");

    // ---- the launch against stock ops
    for (label, n_slots, per_slot) in [("8 requests, one row each", SLOTS, 1i32), ("one request, 6 rows", 1, 6), ("3 requests, 2 rows each", 3, 2)] {
        let r = n_slots as i32 * per_slot;
        let q = queries(&mut rng, r)?;
        let rows: Vec<AttnRow> = (0..r).map(|i| AttnRow { kpos: 1000 + 37 * (i / per_slot) + i % per_slot, rpos: 0, slot: i / per_slot, nc: cache - 100 * (i / per_slot), trow: i % per_slot }).collect();
        for splits in [wide, few] {
            let got = fused.heads(&q, &rows, &slots(n_slots), picks, window, cap, scale, splits, &sink, None)?.as_dtype(Dtype::Float32)?;
            let mut want = Vec::new();
            for (i, row) in rows.iter().enumerate() {
                want.push(reference(&q.index((i as i32, .., ..)), &keys[row.slot as usize], row, picks, window, cap, scale, &sink)?);
            }
            let want = mlx_rs::ops::stack_axis(&want, 0)?;
            let diff = got.subtract(&want)?.abs()?;
            let (dmax, wmax, wmean) = (diff.max(None)?, want.abs()?.max(None)?, want.abs()?.mean(None)?);
            eval([&dmax, &wmax, &wmean])?;
            println!(
                "{label}, {splits} splits: largest |launch - stock ops| {:.5} (stock: largest {:.3}, mean {:.4}; one bf16 step at the largest is {:.5})",
                dmax.item::<f32>(),
                wmax.item::<f32>(),
                wmean.item::<f32>(),
                wmax.item::<f32>() / 128.0
            );
        }
    }

    // `--spin SECONDS`: nothing but chains of the partials launch for that long (for a profiler), then exit.
    let spin = opt("--spin", 0);
    if spin > 0 {
        let q = queries(&mut rng, 1)?;
        let rows = [AttnRow { kpos: 1000, rpos: 0, slot: 0, nc: cache, trow: 0 }];
        let sl = slots(1);
        let t = Instant::now();
        let mut calls = 0usize;
        while t.elapsed().as_secs() < spin as u64 {
            let mut y = q.clone();
            for _ in 0..depth {
                let p = fused.partials(&y, &rows, &sl, picks, window, cap, scale, wide)?;
                y = p.acc.index((.., .., 0, ..)).as_dtype(Dtype::Bfloat16)?;
            }
            y.eval()?;
            calls += depth;
        }
        println!("spun {calls} partials launches in {:.1} s: {:.1} microseconds each", t.elapsed().as_secs_f64(), t.elapsed().as_secs_f64() * 1e6 / calls as f64);
        return Ok(());
    }

    // ---- what it costs: `depth` calls chained in one graph
    let chain = |q0: &Array, f: &dyn Fn(&Array) -> Result<Array, Exception>| -> Result<f64, Exception> {
        let run = || -> Result<(), Exception> {
            let mut y = q0.clone();
            for _ in 0..depth {
                y = f(&y)?;
            }
            y.eval()
        };
        for _ in 0..3 {
            run()?;
        }
        let mut best = f64::MAX;
        for _ in 0..iters {
            let t = Instant::now();
            run()?;
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / depth as f64);
        }
        Ok(best)
    };
    // The other layers' keys: a call of the chain reads set (call % layers).
    let mut sets: Vec<Vec<Keys>> = Vec::new();
    for _ in 1..layers {
        let mut set = Vec::new();
        for _ in 0..SLOTS {
            let ring = rng.rows(cap, 1.0)?;
            let comp = rng.rows(cache, 1.0)?;
            let picks_v: Vec<i32> = (0..16 * picks.max(1)).map(|_| (rng.unit() * cache as f32) as i32).collect();
            let topk = Array::from_slice(&picks_v, &[16, picks.max(1)]);
            eval([&ring, &comp, &topk])?;
            set.push(Keys { ring, comp, topk, picks: picks_v });
        }
        sets.push(set);
    }
    let set_slots = |layer: usize, n: usize| -> Vec<Slot> {
        let ks = if layer == 0 { &keys } else { &sets[layer - 1] };
        ks[..n].iter().map(|k| Slot { ring: &k.ring, comp: (picks > 0).then_some(&k.comp), topk: (picks > 0).then_some(&k.topk) }).collect()
    };
    let call = std::cell::Cell::new(0usize);
    println!("microseconds a call (partials + merge), best of {iters} runs of {depth} chained calls, {layers} key set(s) in turn:");
    for (label, per_slot) in [("requests of one row", 1i32), ("rows of one request", 0)] {
        for r in [1i32, 2, 3, 4, 6, 8, 12, 16] {
            let n_slots = if per_slot == 1 { (r as usize).min(SLOTS) } else { 1 };
            if per_slot == 1 && r as usize > SLOTS {
                continue;
            }
            let q = queries(&mut rng, r)?;
            let rows: Vec<AttnRow> = (0..r).map(|i| AttnRow { kpos: 1000 + i, rpos: 0, slot: if per_slot == 1 { i } else { 0 }, nc: cache, trow: if per_slot == 1 { 0 } else { i } }).collect();
            let all: Vec<Vec<Slot>> = (0..layers).map(|l| set_slots(l, n_slots)).collect();
            let next = || {
                call.set(call.get() + 1);
                &all[call.get() % layers]
            };
            let one = chain(&q, &|y| fused.heads(y, &rows, next(), picks, window, cap, scale, wide, &sink, None))?;
            let lean = chain(&q, &|y| fused.heads(y, &rows, next(), picks, window, cap, scale, few, &sink, None))?;
            // one launch a row, joined (how per-request launches run)
            let each = chain(&q, &|y| {
                let sl = next();
                let mut parts = Vec::new();
                for (i, row) in rows.iter().enumerate() {
                    let qi = y.index((i as i32..i as i32 + 1, .., ..));
                    parts.push(fused.heads(&qi, std::slice::from_ref(row), sl, picks, window, cap, scale, wide, &sink, None)?);
                }
                concatenate_axis(&parts, 0)
            })?;
            println!("  {r:2} {label}: one launch {one:7.1} ({:5.1} a row), with {few} splits {lean:7.1} ({:5.1} a row), a launch a row {each:7.1}", one / r as f64, lean / r as f64);
        }
    }
    // ---- where a call's time goes: the partials launch alone (its first split's rows cast back to queries), and that
    // cast alone
    for r in [1i32, 6] {
        let q = queries(&mut rng, r)?;
        let rows: Vec<AttnRow> = (0..r).map(|i| AttnRow { kpos: 1000 + i, rpos: 0, slot: 0, nc: cache, trow: i }).collect();
        let all: Vec<Vec<Slot>> = (0..layers).map(|l| set_slots(l, 1)).collect();
        let next = || {
            call.set(call.get() + 1);
            &all[call.get() % layers]
        };
        let pair = chain(&q, &|y| fused.heads(y, &rows, next(), picks, window, cap, scale, wide, &sink, None))?;
        let part = chain(&q, &|y| {
            let p = fused.partials(y, &rows, next(), picks, window, cap, scale, wide)?;
            p.acc.index((.., .., 0, ..)).as_dtype(Dtype::Bfloat16)
        })?;
        let cast = chain(&q, &|y| y.as_dtype(Dtype::Float32)?.as_dtype(Dtype::Bfloat16))? / 2.0;
        println!("  {r} row(s): partials + merge {pair:.1}, partials + one cast {part:.1}, one cast {cast:.1}  =>  partials about {:.1}, merge about {:.1}", part - cast, pair - (part - cast));
        // The same chains split into building the graph (host only, the GPU idle) and evaluating it.
        let split = |f: &dyn Fn(&Array) -> Result<Array, Exception>| -> Result<(f64, f64), Exception> {
            let (mut build, mut run) = (f64::MAX, f64::MAX);
            for i in 0..iters + 2 {
                let t = Instant::now();
                let mut y = q.clone();
                for _ in 0..depth {
                    y = f(&y)?;
                }
                let b = t.elapsed().as_secs_f64() * 1e6 / depth as f64;
                let t = Instant::now();
                y.eval()?;
                let e = t.elapsed().as_secs_f64() * 1e6 / depth as f64;
                if i >= 2 {
                    build = build.min(b);
                    run = run.min(e);
                }
            }
            Ok((build, run))
        };
        let (pb, pe) = split(&|y| fused.heads(y, &rows, next(), picks, window, cap, scale, wide, &sink, None))?;
        let (qb, qe) = split(&|y| {
            let p = fused.partials(y, &rows, next(), picks, window, cap, scale, wide)?;
            p.acc.index((.., .., 0, ..)).as_dtype(Dtype::Bfloat16)
        })?;
        let (cb, ce) = split(&|y| y.as_dtype(Dtype::Float32)?.as_dtype(Dtype::Bfloat16))?;
        println!("     building / evaluating a call: partials + merge {pb:.1} / {pe:.1}, partials + one cast {qb:.1} / {qe:.1}, two casts {cb:.1} / {ce:.1}");
    }
    Ok(())
}
