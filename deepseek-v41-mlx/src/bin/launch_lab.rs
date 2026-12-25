//! What one dependent GPU launch costs by what the kernel uses: buffer bindings, threadgroup barriers, threadgroup
//! memory, outputs. Each variant copies its 8,192-value input (one threadgroup of 128 threads) and is timed as a chain
//! of `--depth` launches in one graph (build and evaluation apart).
//!
//!   dsv41-launch-lab [--depth 1000] [--iters 6]

use std::time::Instant;

use deepseek_v41_mlx::fastk::{Launch, MetalKernel};
use mlx_rs::{error::Exception, Array, Dtype};

const N: i32 = 8192;

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, default: usize| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(default);
    let (depth, iters) = (opt("--depth", 1000), opt("--iters", 6));
    let data: Vec<f32> = (0..N).map(|i| (i % 97) as f32 * 0.01).collect();
    let q = Array::from_slice(&data, &[N]).as_dtype(Dtype::Bfloat16)?;
    q.eval()?;
    let dummy = Array::from_slice(&[1.0f32; 64], &[64]);
    dummy.eval()?;

    let time = |label: &str, f: &dyn Fn(&Array) -> Result<Array, Exception>| -> Result<(), Exception> {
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
        println!("{label:58} build {build:5.2}  evaluate {run:6.2} microseconds a launch");
        Ok(())
    };

    time("stock op (astype to f32 and back, 2 launches)", &|y| y.as_dtype(Dtype::Float32)?.as_dtype(Dtype::Bfloat16))?;

    // The copy alone, by threads and threadgroups.
    let copy = MetalKernel::new("lab_copy", &["x"], &["out"], "const uint t = thread_position_in_grid.x;\nfor (uint k = 0; k < PER; ++k) out[t * PER + k] = x[t * PER + k];", "")?;
    for (threads, tg) in [(128, 128), (1024, 128), (8192, 128), (8192, 1024), (128, 32)] {
        let per = N / threads;
        time(&format!("copy, {threads} threads in groups of {tg}"), &|y| {
            Ok(copy.apply(&[y], &Launch { outputs: &[(&[N], Dtype::Bfloat16)], grid: [threads, 1, 1], threadgroup: [tg, 1, 1], ints: &[("PER", per)], dtypes: &[], bools: &[] })?[0].clone())
        })?;
    }

    // Barriers: B times { write threadgroup memory; barrier; read a neighbour's }.
    let barrier_src = "const uint t = thread_position_in_grid.x;\nthreadgroup float tm[128];\nfloat acc = 0.0f;\nfor (int b = 0; b < B; ++b) {\n  tm[t] = float(b);\n  threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n  acc += tm[(t + 32) & 127] - float(b);\n}\nfor (uint k = 0; k < 64; ++k) out[t * 64 + k] = T(float(x[t * 64 + k]) + acc);";
    let barrier = MetalKernel::new("lab_barrier", &["x"], &["out"], barrier_src, "")?;
    for b in [0, 1, 2, 4, 8] {
        time(&format!("copy with {b} threadgroup barriers"), &|y| {
            Ok(barrier.apply(&[y], &Launch { outputs: &[(&[N], Dtype::Bfloat16)], grid: [128, 1, 1], threadgroup: [128, 1, 1], ints: &[("B", b)], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })?[0].clone())
        })?;
    }

    // Threadgroup memory without barriers.
    let mem_src = "const uint t = thread_position_in_grid.x;\nthreadgroup float tm[KB * 256];\ntm[t] = 1.0f;\nfor (uint k = 0; k < 64; ++k) out[t * 64 + k] = x[t * 64 + k];";
    let mem = MetalKernel::new("lab_tgmem", &["x"], &["out"], mem_src, "")?;
    for kb in [1, 8, 16, 30] {
        time(&format!("copy with {kb} KB of threadgroup memory"), &|y| {
            Ok(mem.apply(&[y], &Launch { outputs: &[(&[N], Dtype::Bfloat16)], grid: [128, 1, 1], threadgroup: [128, 1, 1], ints: &[("KB", kb)], dtypes: &[], bools: &[] })?[0].clone())
        })?;
    }

    // Loads in a row: every thread reads LOADS values of a 256 MB table one after another (a new place STRIDE values
    // on each time), as a decode kernel's thread walks a weight row. What a launch's latency owes to the length of
    // that walk, and to where the reads land (the same line, the next lines, far apart).
    let table = mlx_rs::ops::zeros::<f32>(&[64 * 1024 * 1024])?;
    table.eval()?;
    let walk_src = "const uint t = thread_position_in_grid.x;\nfloat acc = 0.0f;\nuint at = (t * 40503u) % uint(SIZE - LOADS * STRIDE - 1);\nfor (int i = 0; i < LOADS; ++i) { acc += w[at]; at += uint(STRIDE); }\nout[t] = T(float(x[t]) + acc);";
    let walk = MetalKernel::new("lab_walk", &["x", "w"], &["out"], walk_src, "")?;
    for (label, stride) in [("the same value again", 0), ("the next values (4 B on)", 1), ("a new 64 B line each time", 16), ("16 KB apart", 4096)] {
        for loads in [1, 5, 20, 80, 160] {
            time(&format!("{loads:3} reads a thread, {label}"), &|y| {
                Ok(walk.apply(&[y, &table], &Launch { outputs: &[(&[N], Dtype::Bfloat16)], grid: [N, 1, 1], threadgroup: [128, 1, 1], ints: &[("LOADS", loads), ("STRIDE", stride), ("SIZE", 64 * 1024 * 1024)], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })?[0].clone())
            })?;
        }
    }

    // The same walk with one read a thread, by the SIZE of the table it reads from: does a launch pay for the size of
    // a buffer it binds, or for where its reads land?
    for (label, values) in [("64 KB", 16 * 1024), ("64 MB", 16 * 1024 * 1024), ("128 MB", 32 * 1024 * 1024), ("256 MB", 64 * 1024 * 1024), ("512 MB", 128 * 1024 * 1024), ("1 GB", 256 * 1024 * 1024), ("4 GB", 1024 * 1024 * 1024)] {
        let small = mlx_rs::ops::zeros::<f32>(&[values])?;
        small.eval()?;
        for (how, mul) in [("spread over the table", 40503), ("all in its first 32 KB", 1)] {
            time(&format!("one read a thread from a {label} table, {how}"), &|y| {
                Ok(walk.apply(&[y, &small], &Launch { outputs: &[(&[N], Dtype::Bfloat16)], grid: [N, 1, 1], threadgroup: [128, 1, 1], ints: &[("LOADS", 1), ("STRIDE", 0), ("SIZE", if mul == 1 { N + 2 } else { values })], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })?[0].clone())
            })?;
        }
    }

    // A small view of a 1 GB array (its first 64 KB, the same Metal buffer underneath) against a 64 KB array of its own.
    {
        use mlx_rs::ops::indexing::IndexOp;
        let big = mlx_rs::ops::zeros::<f32>(&[256 * 1024 * 1024])?;
        big.eval()?;
        let view = big.index(..16 * 1024);
        time("one read a thread from the first 64 KB of a 1 GB array, bound as a view", &|y| {
            Ok(walk.apply(&[y, &view], &Launch { outputs: &[(&[N], Dtype::Bfloat16)], grid: [N, 1, 1], threadgroup: [128, 1, 1], ints: &[("LOADS", 1), ("STRIDE", 0), ("SIZE", N + 2)], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })?[0].clone())
        })?;
    }

    // Bindings: the copy with 21 more inputs (one value read from each) and 2 more outputs.
    let mut names: Vec<String> = vec!["x".into()];
    for i in 0..21 {
        names.push(format!("d{i}"));
    }
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let mut body = String::from("const uint t = thread_position_in_grid.x;\nfloat acc = 0.0f;\n");
    for i in 0..21 {
        body += &format!("acc += d{i}[0] - 1.0f;\n");
    }
    body += "for (uint k = 0; k < 64; ++k) out[t * 64 + k] = T(float(x[t * 64 + k]) + acc);\nif (t == 0) { o1[0] = acc; o2[0] = acc; }";
    let binds = MetalKernel::new("lab_binds", &name_refs, &["out", "o1", "o2"], &body, "")?;
    for big in [false, true] {
        let side: &[i32] = if big { &[16, 8, 512] } else { &[16] };
        time(&format!("copy with 22 inputs and 3 outputs{}", if big { " (two of 262 KB)" } else { "" }), &|y| {
            let mut ins: Vec<&Array> = vec![y];
            for _ in 0..21 {
                ins.push(&dummy);
            }
            Ok(binds.apply(&ins, &Launch { outputs: &[(&[N], Dtype::Bfloat16), (side, Dtype::Float32), (side, Dtype::Float32)], grid: [128, 1, 1], threadgroup: [128, 1, 1], ints: &[], dtypes: &[("T", Dtype::Bfloat16)], bools: &[] })?[0].clone())
        })?;
    }
    Ok(())
}
