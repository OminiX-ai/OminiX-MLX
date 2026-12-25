//! The row-store table reader (`engram_store.rs`) on a real Engram table: how fast rows arrive cold from the drive and
//! again from the store, and (with `--check`) that they are the bytes `TableFile::read_rows` returns.
//!
//!   dsv41-engram-reader <table.safetensors> [--tokens 8192] [--passes 2] [--threads 32] [--store-mb 1024]
//!                       [--no-direct] [--check 20000] [--seed 1]
//!
//! A pass asks for `tokens` x 24 rows drawn evenly over the table (a prompt chunk's worth, and all of them new, which is
//! the worst case: real prompts repeat rows) and then asks for the same rows again.

use std::time::Instant;

use deepseek_v41_mlx::{
    engram::{TableFile, ROWS},
    engram_store::{ReaderOptions, RowReader},
};
use mlx_rs::error::Exception;

fn main() -> Result<(), Exception> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: dsv41-engram-reader <table.safetensors> [--tokens N] [--passes N] [--threads N] [--store-mb N] [--no-direct] [--check N] [--seed N]");
    let opt = |name: &str, default: u64| -> u64 { args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().expect(name)).unwrap_or(default) };
    let (tokens, passes, check) = (opt("--tokens", 8192) as usize, opt("--passes", 2) as usize, opt("--check", 0) as usize);
    let opts = ReaderOptions { threads: opt("--threads", 32) as usize, store_mb: opt("--store-mb", 1024) as usize, direct: !args.iter().any(|a| a == "--no-direct") };
    let table = TableFile::open(path)?;
    let names = table.names();
    let weight = names.iter().find(|n| n.ends_with(".weight")).expect("a .weight tensor").to_string();
    let scale = names.iter().find(|n| n.ends_with(".scales")).expect("a .scales tensor").to_string();
    let t0 = Instant::now();
    let reader = RowReader::open(path, &weight, &scale, opts)?;
    println!("{weight}: {} rows; scales in memory after {:.2} s; {} threads, store {} MiB, {}", reader.rows(), t0.elapsed().as_secs_f64(), opts.threads, opts.store_mb, if opts.direct { "codes past the page cache" } else { "codes through the page cache" });
    let mut x = opt("--seed", 1).wrapping_mul(0x9E3779B97F4A7C15) | 1;
    for pass in 0..passes {
        let ids: Vec<i64> = (0..tokens * ROWS)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % reader.rows()) as i64
            })
            .collect();
        for (label, _) in [("new rows", 0), ("the same rows again", 1)] {
            let before = reader.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed);
            let t = Instant::now();
            let got = reader.read(&ids)?;
            let dt = t.elapsed().as_secs_f64();
            let drive = reader.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed) - before;
            println!("pass {}: {label}: {} rows ({} from the drive) in {:.0} ms = {:.0}K rows/s", pass + 1, ids.len(), drive, dt * 1e3, ids.len() as f64 / dt / 1e3);
            if check > 0 && label == "new rows" {
                let n = check.min(ids.len());
                let tr = Instant::now();
                let (codes, width) = table.read_rows(&weight, &ids[..n])?;
                let (scales, groups) = table.read_rows(&scale, &ids[..n])?;
                println!("   the crate's first reader (one pread a row, through the page cache): {n} rows in {:.0} ms = {:.0}K rows/s", tr.elapsed().as_secs_f64() * 1e3, n as f64 / tr.elapsed().as_secs_f64() / 1e3);
                let bad_c = (0..n).filter(|&i| codes[i * width..(i + 1) * width] != got.codes[i * width..(i + 1) * width]).count();
                let bad_s = (0..n).filter(|&i| scales[i * groups..(i + 1) * groups] != got.scales[i * groups..(i + 1) * groups]).count();
                println!("   check against TableFile::read_rows on {n} rows: {bad_c} rows of codes differ, {bad_s} rows of scales differ");
            }
        }
    }
    Ok(())
}
