use jaccl_a2a::JacclA2A;
use std::time::Instant;

fn xor_all_to_all(g: &JacclA2A, input: &[u8], output: &mut [u8]) -> Result<(), String> {
    let w = g.world();
    let r = g.rank();
    let chunk = input.len() / w;
    output[r * chunk..(r + 1) * chunk].copy_from_slice(&input[r * chunk..(r + 1) * chunk]);
    for step in 1..w {
        let peer = r ^ step;
        let tx = &input[peer * chunk..(peer + 1) * chunk];
        let rx = &mut output[peer * chunk..(peer + 1) * chunk];
        if r < peer {
            g.send(tx, peer)?;
            g.recv(rx, peer)?;
        } else {
            g.recv(rx, peer)?;
            g.send(tx, peer)?;
        }
    }
    Ok(())
}

fn pattern_byte(src_rank: usize, dst_rank: usize, idx: usize) -> u8 {
    ((src_rank * 53 + dst_rank * 17 + (idx & 0xff) + (idx >> 8) * 7) & 0xff) as u8
}

fn main() -> Result<(), String> {
    let g = JacclA2A::from_env(0)?;
    let r = g.rank();
    let w = g.world();

    if r == 0 {
        println!(
            "=== JACCL Native Concurrent Dual-Wire All-to-All & Broadcast Bench (world={w}) ==="
        );
        println!(
            "{:>10} | {:>10} | {:>10} | {:>8} | {:>10} | {:>10} | {:>8}",
            "ShardSize", "XOR (ms)", "Native(ms)", "Speedup", "AggBW GB/s", "Bcast(ms)", "Verify"
        );
        println!("{}", "-".repeat(82));
    }

    let shard_sizes: [usize; 7] = [
        256 * 1024,      // 256 KiB
        1024 * 1024,     // 1 MiB
        2 * 1024 * 1024, // 2 MiB
        4 * 1024 * 1024, // 4 MiB (Qwen-Image-2.1 1024p QKV INT8 A2A ~4-6 MiB)
        8 * 1024 * 1024, // 8 MiB (H3 448p/512p QKV INT8 A2A)
        16 * 1024 * 1024, // 16 MiB (H3 768p QKV INT8 A2A)
        32 * 1024 * 1024, // 32 MiB
    ];

    for &chunk in &shard_sizes {
        let total = chunk * w;
        let mut input = vec![0u8; total];
        let mut out_native = vec![0u8; total];
        let mut out_xor = vec![0u8; total];
        for dst in 0..w {
            let base = dst * chunk;
            for i in 0..chunk {
                input[base + i] = pattern_byte(r, dst, i);
            }
        }

        // Exactness verification
        g.barrier()?;
        g.all_to_all(&input, &mut out_native)?;
        xor_all_to_all(&g, &input, &mut out_xor)?;
        let mut ok = out_native == out_xor;
        if ok {
            for src in 0..w {
                let base = src * chunk;
                for i in (0..chunk).step_by(997) {
                    if out_native[base + i] != pattern_byte(src, r, i) {
                        ok = false;
                        break;
                    }
                }
            }
        }

        // Warmup + timed Native A2A
        let warm = 5;
        let iters = if chunk <= 4 * 1024 * 1024 { 40 } else { 20 };
        for _ in 0..warm {
            g.all_to_all(&input, &mut out_native)?;
        }
        g.barrier()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            g.all_to_all(&input, &mut out_native)?;
        }
        let native_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // Warmup + timed XOR A2A
        for _ in 0..warm {
            xor_all_to_all(&g, &input, &mut out_xor)?;
        }
        g.barrier()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            xor_all_to_all(&g, &input, &mut out_xor)?;
        }
        let xor_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // Broadcast test (size = total = chunk * w)
        let mut bcast_buf = vec![0u8; total];
        if r == 0 {
            for i in 0..total {
                bcast_buf[i] = ((i * 31 + 7) & 0xff) as u8;
            }
        }
        g.broadcast(&mut bcast_buf, 0)?;
        let mut bcast_ok = true;
        for i in (0..total).step_by(4093) {
            if bcast_buf[i] != ((i * 31 + 7) & 0xff) as u8 {
                bcast_ok = false;
                break;
            }
        }
        for _ in 0..3 {
            g.broadcast(&mut bcast_buf, 0)?;
        }
        g.barrier()?;
        let tb = Instant::now();
        let biters = 10;
        for _ in 0..biters {
            g.broadcast(&mut bcast_buf, 0)?;
        }
        let bcast_ms = tb.elapsed().as_secs_f64() * 1000.0 / biters as f64;

        // Aggregate bidirectional wire payload per node: sends (w-1)*chunk + recvs (w-1)*chunk
        let bytes_per_node = (2 * (w - 1) * chunk) as f64;
        let agg_bw_gbs = (bytes_per_node / 1e9) / (native_ms / 1000.0);

        if r == 0 {
            let label = if chunk >= 1024 * 1024 {
                format!("{} MiB", chunk / (1024 * 1024))
            } else {
                format!("{} KiB", chunk / 1024)
            };
            println!(
                "{:>10} | {:>10.3} | {:>10.3} | {:>7.2}x | {:>10.2} | {:>10.3} | {:>8}",
                label,
                xor_ms,
                native_ms,
                xor_ms / native_ms,
                agg_bw_gbs,
                bcast_ms,
                if ok && bcast_ok { "EXACT" } else { "FAIL!" }
            );
        }
        if !ok || !bcast_ok {
            return Err(format!("rank {r}: verification failed for chunk={chunk}"));
        }
    }

    g.barrier()?;
    Ok(())
}
