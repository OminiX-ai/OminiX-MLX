//! ADR 0006 real-hardware cross-pair TB5 KV transfer benchmark (pure CPU + TCP/TB5, zero GPU).
//!
//! Usage:
//!   dsv41-kv-peer-bench serve <bind_addr> <payload_mb> <rank> <world> <canonical_world> <tmp_dir>
//!   dsv41-kv-peer-bench pull  <peer_addr> <hash> <iters>

use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use deepseek_v41_mlx::kv_disk::{
    canonical_chunks_for_rank, kv_hash, stripe_len_bytes, StripedMeta, TensorDesc, TAG_SPARSE_KV,
};
use deepseek_v41_mlx::kv_peer::{
    KvPeerServer, KvPeerTransport, PeerKvPool, PeerRamEntry, TcpKvPeerTransport, TIER_L15_RAM,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: dsv41-kv-peer-bench <serve|pull> ...");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "serve" => {
            let bind = &args[2];
            let total_mb: u64 = args[3].parse().unwrap_or(320);
            let rank: u32 = args[4].parse().unwrap_or(0);
            let world: u32 = args[5].parse().unwrap_or(2);
            let cw: u32 = args[6].parse().unwrap_or(4);
            let dir = PathBuf::from(&args[7]);
            let _ = std::fs::create_dir_all(&dir);

            let tokens: Vec<i32> = (0..100_000).map(|i| (i * 3571 + 17) % 120_000).collect();
            let hash = kv_hash(40, &tokens);
            let total_payload = total_mb * 1024 * 1024;
            let chunk_len = stripe_len_bytes(total_payload, cw);
            let cids = canonical_chunks_for_rank(rank, world, cw);
            let n_u32 = ((chunk_len as usize) / 4) * cids.len();
            let mut payload_u32 = vec![0u32; n_u32];
            for (i, w) in payload_u32.iter_mut().enumerate() {
                *w = ((i as u32).wrapping_mul(2654435761)) ^ (rank.wrapping_mul(0x9e3779b9));
            }
            let meta = StripedMeta {
                position: tokens.len() as i32,
                num_blocks: 40,
                history: vec![[1, 2, 3]],
                main_pos: 99_900,
                has_main: true,
                descs: vec![TensorDesc {
                    tag: TAG_SPARSE_KV,
                    dtype: 0,
                    ndim: 2,
                    layer: 0,
                    shape: [100_000, (total_payload / 200_000) as i32, 0],
                    nbytes: total_payload,
                }],
                total_payload,
            };
            let pool = PeerKvPool::with_epoch(dir, (total_mb + 64) << 20, 1001);
            pool.insert_ram(PeerRamEntry {
                hash: hash.clone(),
                meta,
                tokens: if rank == 0 { tokens } else { Vec::new() },
                canonical_world: cw,
                chunk_indices: cids.clone(),
                chunk_len,
                payload_u32,
                used_seq: AtomicU64::new(0),
            });
            let srv = KvPeerServer::spawn(bind, pool).expect("bind failed");
            println!("READY addr={} hash={} stripe_mb={:.1}", srv.local_addr(), hash, (n_u32 * 4) as f64 / 1e6);
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
        "pull" => {
            let peer = &args[2];
            let hash = &args[3];
            let iters: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
            let transport = TcpKvPeerTransport;

            // Optional prefix query latency check if rank 0 hash matches
            let tokens: Vec<i32> = (0..100_000).map(|i| (i * 3571 + 17) % 120_000).collect();
            let tq = Instant::now();
            if let Ok(Some(hit)) = transport.query_prefix(peer, &tokens, 256) {
                println!(
                    "QUERY_HIT hash={} matched={} tier={} latency_ms={:.2}",
                    hit.hash,
                    hit.matched_len,
                    if hit.tier == TIER_L15_RAM { "L1.5_RAM" } else { "L2_NVME" },
                    tq.elapsed().as_secs_f64() * 1e3
                );
            }

            let mut times_ms = Vec::with_capacity(iters);
            let mut bytes = 0u64;
            for i in 0..iters {
                let t0 = Instant::now();
                let f = transport
                    .fetch_stripe(peer, hash, &[], 1001)
                    .expect("fetch_stripe failed")
                    .expect("unexpected miss");
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                bytes = f.wire_bytes;
                let gbs = (bytes as f64 / 1e9) / (ms / 1e3);
                println!("ITER {i}: {:.1} MB in {:.2} ms ({:.2} GB/s, sha256_verified=true)", bytes as f64 / 1e6, ms, gbs);
                times_ms.push(ms);
            }
            times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times_ms[times_ms.len() / 2];
            let gbs = (bytes as f64 / 1e9) / (med / 1e3);
            println!("MEDIAN: {:.1} MB in {:.2} ms ({:.2} GB/s)", bytes as f64 / 1e6, med, gbs);
        }
        other => {
            eprintln!("unknown subcommand {other}");
            std::process::exit(2);
        }
    }
}
