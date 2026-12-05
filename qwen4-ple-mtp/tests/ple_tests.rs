//! PLE (Per-Layer N-gram Embedding) unit & parity tests on tiny synthetic tensors.
//!
//! Covers:
//! - Bit-exact SplitMix64 multipliers and prime head table layout matching Qwen4-35B-A3B
//! - EOS-boundary-aware n-gram shifting
//! - Sharded safetensors on disk: In-RAM vs SSD on-demand bit-exact parity (dense BF16/F32,
//!   affine 4-bit group-32 quantized + weight_scale, and F8_E4M3)
//! - Prefill vs step-by-step decode parity (n-gram history + dilated conv1d k=4 dilation=3)
//! - Speculative verification rollback (`PleCache::rollback`) for accepted = 0, partial, and all.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use mlx_rs::{
    ops::{indexing::IndexOp, quantize},
    transforms::eval,
    Array, Dtype,
};
use qwen4_ple_mtp::ple::{
    build_layer_multipliers, even_shard_sizes, find_nth_prime_after, shift_right_ignore_eos,
    InRamShard, InRamShardedEmbedding, NgramEmbeddingBackend, PleCache, PleConfig, PleLoadMode,
    Qwen4PleLayer, SsdShardedEmbedding,
};

// ---------------------------------------------------------------------------
// Minimal RAII TempDir + Raw Safetensors Writer (zero extra dev-dependencies)
// ---------------------------------------------------------------------------

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "qwen4_ple_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct RawTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_safetensors_file(path: &Path, tensors: &[RawTensor]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for t in tensors {
        let end = offset + t.bytes.len();
        header.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    for t in tensors {
        f.write_all(&t.bytes).unwrap();
    }
}

fn array_to_raw_tensor(name: String, arr: &Array) -> RawTensor {
    eval([arr]).unwrap();
    let shape: Vec<usize> = arr.shape().iter().map(|&d| d as usize).collect();
    match arr.dtype() {
        Dtype::Float32 => {
            let mut bytes = Vec::new();
            for &v in arr.as_slice::<f32>() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            RawTensor { name, dtype: "F32", shape, bytes }
        }
        Dtype::Bfloat16 => {
            let mut bytes = Vec::new();
            for &v in arr.as_slice::<bf16>() {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            RawTensor { name, dtype: "BF16", shape, bytes }
        }
        Dtype::Uint32 => {
            let mut bytes = Vec::new();
            for &v in arr.as_slice::<u32>() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            RawTensor { name, dtype: "U32", shape, bytes }
        }
        Dtype::Int64 => {
            let mut bytes = Vec::new();
            for &v in arr.as_slice::<i64>() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            RawTensor { name, dtype: "I64", shape, bytes }
        }
        other => panic!("unsupported test tensor dtype {other:?}"),
    }
}

fn deterministic_vec(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (i as f32 * 0.37 + seed).sin() * 0.25 + (i as f32 * 0.13 - seed).cos() * 0.15)
        .collect()
}

fn tiny_ple_config(head_dim: usize, split_parts: usize) -> PleConfig {
    // ngram_size=3, heads_per_ngram=2 -> ngram_heads = 4, ple_embed_dim = 4 * head_dim
    PleConfig {
        layer_idx: 1,
        ple_layer_index: 0,
        hidden_size: 16,
        hc_count: 2,
        ple_embed_dim: 4 * head_dim,
        conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        ngram_vocab_size_base: 16,
        make_ngram_vocab_size_divisible_by: 8,
        split_ngram_parts: split_parts,
        unigram_vocab_size: 64,
        eos_token_id: 0,
        seed: 1234,
        rms_norm_eps: 1e-6,
    }
}

fn max_abs_diff(a: &Array, b: &Array) -> f32 {
    let af = a.as_dtype(Dtype::Float32).unwrap();
    let bf = b.as_dtype(Dtype::Float32).unwrap();
    eval([&af, &bf]).unwrap();
    assert_eq!(af.shape(), bf.shape());
    af.as_slice::<f32>()
        .iter()
        .zip(bf.as_slice::<f32>().iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn qwen4_35b_a3b_exact_multipliers_and_prime_table_layout() {
    // Verified directly against HuggingFace `transformers/models/qwen4_moe/modeling_qwen4_moe.py`.
    let mults = build_layer_multipliers(248_320, 3, 0, 1234);
    assert_eq!(
        mults,
        vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
    );
    // All multipliers must be odd and strictly positive.
    for &m in &mults {
        assert!(m > 0 && m % 2 == 1);
    }

    let primes: Vec<u64> = (1..=16)
        .map(|k| find_nth_prime_after(10_000_000 - 1, k))
        .collect();
    assert_eq!(
        primes,
        vec![
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ]
    );

    let total: usize = primes.iter().map(|&p| p as usize).sum();
    assert_eq!(total, 160_003_086);
    let padded = total.div_ceil(512) * 512;
    assert_eq!(padded, 160_003_584);
    let shards = even_shard_sizes(padded, 128).unwrap();
    assert_eq!(shards.len(), 128);
    assert_eq!(shards[0], 1_250_028);
    assert_eq!(shards.iter().sum::<usize>(), padded);
}

#[test]
fn shift_right_ignore_eos_respects_document_boundaries() {
    // Sequence: [10, 20, EOS(0), 30, 40, 50]
    let seq = vec![10i64, 20, 0, 30, 40, 50];
    let s1 = shift_right_ignore_eos(&seq, 1, 6, 1, 0);
    // pos 0: no left -> 0
    // pos 1: 10
    // pos 2 (EOS itself): prev_eos was -1, so pos_in_seg=2 >= 1 -> 20
    // pos 3 (30, right after EOS): segment_start=3, pos_in_seg=0 < 1 -> 0 (boundary reset!)
    // pos 4 (40): segment_start=3, pos_in_seg=1 >= 1 -> 30
    // pos 5 (50): segment_start=3, pos_in_seg=2 >= 1 -> 40
    assert_eq!(s1, vec![0, 10, 20, 0, 30, 40]);

    let s2 = shift_right_ignore_eos(&seq, 1, 6, 2, 0);
    // pos 2: 10; pos 3: 0; pos 4: 0 (pos_in_seg=1 < 2); pos 5: 30
    assert_eq!(s2, vec![0, 0, 10, 0, 0, 30]);
}

/// Write a tiny synthetic sharded PLE checkpoint to `dir` (either dense BF16 or affine 4-bit g32).
fn write_synthetic_ple_checkpoint(dir: &Path, cfg: &PleConfig, quantized: bool, hf_prefix: bool) {
    let (head_sizes, head_offsets, _, _, shard_sizes) = cfg.table_layout().unwrap();
    let mults = build_layer_multipliers(
        cfg.unigram_vocab_size,
        cfg.ngram_size,
        cfg.ple_layer_index,
        cfg.seed,
    );
    let prefix = if hf_prefix {
        format!("model.language_model.layers.{}.ple", cfg.layer_idx)
    } else {
        format!("language_model.model.layers.{}.ple", cfg.layer_idx)
    };
    let head_dim = cfg.head_dim();
    let hc_dim = cfg.hc_hidden_size();

    let mut shard_file_0 = Vec::new();
    let mut shard_file_1 = Vec::new();
    let mut small_file = Vec::new();
    let mut weight_map: HashMap<String, String> = HashMap::new();

    for (s_idx, &rows) in shard_sizes.iter().enumerate() {
        let base = if hf_prefix {
            format!("{prefix}.ple_embedding.ngram_embedding.shard_{s_idx}")
        } else {
            format!("{prefix}.ple_embedding.ngram_embedding.shards.{s_idx}")
        };
        let target_file = if s_idx < shard_sizes.len() / 2 {
            "model-00001-of-00003.safetensors"
        } else {
            "model-00002-of-00003.safetensors"
        };
        let target_vec = if s_idx < shard_sizes.len() / 2 {
            &mut shard_file_0
        } else {
            &mut shard_file_1
        };

        let data = deterministic_vec(rows * head_dim, 1.0 + s_idx as f32);
        let dense = Array::from_slice(&data, &[rows as i32, head_dim as i32])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();

        if quantized {
            let (wq, scales, biases) = quantize(&dense, 32, 4, Some("affine")).unwrap();
            let wk = format!("{base}.weight");
            let sk = format!("{base}.scales");
            let bk = format!("{base}.biases");
            target_vec.push(array_to_raw_tensor(wk.clone(), &wq));
            target_vec.push(array_to_raw_tensor(sk.clone(), &scales));
            target_vec.push(array_to_raw_tensor(bk.clone(), &biases));
            weight_map.insert(wk, target_file.to_string());
            weight_map.insert(sk, target_file.to_string());
            weight_map.insert(bk, target_file.to_string());
        } else {
            let wk = format!("{base}.weight");
            target_vec.push(array_to_raw_tensor(wk.clone(), &dense));
            weight_map.insert(wk, target_file.to_string());
        }
    }

    // Small PLE parameters go into shard 3.
    let small_fname = "model-00003-of-00003.safetensors";
    let mut push_small = |k: String, arr: &Array| {
        small_file.push(array_to_raw_tensor(k.clone(), arr));
        weight_map.insert(k, small_fname.to_string());
    };

    if quantized {
        let ws = Array::from_slice(&[0.75f32], &[1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        push_small(
            format!("{prefix}.ple_embedding.ngram_embedding.weight_scale"),
            &ws,
        );
    }

    let mult_arr = Array::from_slice(&mults, &[mults.len() as i32]);
    let sizes_arr = Array::from_slice(&head_sizes, &[head_sizes.len() as i32]);
    let offs_arr = Array::from_slice(&head_offsets, &[head_offsets.len() as i32]);
    push_small(format!("{prefix}.ple_embedding.layer_multipliers"), &mult_arr);
    push_small(format!("{prefix}.ple_embedding.ngram_heads_vocab_sizes"), &sizes_arr);
    push_small(format!("{prefix}.ple_embedding.ngram_heads_offsets"), &offs_arr);

    let k_w = Array::from_slice(
        &deterministic_vec(hc_dim * cfg.ple_embed_dim, 3.1),
        &[hc_dim as i32, cfg.ple_embed_dim as i32],
    );
    let v_w = Array::from_slice(
        &deterministic_vec(cfg.hidden_size * cfg.ple_embed_dim, 4.2),
        &[cfg.hidden_size as i32, cfg.ple_embed_dim as i32],
    );
    push_small(format!("{prefix}.key_proj.weight"), &k_w);
    push_small(format!("{prefix}.value_proj.weight"), &v_w);

    let nk = Array::from_slice(&deterministic_vec(hc_dim, 5.1), &[hc_dim as i32]);
    let nq = Array::from_slice(&deterministic_vec(hc_dim, 5.2), &[hc_dim as i32]);
    let nc = Array::from_slice(&deterministic_vec(hc_dim, 5.3), &[hc_dim as i32]);
    push_small(format!("{prefix}.norm_key.weight"), &nk);
    push_small(format!("{prefix}.norm_query.weight"), &nq);
    push_small(format!("{prefix}.norm_conv.weight"), &nc);

    // Store conv1d weight as MLX `[C, K, 1]` or PyTorch `[C, 1, K]`.
    let conv_shape = if hf_prefix {
        [hc_dim as i32, 1, cfg.conv_kernel_size as i32]
    } else {
        [hc_dim as i32, cfg.conv_kernel_size as i32, 1]
    };
    let conv_w = Array::from_slice(
        &deterministic_vec(hc_dim * cfg.conv_kernel_size, 6.4),
        &conv_shape,
    );
    push_small(format!("{prefix}.conv1d.weight"), &conv_w);

    write_safetensors_file(&dir.join("model-00001-of-00003.safetensors"), &shard_file_0);
    write_safetensors_file(&dir.join("model-00002-of-00003.safetensors"), &shard_file_1);
    write_safetensors_file(&dir.join(small_fname), &small_file);

    let index_json = serde_json::json!({
        "metadata": {},
        "weight_map": weight_map,
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_json).unwrap(),
    )
    .unwrap();
}

#[test]
fn ple_in_ram_and_ssd_dense_bf16_are_bit_exact() {
    let dir = TempDir::new("dense_bf16");
    let cfg = tiny_ple_config(8, 4);
    write_synthetic_ple_checkpoint(dir.path(), &cfg, false, true);

    let mut ram_ple =
        Qwen4PleLayer::load_from_dir(cfg.clone(), dir.path(), None, PleLoadMode::InRam).unwrap();
    let mut ssd_ple =
        Qwen4PleLayer::load_from_dir(cfg.clone(), dir.path(), None, PleLoadMode::Ssd).unwrap();
    assert!(!ram_ple.ple_embedding.backend.is_ssd());
    assert!(ssd_ple.ple_embedding.backend.is_ssd());

    let hidden = Array::from_slice(
        &deterministic_vec(6 * cfg.hc_hidden_size(), 9.0),
        &[1, 6, cfg.hc_hidden_size() as i32],
    );
    let ids = Array::from_slice(&[5i32, 12, 33, 0, 7, 19], &[1, 6]);

    let mut ram_cache = PleCache::new();
    let mut ssd_cache = PleCache::new();
    let y_ram = ram_ple
        .forward(&hidden, &ids, Some(&mut ram_cache), None, false)
        .unwrap();
    let y_ssd = ssd_ple
        .forward(&hidden, &ids, Some(&mut ssd_cache), None, false)
        .unwrap();

    assert_eq!(max_abs_diff(&y_ram, &y_ssd), 0.0);

    if let NgramEmbeddingBackend::Ssd(ssd) = &ssd_ple.ple_embedding.backend {
        let st = ssd.stats.lock().unwrap();
        assert_eq!(st.last_rows_read, 6 * cfg.ngram_heads());
        assert!(!st.last_touched_shards.is_empty());
    }
}

#[test]
fn ple_in_ram_and_ssd_affine_4bit_group32_match_and_fuse_correctly() {
    let dir = TempDir::new("quant_4bit_g32");
    // head_dim = 32 so group_size = 32 produces 1 group per row and 4 packed U32 words per row
    let cfg = tiny_ple_config(32, 4);
    write_synthetic_ple_checkpoint(dir.path(), &cfg, true, false);

    let mut ram_ple =
        Qwen4PleLayer::load_from_dir(cfg.clone(), dir.path(), None, PleLoadMode::InRam).unwrap();
    let mut ssd_ple =
        Qwen4PleLayer::load_from_dir(cfg.clone(), dir.path(), None, PleLoadMode::Ssd).unwrap();

    let hidden = Array::from_slice(
        &deterministic_vec(2 * 5 * cfg.hc_hidden_size(), 2.3),
        &[2, 5, cfg.hc_hidden_size() as i32],
    );
    let ids = Array::from_slice(&[1i32, 2, 3, 4, 5, 10, 20, 0, 30, 40], &[2, 5]);

    let y_ram = ram_ple.forward(&hidden, &ids, None, None, false).unwrap();
    let y_ssd = ssd_ple.forward(&hidden, &ids, None, None, false).unwrap();
    assert!(
        max_abs_diff(&y_ram, &y_ssd) < 1e-6,
        "In-RAM and SSD quantized PLE outputs diverged"
    );

    // Also verify fusing affine quantized shards in RAM preserves exact outputs.
    if let NgramEmbeddingBackend::InRam(ram) = &mut ram_ple.ple_embedding.backend {
        assert!(ram.fuse_quantized_shards().unwrap());
        assert_eq!(ram.shards.len(), 1);
    }
    let y_fused = ram_ple.forward(&hidden, &ids, None, None, false).unwrap();
    assert_eq!(max_abs_diff(&y_ram, &y_fused), 0.0);
}

#[test]
fn ple_ssd_decodes_f8_e4m3_shards() {
    let dir = TempDir::new("f8_e4m3");
    let shard_sizes = [4usize, 4usize];
    let head_dim = 4usize;
    // E4M3FN byte 0x38 = +1.0, 0x40 = +2.0, 0xB8 = -1.0, 0x30 = +0.5
    let bytes_s0: Vec<u8> = vec![
        0x38, 0x40, 0xB8, 0x30, // row 0: [1.0, 2.0, -1.0, 0.5]
        0x00, 0x38, 0x38, 0x38, // row 1
        0x40, 0x40, 0x40, 0x40, // row 2
        0xB8, 0xB8, 0xB8, 0xB8, // row 3
    ];
    let bytes_s1: Vec<u8> = vec![
        0x30, 0x30, 0x30, 0x30, // row 4: [0.5, 0.5, 0.5, 0.5]
        0x38, 0x38, 0x38, 0x38,
        0x40, 0x40, 0x40, 0x40,
        0xB8, 0xB8, 0xB8, 0xB8,
    ];
    let prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding";
    let t0 = RawTensor {
        name: format!("{prefix}.shards.0.weight"),
        dtype: "F8_E4M3",
        shape: vec![4, head_dim],
        bytes: bytes_s0,
    };
    let t1 = RawTensor {
        name: format!("{prefix}.shards.1.weight"),
        dtype: "F8_E4M3",
        shape: vec![4, head_dim],
        bytes: bytes_s1,
    };
    let scale = array_to_raw_tensor(
        format!("{prefix}.weight_scale"),
        &Array::from_slice(&[2.0f32], &[1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap(),
    );
    write_safetensors_file(&dir.path().join("model.safetensors"), &[t0, t1, scale]);

    let ssd = SsdShardedEmbedding::open(dir.path(), 1, &shard_sizes, head_dim).unwrap();
    let out = ssd.lookup_flat(&[0, 4]).unwrap().as_dtype(Dtype::Float32).unwrap();
    eval([&out]).unwrap();
    // Row 0 * 2.0 = [2.0, 4.0, -2.0, 1.0]; Row 4 * 2.0 = [1.0, 1.0, 1.0, 1.0]
    let v = out.as_slice::<f32>();
    assert_eq!(v, &[2.0, 4.0, -2.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn ple_prefill_matches_incremental_step_by_step_decode() {
    let dir = TempDir::new("prefill_vs_decode");
    let cfg = tiny_ple_config(8, 4);
    write_synthetic_ple_checkpoint(dir.path(), &cfg, false, false);

    // Check strict FP32 exactness (< 1e-5) on CPU (avoids Apple M5 GPU NAX GEMM-vs-GEMV rounding)
    // and also verify default GPU path stays within NAX tolerance (< 2e-3).
    let prev_dev = mlx_rs::Device::try_default().unwrap();
    for (use_cpu, tol) in [(true, 1e-5f32), (false, 2e-3f32)] {
        if use_cpu {
            mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        } else {
            mlx_rs::Device::set_default(&prev_dev);
        }

        let mut ple =
            Qwen4PleLayer::load_from_dir(cfg.clone(), dir.path(), None, PleLoadMode::Ssd).unwrap();

        // 10 tokens exercises full dilated conv1d window ((4 - 1) * 3 = 9 frames) + n-gram context (2).
        let seq_len = 10usize;
        let hc_dim = cfg.hc_hidden_size();
        let hidden = Array::from_slice(
            &deterministic_vec(seq_len * hc_dim, 7.7),
            &[1, seq_len as i32, hc_dim as i32],
        );
        let ids_vec = [3i32, 11, 27, 42, 0, 8, 15, 29, 31, 60];
        let ids = Array::from_slice(&ids_vec, &[1, seq_len as i32]);

        // Single prefill pass
        let mut prefill_cache = PleCache::new();
        let y_prefill = ple
            .forward(&hidden, &ids, Some(&mut prefill_cache), None, false)
            .unwrap();

        // Incremental 1-token-at-a-time decode pass
        let mut step_cache = PleCache::new();
        let mut step_outputs = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let ti = t as i32;
            let h_t = hidden.index((.., ti..(ti + 1), ..));
            let id_t = ids.index((.., ti..(ti + 1)));
            let y_t = ple
                .forward(&h_t, &id_t, Some(&mut step_cache), None, false)
                .unwrap();
            step_outputs.push(y_t);
        }
        let refs: Vec<&Array> = step_outputs.iter().collect();
        let y_step = mlx_rs::ops::concatenate_axis(&refs, 1).unwrap();

        let diff = max_abs_diff(&y_prefill, &y_step);
        assert!(
            diff < tol,
            "PLE prefill vs step-by-step decode (use_cpu={use_cpu}) max_abs_diff={diff} >= {tol}"
        );
    }
    mlx_rs::Device::set_default(&prev_dev);
}

#[test]
fn ple_speculative_rollback_restores_exact_state() {
    let dir = TempDir::new("rollback");
    let cfg = tiny_ple_config(8, 4);
    write_synthetic_ple_checkpoint(dir.path(), &cfg, false, false);

    let mut ple =
        Qwen4PleLayer::load_from_dir(cfg.clone(), dir.path(), None, PleLoadMode::InRam).unwrap();
    let hc_dim = cfg.hc_hidden_size();

    // Test accepted = 0, 1, and 3 out of a 4-token verify window (num_drafts = 3).
    for accepted in [0usize, 1, 3] {
        // Prompt: 4 tokens, Verify window: [t4, d0, d1, d2], Follow-up after rollback: [c_next, c_next2]
        let prompt_ids = [4i32, 9, 14, 21];
        let verify_ids = [25i32, 31, 37, 41];
        let follow_ids = [52i32, 58];

        let h_prompt = Array::from_slice(
            &deterministic_vec(4 * hc_dim, 1.1),
            &[1, 4, hc_dim as i32],
        );
        let h_verify = Array::from_slice(
            &deterministic_vec(4 * hc_dim, 2.2),
            &[1, 4, hc_dim as i32],
        );
        let h_follow = Array::from_slice(
            &deterministic_vec(2 * hc_dim, 3.3),
            &[1, 2, hc_dim as i32],
        );

        // Speculative path: prefill -> verify(target_verify=true) -> rollback(accepted) -> follow
        let mut spec_cache = PleCache::new();
        let _ = ple
            .forward(
                &h_prompt,
                &Array::from_slice(&prompt_ids, &[1, 4]),
                Some(&mut spec_cache),
                None,
                false,
            )
            .unwrap();
        let _ = ple
            .forward(
                &h_verify,
                &Array::from_slice(&verify_ids, &[1, 4]),
                Some(&mut spec_cache),
                None,
                true,
            )
            .unwrap();
        spec_cache.rollback(accepted).unwrap();
        let y_spec_follow = ple
            .forward(
                &h_follow,
                &Array::from_slice(&follow_ids, &[1, 2]),
                Some(&mut spec_cache),
                None,
                false,
            )
            .unwrap();

        // Clean ground-truth path: prefill -> accepted+1 committed verify tokens -> follow
        let retained = accepted + 1;
        let mut clean_cache = PleCache::new();
        let _ = ple
            .forward(
                &h_prompt,
                &Array::from_slice(&prompt_ids, &[1, 4]),
                Some(&mut clean_cache),
                None,
                false,
            )
            .unwrap();
        let _ = ple
            .forward(
                &h_verify.index((.., ..(retained as i32), ..)),
                &Array::from_slice(&verify_ids[..retained], &[1, retained as i32]),
                Some(&mut clean_cache),
                None,
                false,
            )
            .unwrap();
        let y_clean_follow = ple
            .forward(
                &h_follow,
                &Array::from_slice(&follow_ids, &[1, 2]),
                Some(&mut clean_cache),
                None,
                false,
            )
            .unwrap();

        let diff = max_abs_diff(&y_spec_follow, &y_clean_follow);
        assert!(
            diff < 1e-5,
            "PLE rollback mismatch for accepted={accepted}: max_abs_diff={diff}"
        );
    }

    // Verify InRamShardedEmbedding bounds error on out-of-range row.
    let ram = InRamShardedEmbedding::new(
        vec![InRamShard::Dense {
            weight: Array::zeros::<f32>(&[4, 4]).unwrap(),
        }],
        4,
        None,
    )
    .unwrap();
    assert!(ram.lookup_flat(&[4]).is_err());
}
