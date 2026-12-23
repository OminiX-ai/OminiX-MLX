//! Cross-architecture Ascend 910B (`PagedPinnedBridge`) <-> Apple Silicon MLX
//! (`UnifiedSliceBridge<MlxUnifiedKvBackend>`) parity tests and end-to-end HTTP integration tests
//! for `/health`, `/v1/oasp/kv/directory`, `/v1/oasp/kv/import`, and `/v1/oasp/kv/export`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use deepseek_v41_mlx::kdn_bridge::{
    KdnHttpTestServer, MlxKdnBridge, MlxUnifiedKvBackend,
};
use deepseek_v41_mlx::model::Session;
use deepseek_v41_mlx::vision::decode_base64;
use lmkdn::adapters::{PagedPinnedBridge, SimulatedPagedHbmBackend, UnifiedSliceBridge};
use lmkdn::addressing::{ChunkId, KvDirectorySnapshot, PrefixChainHasher};
use lmkdn::codec::{
    bf16_to_f32, f32_to_bf16, quantize_mxfp4_gs32_bf16, quantize_nvfp4_gs16_bf16, KdnChunkFrame,
};
use lmkdn::dsv41::{
    decode_dsv41_chunk, dsv41_long_layer_rows, extract_swa_recompute_tokens, Dsv41CodecOptions,
    Dsv41HostChunk, Dsv41LayerTensor, DSV41_C2_LAYERS, DSV41_DEFAULT_BLOCK_TOKENS,
    DSV41_INDEXER_DIM, DSV41_LONG_KV_DIM, DSV41_LONG_SOURCE_LAYERS, DSV41_PROFILE_ID,
    DSV41_SWA_DIM, DSV41_SWA_LAYER_COUNT, DSV41_SWA_WINDOW_TOKENS,
};
use lmkdn::profile::{KvTensorRole, TransferPolicy, WireDType};
use lmkdn::store::{KvObjectStore, MemoryKvStore};
use lmkdn::tcp_transport::{TcpKvServer, TcpKvTransport, TcpTransportConfig};
use lmkdn::transport::{KvDeviceBridge, KvTransport, SwaRecomputeHint};
use serde_json::{json, Value};

const TEST_MODEL_ID: &str = "DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp";

/// Builds a deterministic DeepSeek-V4.1 MLA+C2+SWA chunk on the exact NVFP4_GS16 (`LongKv`)
/// and MXFP4_GS32 (`IndexerKey`) quantization grids, matching Ascend 910B & MLX activations.
fn build_dsv41_chunk(
    chunk_id: ChunkId,
    token_start: usize,
    token_count: usize,
    seed: usize,
    include_swa: bool,
    include_carry: bool,
) -> Dsv41HostChunk {
    let mut long_kv = Vec::with_capacity(DSV41_LONG_SOURCE_LAYERS.len());
    let mut indexer_keys = Vec::with_capacity(DSV41_LONG_SOURCE_LAYERS.len());

    for &layer in &DSV41_LONG_SOURCE_LAYERS {
        let rows = dsv41_long_layer_rows(layer, token_count).unwrap();
        let raw_long: Vec<u16> = (0..rows * DSV41_LONG_KV_DIM)
            .map(|i| {
                // Smooth correlated pattern so Bitplane Stage-2 yields real lossless byte savings
                let bucket = ((i / 16) + seed * 3 + layer as usize) % 7;
                let base = (bucket as f32 - 3.0) * 0.25;
                let delta = (((i * 29 + seed * 13 + layer as usize * 11) % 37) as f32 - 18.0) * 0.015;
                f32_to_bf16(base + delta)
            })
            .collect();
        let long_grid = quantize_nvfp4_gs16_bf16(&raw_long).unwrap();
        long_kv.push(
            Dsv41LayerTensor::new(KvTensorRole::LongKv, layer, rows, DSV41_LONG_KV_DIM, long_grid)
                .unwrap(),
        );

        let raw_idx: Vec<u16> = (0..rows * DSV41_INDEXER_DIM)
            .map(|i| {
                let v = (((i * 17 + seed * 23 + layer as usize * 5) % 127) as f32 - 63.0) * 0.03;
                f32_to_bf16(v)
            })
            .collect();
        let idx_grid = quantize_mxfp4_gs32_bf16(&raw_idx).unwrap();
        indexer_keys.push(
            Dsv41LayerTensor::new(
                KvTensorRole::IndexerKey,
                layer,
                rows,
                DSV41_INDEXER_DIM,
                idx_grid,
            )
            .unwrap(),
        );
    }

    let mut swa_window = Vec::new();
    if include_swa {
        let swa_rows = token_count.min(DSV41_SWA_WINDOW_TOKENS);
        for layer in 0..DSV41_SWA_LAYER_COUNT {
            let swa_data: Vec<u16> = (0..swa_rows * DSV41_SWA_DIM)
                .map(|i| f32_to_bf16((((i + layer as usize * 7 + seed) % 61) as f32 - 30.0) * 0.02))
                .collect();
            swa_window.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::SwaWindow,
                    layer,
                    swa_rows,
                    DSV41_SWA_DIM,
                    swa_data,
                )
                .unwrap(),
            );
        }
    }

    let mut carry_states = Vec::new();
    if include_carry {
        for &layer in &DSV41_C2_LAYERS {
            let c_data: Vec<u16> = (0..DSV41_LONG_KV_DIM)
                .map(|i| f32_to_bf16((((i + seed * 11 + layer as usize) % 43) as f32 - 21.0) * 0.04))
                .collect();
            carry_states.push(
                Dsv41LayerTensor::new(
                    KvTensorRole::CarryState,
                    layer,
                    1,
                    DSV41_LONG_KV_DIM,
                    c_data,
                )
                .unwrap(),
            );
        }
    }

    Dsv41HostChunk {
        chunk_id,
        model_id: TEST_MODEL_ID.to_string(),
        token_start,
        token_count,
        long_kv,
        indexer_keys,
        swa_window,
        carry_states,
    }
}

fn cosine_similarity_bf16(a: &[u16], b: &[u16]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        let fa = bf16_to_f32(xa) as f64;
        let fb = bf16_to_f32(xb) as f64;
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn http_json_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value) {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    stream.set_write_timeout(Some(Duration::from_secs(15))).unwrap();

    let body_str = body.map(|v| v.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response header separator");
    let head = std::str::from_utf8(&raw[..sep]).unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let payload: Value = serde_json::from_slice(&raw[sep + 4..]).unwrap();
    (status, payload)
}

#[test]
fn ascend_paged_pinned_to_mlx_unified_slice_tcp_zero_bit_parity_and_swa_tail() {
    let n_blocks = 4usize;
    let total_tokens = n_blocks * DSV41_DEFAULT_BLOCK_TOKENS; // 1024 tokens
    let prompt_tokens: Vec<i32> = (0..total_tokens as i32).map(|i| 5000 + i).collect();

    let hasher = PrefixChainHasher::new(TEST_MODEL_ID, DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS)
        .unwrap();
    let cids = hasher.hash_all_full_blocks(&prompt_tokens);
    assert_eq!(cids.len(), n_blocks);

    // 1. Origin side: Ascend 910B PagedPinnedBridge holding 4 canonical 256-token blocks in HBM
    let ascend_hbm = Arc::new(SimulatedPagedHbmBackend::new(
        TEST_MODEL_ID,
        16,
        DSV41_DEFAULT_BLOCK_TOKENS,
    ));
    let ascend_bridge =
        PagedPinnedBridge::new("ascend-910b-origin-0", 16, Arc::clone(&ascend_hbm)).unwrap();
    // Enable ElideSwaTailLossless + Stage-2 Bitplane lossless compression on BOTH LongKv & IndexerKey
    ascend_bridge.set_codec_override(Some(Dsv41CodecOptions::lossless_bitplane(true)));

    let mut origin_chunks = Vec::with_capacity(n_blocks);
    for (idx, &cid) in cids.iter().enumerate() {
        let token_start = idx * DSV41_DEFAULT_BLOCK_TOKENS;
        let chunk = build_dsv41_chunk(
            cid,
            token_start,
            DSV41_DEFAULT_BLOCK_TOKENS,
            idx + 1,
            idx + 1 == n_blocks, // origin has SWA tail in HBM; wire policy will elide it
            false,
        );
        let slot = ascend_bridge
            .register_prefilled_chunk(cid, token_start, DSV41_DEFAULT_BLOCK_TOKENS)
            .unwrap();
        ascend_hbm.write_slot_chunk(slot, &chunk).unwrap();
        origin_chunks.push(chunk);
    }

    // 2. Real lmkdn::TcpKvServer on an ephemeral port receiving Ascend's pipelined push
    let origin_store = Arc::new(MemoryKvStore::new(64 * 1024 * 1024));
    let tcp_server = TcpKvServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        "ascend-910b-tcp-0",
        origin_store.clone(),
        TcpTransportConfig::default(),
    )
    .unwrap();
    let origin_addr = tcp_server.local_addr();

    let expected_swa_hint = SwaRecomputeHint::for_prefix(total_tokens, DSV41_SWA_WINDOW_TOKENS);
    assert_eq!(expected_swa_hint.prefix_tokens, 1024);
    assert_eq!(expected_swa_hint.swa_tail_tokens, 128);
    assert_eq!(expected_swa_hint.tail_start_offset, 896);

    let xport = TcpKvTransport::with_defaults();
    xport.register_peer("ascend-origin", origin_addr);

    let push_report = xport
        .push_chunked_prefill(
            "ascend-origin",
            &cids,
            true,
            Some(expected_swa_hint.clone()),
            |_idx, cid| ascend_bridge.export_chunk(cid, TransferPolicy::ElideSwaTailLossless),
        )
        .unwrap();
    assert_eq!(push_report.transferred_chunks, n_blocks);
    assert_eq!(push_report.deduplicated_chunks, 0);
    assert!(push_report.total_wire_bytes > 0);
    assert!(
        ascend_bridge.stats().bitplane_saved_bytes > 0,
        "Bitplane Stage-2 must save wire bytes on correlated FP4 streams"
    );

    // 3. EdgeDecode side: Apple Silicon MLX UnifiedSliceBridge backed by real mlx_rs::Array buffers
    let mlx_backend = Arc::new(MlxUnifiedKvBackend::new(
        TEST_MODEL_ID,
        DSV41_DEFAULT_BLOCK_TOKENS,
        0, // TP rank 0 of 4
        4, // TP world 4
    ));
    let mlx_bridge = UnifiedSliceBridge::new("mlx-ms001-edge", 16, Arc::clone(&mlx_backend)).unwrap();

    let mut imported_slots = Vec::with_capacity(n_blocks);
    for (idx, &cid) in cids.iter().enumerate() {
        let pulled = xport
            .pull_chunk("ascend-origin", &cid)
            .unwrap()
            .expect("chunk must exist on real TcpKvServer");
        assert!(pulled.swa_elided, "ElideSwaTailLossless must elide SWA on wire");
        assert!(
            pulled.tensors.iter().any(|t| t.wire_dtype == WireDType::NvFp4Gs16Bitplane),
            "LongKv must use Bitplane Stage-2 wire dtype"
        );
        assert!(
            pulled.tensors.iter().any(|t| t.wire_dtype == WireDType::MxFp4Gs32Bitplane),
            "IndexerKey must use Bitplane Stage-2 wire dtype"
        );

        mlx_bridge
            .import_chunk(&pulled, Some(&expected_swa_hint))
            .unwrap();

        let sid = mlx_bridge.slot_of(&cid).expect("slot registered");
        let mlx_slot = mlx_backend.clone_slot(sid).expect("MLX slot present");

        // Verify 0-BIT EXACT parity directly against zero-copy MLX unified-memory BF16 slices!
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            let orig_l = origin_chunks[idx].long_kv_layer(layer).unwrap();
            let got_l = mlx_slot.long_kv_layer(layer).unwrap();
            assert_eq!(
                got_l.as_bf16_slice().unwrap(),
                orig_l.bf16_data.as_slice(),
                "0-bit exact LongKv parity failed on block {idx} layer {layer}"
            );

            let orig_i = origin_chunks[idx].indexer_layer(layer).unwrap();
            let got_i = mlx_slot.indexer_layer(layer).unwrap();
            assert_eq!(
                got_i.as_bf16_slice().unwrap(),
                orig_i.bf16_data.as_slice(),
                "0-bit exact IndexerKey parity failed on block {idx} layer {layer}"
            );
        }
        assert!(mlx_slot.swa_window.is_empty(), "SWA tail must be elided until local recompute");

        // Verify canonical 4-way stripe ownership recorded for TP rank 0 / world 4
        let stripes = mlx_backend.owned_stripes_of(&cid).unwrap();
        assert_eq!(stripes.len(), 1);
        assert_eq!(stripes[0].0, 0);
        assert!(!stripes[0].1.is_empty());

        imported_slots.push(mlx_slot);
    }

    // 4. Verify exact SwaRecomputeHint receipt & tail token extraction (ONLY 128 trailing tokens!)
    let hints = mlx_backend.received_swa_hints();
    assert_eq!(hints.len(), n_blocks);
    for (_, h) in &hints {
        assert_eq!(h, &expected_swa_hint);
    }
    let tail_tokens = extract_swa_recompute_tokens(&prompt_tokens, &expected_swa_hint).unwrap();
    assert_eq!(tail_tokens.len(), 128);
    assert_eq!(tail_tokens, &prompt_tokens[896..1024]);

    // 5. Assemble a live MLX Session from the imported unified-memory slots & verify re-export parity!
    let session = Session::from_kdn_slots(&imported_slots, 40, 2, [-1, -1, -1]).unwrap();
    assert_eq!(session.position, total_tokens as i32);

    for (idx, &cid) in cids.iter().enumerate() {
        let re_extracted = session
            .extract_kdn_slot(cid, idx * DSV41_DEFAULT_BLOCK_TOKENS, DSV41_DEFAULT_BLOCK_TOKENS, false)
            .unwrap();
        for &layer in &DSV41_LONG_SOURCE_LAYERS {
            assert_eq!(
                re_extracted.long_kv_layer(layer).unwrap().as_bf16_slice().unwrap(),
                origin_chunks[idx].long_kv_layer(layer).unwrap().bf16_data.as_slice(),
                "Session LongKv mismatch block {idx} layer {layer}"
            );
            assert_eq!(
                re_extracted.indexer_layer(layer).unwrap().as_bf16_slice().unwrap(),
                origin_chunks[idx].indexer_layer(layer).unwrap().bf16_data.as_slice(),
                "Session IndexerKey mismatch block {idx} layer {layer}"
            );
        }
    }

    // 6. Also verify AsymmetricWan (NVFP4_GS16+Bitplane LongKv + Int2Asymmetric IndexerKey) parity!
    let wan_cid = cids[0];
    ascend_bridge.set_codec_override(None);
    let wan_frame = ascend_bridge
        .export_chunk(wan_cid, TransferPolicy::AsymmetricWan)
        .unwrap();
    assert!(wan_frame.swa_elided);
    assert!(wan_frame
        .tensors
        .iter()
        .any(|t| t.wire_dtype == WireDType::Int2Asymmetric));

    let mlx_wan_backend = Arc::new(MlxUnifiedKvBackend::new(
        TEST_MODEL_ID,
        DSV41_DEFAULT_BLOCK_TOKENS,
        0,
        2, // TP=2 owns 2 of 4 canonical stripes ([0, 1])
    ));
    let mlx_wan_bridge =
        UnifiedSliceBridge::new("mlx-ms003-wan", 8, Arc::clone(&mlx_wan_backend)).unwrap();
    mlx_wan_bridge
        .import_chunk(&wan_frame, Some(&expected_swa_hint))
        .unwrap();
    let wan_slot = mlx_wan_backend
        .clone_slot(mlx_wan_bridge.slot_of(&wan_cid).unwrap())
        .unwrap();
    for &layer in &DSV41_LONG_SOURCE_LAYERS {
        // LongKv MUST remain 0-bit exact even under AsymmetricWan!
        assert_eq!(
            wan_slot.long_kv_layer(layer).unwrap().as_bf16_slice().unwrap(),
            origin_chunks[0].long_kv_layer(layer).unwrap().bf16_data.as_slice(),
            "AsymmetricWan LongKv must remain 0-bit exact on layer {layer}"
        );
        // Int2Asymmetric IndexerKey preserves strong cosine similarity for Top-K ranking
        let cos = cosine_similarity_bf16(
            wan_slot.indexer_layer(layer).unwrap().as_bf16_slice().unwrap(),
            origin_chunks[0].indexer_layer(layer).unwrap().bf16_data.as_slice(),
        );
        assert!(
            cos > 0.90,
            "AsymmetricWan Int2 IndexerKey cosine similarity too low on layer {layer}: {cos:.4}"
        );
    }
    let tp2_stripes = mlx_wan_backend.owned_stripes_of(&wan_cid).unwrap();
    assert_eq!(
        tp2_stripes.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        vec![0, 1]
    );

    tcp_server.shutdown();
}

#[test]
fn http_kdn_endpoints_directory_import_export_and_tcp_relay_end_to_end() {
    let n_blocks = 4usize;
    let total_tokens = n_blocks * DSV41_DEFAULT_BLOCK_TOKENS; // 1024 tokens
    let prompt_tokens: Vec<i32> = (0..total_tokens as i32).map(|i| 12_000 + i).collect();

    let hasher = PrefixChainHasher::new(TEST_MODEL_ID, DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS)
        .unwrap();
    let cids = hasher.hash_all_full_blocks(&prompt_tokens);
    let cid_hexes: Vec<String> = cids.iter().map(ChunkId::to_hex).collect();

    // 1. Origin Ascend PagedPinnedBridge pushes 4 ElideSwaTailLossless+Bitplane chunks into TcpKvServer #1
    let ascend_hbm = Arc::new(SimulatedPagedHbmBackend::new(
        TEST_MODEL_ID,
        16,
        DSV41_DEFAULT_BLOCK_TOKENS,
    ));
    let ascend_bridge =
        PagedPinnedBridge::new("ascend-910b-origin-http", 16, Arc::clone(&ascend_hbm)).unwrap();
    ascend_bridge.set_codec_override(Some(Dsv41CodecOptions::lossless_bitplane(true)));

    let mut orig_chunks = Vec::with_capacity(n_blocks);
    for (idx, &cid) in cids.iter().enumerate() {
        let ch = build_dsv41_chunk(
            cid,
            idx * DSV41_DEFAULT_BLOCK_TOKENS,
            DSV41_DEFAULT_BLOCK_TOKENS,
            idx + 10,
            false,
            false,
        );
        let slot = ascend_bridge
            .register_prefilled_chunk(cid, idx * DSV41_DEFAULT_BLOCK_TOKENS, DSV41_DEFAULT_BLOCK_TOKENS)
            .unwrap();
        ascend_hbm.write_slot_chunk(slot, &ch).unwrap();
        orig_chunks.push(ch);
    }

    let origin_store = Arc::new(MemoryKvStore::new(64 * 1024 * 1024));
    let origin_tcp = TcpKvServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        "ascend-origin-tcp",
        origin_store.clone(),
        TcpTransportConfig::default(),
    )
    .unwrap();
    let origin_xport = TcpKvTransport::with_defaults();
    origin_xport.register_peer("origin", origin_tcp.local_addr());
    origin_xport
        .push_chunked_prefill(
            "origin",
            &cids,
            true,
            Some(SwaRecomputeHint::for_prefix(total_tokens, DSV41_SWA_WINDOW_TOKENS)),
            |_, cid| ascend_bridge.export_chunk(cid, TransferPolicy::ElideSwaTailLossless),
        )
        .unwrap();

    // 2. Target L2/L3 Origin Shield TcpKvServer #2 (receives MLX POST /v1/oasp/kv/export push)
    let shield_store = Arc::new(MemoryKvStore::new(64 * 1024 * 1024));
    let shield_tcp = TcpKvServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        "l2-shield-tcp",
        shield_store.clone(),
        TcpTransportConfig::default(),
    )
    .unwrap();

    // 3. MLX EdgeDecode HTTP Server on ephemeral 127.0.0.1:0 (NEVER touches live :8013!)
    let mlx_kdn = Arc::new(
        MlxKdnBridge::new("mlx-ms001-test", "pair-a", TEST_MODEL_ID, 20261222, 64, 0, 4).unwrap(),
    );
    let http_srv = KdnHttpTestServer::spawn("127.0.0.1:0".parse().unwrap(), Arc::clone(&mlx_kdn)).unwrap();
    let http_addr = http_srv.local_addr();

    // Step A: GET /health advertises kdn_profile_id = "dsv41-mla-c2-v1"
    let (st, health) = http_json_request(http_addr, "GET", "/health", None);
    assert_eq!(st, 200);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["kdn_profile_id"], DSV41_PROFILE_ID);

    // Step B: GET /v1/oasp/kv/directory (initially empty, parses cleanly as lmkdn::KvDirectorySnapshot)
    let (st, dir0) = http_json_request(http_addr, "GET", "/v1/oasp/kv/directory", None);
    assert_eq!(st, 200);
    assert_eq!(dir0["kdn_profile_id"], DSV41_PROFILE_ID);
    let snap0: KvDirectorySnapshot = serde_json::from_value(dir0).unwrap();
    assert_eq!(snap0.node_id, "mlx-ms001-test");
    assert_eq!(snap0.epoch, 20261222);
    assert!(snap0.entries.is_empty());

    // Step C: POST /v1/oasp/kv/import pulling chunks via source_tcp_addr + chunk_ids + prompt_tokens
    let (st, imp) = http_json_request(
        http_addr,
        "POST",
        "/v1/oasp/kv/import",
        Some(&json!({
            "ctx_id": "ctx_edge_decode_1",
            "source_tcp_addr": origin_tcp.local_addr().to_string(),
            "chunk_ids": cid_hexes,
            "prompt_tokens": prompt_tokens,
            "pin": true
        })),
    );
    assert_eq!(st, 200, "import failed: {imp}");
    assert_eq!(imp["ok"], true);
    assert_eq!(imp["ctx_id"], "ctx_edge_decode_1");
    assert_eq!(imp["kdn_profile_id"], DSV41_PROFILE_ID);
    assert_eq!(imp["hydrated_blocks"], n_blocks);
    assert_eq!(imp["hydrated_chunks"], n_blocks);
    assert_eq!(imp["deduplicated_chunks"], 0);
    assert_eq!(imp["hydrated_tokens"], total_tokens);
    assert_eq!(imp["swa_elided"], true);
    assert_eq!(imp["swa_recompute_tokens"], 128);
    assert_eq!(imp["swa_recompute_hint"]["prefix_tokens"], total_tokens);
    assert_eq!(imp["swa_recompute_hint"]["swa_tail_tokens"], 128);
    assert_eq!(imp["swa_recompute_hint"]["tail_start_offset"], 896);
    let tail_ids: Vec<i32> = imp["swa_recompute_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect();
    assert_eq!(tail_ids, prompt_tokens[896..1024]);

    // Step D: GET /v1/oasp/kv/directory now lists all 4 canonical chunks & parses as KvDirectorySnapshot
    let (st, dir1) = http_json_request(http_addr, "GET", "/v1/oasp/kv/directory", None);
    assert_eq!(st, 200);
    assert_eq!(dir1["kdn_profile_id"], DSV41_PROFILE_ID);
    assert_eq!(dir1["count"], n_blocks);
    let snap1: KvDirectorySnapshot = serde_json::from_value(dir1).unwrap();
    assert_eq!(snap1.entries.len(), n_blocks);
    assert!(snap1.entries.iter().all(|e| e.profile_id == DSV41_PROFILE_ID));
    assert!(snap1.entries.iter().all(|e| e.pinned));
    assert_eq!(snap1.entries[0].prefix_tokens, 1024);

    // Step E: POST /v1/oasp/kv/export (inline base64 with elide_swa_tail_lossless + bitplane=true)
    let (st, exp_b64) = http_json_request(
        http_addr,
        "POST",
        "/v1/oasp/kv/export",
        Some(&json!({
            "ctx_id": "ctx_edge_decode_1",
            "policy": "elide_swa_tail_lossless",
            "bitplane": true,
            "return_base64": true
        })),
    );
    assert_eq!(st, 200, "export base64 failed: {exp_b64}");
    assert_eq!(exp_b64["ok"], true);
    assert_eq!(exp_b64["kdn_profile_id"], DSV41_PROFILE_ID);
    assert_eq!(exp_b64["exported_chunks"], n_blocks);
    assert_eq!(exp_b64["exported_tokens"], total_tokens);
    assert_eq!(exp_b64["swa_elided"], true);
    assert!(exp_b64["compression_ratio"].as_f64().unwrap() > 3.0);

    let exported_chunks = exp_b64["chunks"].as_array().unwrap();
    assert_eq!(exported_chunks.len(), n_blocks);
    let mut inline_b64_frames = Vec::with_capacity(n_blocks);
    for (idx, item) in exported_chunks.iter().enumerate() {
        let b64 = item["frame_base64"].as_str().unwrap().to_string();
        let raw = decode_base64(&b64).unwrap();
        let frame = KdnChunkFrame::from_bytes(&raw).unwrap();
        let decoded = decode_dsv41_chunk(&frame).unwrap();
        assert_eq!(decoded.host.long_kv, orig_chunks[idx].long_kv, "HTTP export LongKv 0-bit parity");
        assert_eq!(
            decoded.host.indexer_keys, orig_chunks[idx].indexer_keys,
            "HTTP export IndexerKey 0-bit parity"
        );
        inline_b64_frames.push(b64);
    }

    // Step F: POST /v1/oasp/kv/import inline base64 into the same server -> idempotent deduplication
    let (st, imp_dup) = http_json_request(
        http_addr,
        "POST",
        "/v1/oasp/kv/import",
        Some(&json!({
            "ctx_id": "ctx_dedup_check",
            "chunks_base64": inline_b64_frames
        })),
    );
    assert_eq!(st, 200);
    assert_eq!(imp_dup["hydrated_blocks"], 0);
    assert_eq!(imp_dup["deduplicated_chunks"], n_blocks);

    // Step G: POST /v1/oasp/kv/export pushing to target_tcp_addr (L2/L3 Origin Shield)
    let (st, exp_tcp) = http_json_request(
        http_addr,
        "POST",
        "/v1/oasp/kv/export",
        Some(&json!({
            "prompt_tokens": prompt_tokens,
            "policy": "asymmetric_wan",
            "target_tcp_addr": shield_tcp.local_addr().to_string(),
            "target_node_id": "l2-shield-0",
            "return_base64": false
        })),
    );
    assert_eq!(st, 200, "export tcp failed: {exp_tcp}");
    assert_eq!(exp_tcp["ok"], true);
    assert_eq!(exp_tcp["tcp_push"]["transferred_chunks"], n_blocks);
    assert_eq!(exp_tcp["tcp_push"]["deduplicated_chunks"], 0);
    for &cid in &cids {
        assert!(
            shield_store.contains(&cid),
            "target TcpKvServer shield must hold pushed chunk {}",
            cid.short_hex()
        );
    }

    // Step H: Malformed requests cleanly return HTTP 400
    let (st_bad_imp, _) = http_json_request(http_addr, "POST", "/v1/oasp/kv/import", Some(&json!({})));
    assert_eq!(st_bad_imp, 400);
    let (st_bad_exp, _) = http_json_request(
        http_addr,
        "POST",
        "/v1/oasp/kv/export",
        Some(&json!({ "ctx_id": "ctx_edge_decode_1", "policy": "invalid_policy" })),
    );
    assert_eq!(st_bad_exp, 400);

    drop(http_srv);
    origin_tcp.shutdown();
    shield_tcp.shutdown();
}

#[test]
fn ascend_tcp_push_auto_hydrates_mlx_bridge_directory_and_full_lossless_swa() {
    let prompt_tokens: Vec<i32> = (0..512).map(|i| 30_000 + i).collect();
    let hasher = PrefixChainHasher::new(TEST_MODEL_ID, DSV41_PROFILE_ID, DSV41_DEFAULT_BLOCK_TOKENS)
        .unwrap();
    let cids = hasher.hash_all_full_blocks(&prompt_tokens);
    assert_eq!(cids.len(), 2);

    // Ascend Origin with FullLossless SWA window on trailing block 1
    let ascend_hbm = Arc::new(SimulatedPagedHbmBackend::new(
        TEST_MODEL_ID,
        8,
        DSV41_DEFAULT_BLOCK_TOKENS,
    ));
    let ascend_bridge =
        PagedPinnedBridge::new("ascend-910b-full", 8, Arc::clone(&ascend_hbm)).unwrap();
    let mut orig = Vec::new();
    for (idx, &cid) in cids.iter().enumerate() {
        let ch = build_dsv41_chunk(
            cid,
            idx * DSV41_DEFAULT_BLOCK_TOKENS,
            DSV41_DEFAULT_BLOCK_TOKENS,
            idx + 50,
            idx == 1, // 40-layer SWA window on trailing block
            false,
        );
        let s = ascend_bridge
            .register_prefilled_chunk(cid, idx * DSV41_DEFAULT_BLOCK_TOKENS, DSV41_DEFAULT_BLOCK_TOKENS)
            .unwrap();
        ascend_hbm.write_slot_chunk(s, &ch).unwrap();
        orig.push(ch);
    }

    // MLX EdgeDecode TcpKvServer wired directly to MlxKdnBridge (same path as DSV41_KDN_TCP_LISTEN)
    let mlx_kdn = Arc::new(
        MlxKdnBridge::new("mlx-ms001-push", "pair-a", TEST_MODEL_ID, 777, 16, 0, 4).unwrap(),
    );
    let edge_store = Arc::new(MemoryKvStore::new(64 * 1024 * 1024));
    let edge_tcp = TcpKvServer::bind_with_bridge(
        "127.0.0.1:0".parse().unwrap(),
        "mlx-ms001-tcp",
        edge_store,
        Some(Arc::clone(&mlx_kdn) as Arc<dyn KvDeviceBridge>),
        TcpTransportConfig::default(),
    )
    .unwrap();

    // Push from Ascend -> MLX Edge TcpKvServer with FullLossless
    let xport = TcpKvTransport::with_defaults();
    xport.register_peer("mlx-edge", edge_tcp.local_addr());
    let rep = xport
        .push_chunked_prefill("mlx-edge", &cids, true, None, |_, cid| {
            ascend_bridge.export_chunk(cid, TransferPolicy::FullLossless)
        })
        .unwrap();
    assert_eq!(rep.transferred_chunks, 2);

    // Directory automatically advertises both canonical chunks without any extra HTTP call!
    let snap = mlx_kdn.directory_snapshot();
    assert_eq!(snap.entries.len(), 2);
    assert!(snap.entries.iter().all(|e| e.profile_id == DSV41_PROFILE_ID));

    // Assemble live MLX Session and verify 40-layer SWA + LongKv + IndexerKey 0-bit parity!
    let slots: Vec<_> = cids
        .iter()
        .map(|cid| {
            let sid = mlx_kdn.slice_bridge().slot_of(cid).unwrap();
            mlx_kdn.backend().clone_slot(sid).unwrap()
        })
        .collect();
    let sess = Session::from_kdn_slots(&slots, 40, 2, [-1, -1, -1]).unwrap();
    let re_last = sess.extract_kdn_slot(cids[1], 256, 256, true).unwrap();
    assert_eq!(re_last.swa_window.len(), DSV41_SWA_LAYER_COUNT as usize);
    for layer in 0..DSV41_SWA_LAYER_COUNT {
        assert_eq!(
            re_last.swa_layer(layer).unwrap().as_bf16_slice().unwrap(),
            orig[1].swa_layer(layer).unwrap().bf16_data.as_slice(),
            "FullLossless SWA layer {layer} must be 0-bit exact"
        );
    }

    edge_tcp.shutdown();
}
