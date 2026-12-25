#!/Users/Shared/mlx-env/venv/bin/python3
"""Streaming multi-connection HuggingFace downloader + lossless TP=4 pre-sharder
for official native MXFP4 mistralai/NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash).

Design:
  - Streams consolidated-00001..00013.safetensors (240.57 GiB total) with 16 parallel
    HTTP range connections and 1-shard prefetch.
  - Extracts all tiny router_biases (37 x 2 KB = 74 KB) from shard 1 immediately so
    no raw shard ever lives past 2 consecutive shards (peak raw staging <= ~40 GiB).
  - Performs 100% lossless TP=4 sharding across ms001..ms004 (rank 0..3):
      * 512 routed MXFP4 experts per MoE layer (36 main + 1 MTP):
          w1 [512, 7168, 768] U8 -> row-shard dim=1 [512, 1792, 768] -> U32 [512, 1792, 192]
          w1_scale [512, 7168, 48] U8 -> [512, 1792, 48] U8
          w2 [512, 1536, 3584] U8 -> col-shard dim=2 [512, 1536, 896] -> U32 [512, 1536, 224]
          w2_scale [512, 1536, 224] U8 -> [512, 1536, 56] U8
        Directly loadable zero-copy into MLX gather_qmm(..., group_size=32, bits=4, mode="mxfp4")!
      * 40 GDP linear attention blocks (40 heads -> 10 local heads/rank):
          Fused wqkv_gate [7680, 5632], w_decay_beta [40, 5632], conv1d [7040, 4],
          F32 a_log [10], dt_bias [10], o_norm [640], col-sharded wo [5632, 640].
      * 12 DSA sparse MQA blocks + 1 MTP DSA (32 Q heads -> 8/rank, 1 KV head replicated):
          Fused qkv_proj [2560, 5632], col-sharded wo [5632, 2048], replicated indexer.
      * 4 dense FFNs, 37 shared experts, vocab-sharded output.weight [65536, 5632].
      * Replicated Pixtral vision encoder in vision.safetensors.
  - Fully resumable via per-unit .done markers.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

REPO = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
HF_BASE = f"https://huggingface.co/{REPO}/resolve/main"
OUT_ROOT = Path("/Users/Shared/models/NemoChonk-Flash-422B-MXFP4-TP4")
META_DIR = OUT_ROOT / "meta"
STAGE_DIR = Path("/Users/Shared/tmp_mistral5_stage")
RAW_DIR = STAGE_DIR / "raw"
DONE_DIR = STAGE_DIR / "done"
HOSTS = ["ms001", "ms002", "ms003", "ms004"]  # rank 0..3
WORLD_SIZE = 4

META_FILES = [
    "params.json",
    "tekken.json",
    "README.md",
    "LICENSE.md",
]

DTYPE_NBYTES = {
    "U8": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U32": 4,
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).tobytes()


def parse_hybrid_pattern(pattern: str) -> Tuple[List[int], List[str], List[str]]:
    sublayer_to_block: List[int] = []
    block_mixer: List[str] = []
    block_ffn: List[str] = []
    blk = -1
    for ch in pattern:
        if ch == "M":
            blk += 1
            block_mixer.append("gdp")
            block_ffn.append("none")
        elif ch == "*":
            blk += 1
            block_mixer.append("dsa")
            block_ffn.append("none")
        elif ch == "-":
            assert blk >= 0 and block_ffn[blk] == "none"
            block_ffn[blk] = "dense"
        elif ch == "E":
            assert blk >= 0 and block_ffn[blk] == "none"
            block_ffn[blk] = "moe"
        else:
            raise ValueError(f"Unknown pattern char {ch!r}")
        sublayer_to_block.append(blk)
    return sublayer_to_block, block_mixer, block_ffn


def classify_tensor(key: str, sublayer_to_block: List[int]) -> str:
    if key.startswith("layers."):
        sub = int(key.split(".")[1])
        return f"block_{sublayer_to_block[sub]:02d}"
    if key.startswith("mtp_"):
        return "mtp"
    if key.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
        return "vision"
    if key in ("tok_embeddings.weight", "norm.weight", "output.weight", "wide_residual_readout.read_logit"):
        return "global"
    raise ValueError(f"Unclassified tensor key: {key}")


def resolve_url_and_size(url: str) -> Tuple[str, int]:
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ominix-sharder/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.geturl(), int(r.headers["Content-Length"])
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed HEAD {url}")


def download_shard_parallel(shard_name: str, dst: Path, num_streams: int = 16, chunk_mb: int = 16) -> float:
    url = f"{HF_BASE}/{shard_name}"
    if dst.exists():
        _, expected = resolve_url_and_size(url)
        if dst.stat().st_size == expected:
            log(f"Reusing cached {shard_name} ({expected/1e9:.2f} GB)")
            return 0.0
        dst.unlink()

    final_url, total_size = resolve_url_and_size(url)
    tmp = dst.with_suffix(".safetensors.part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(tmp, "wb") as f:
        f.truncate(total_size)

    chunk_size = chunk_mb * 1024 * 1024
    ranges = []
    pos = 0
    while pos < total_size:
        end = min(pos + chunk_size - 1, total_size - 1)
        ranges.append((pos, end))
        pos = end + 1

    url_lock = threading.Lock()
    state = {"url": final_url}

    def fetch_range(rng: Tuple[int, int]) -> int:
        s, e = rng
        expected_len = e - s + 1
        for attempt in range(8):
            try:
                with url_lock:
                    cur_url = state["url"]
                req = urllib.request.Request(
                    cur_url,
                    headers={"Range": f"bytes={s}-{e}", "User-Agent": "ominix-sharder/1.0"},
                )
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                if len(data) != expected_len:
                    raise IOError(f"Short read {len(data)} != {expected_len}")
                fd = os.open(str(tmp), os.O_WRONLY)
                try:
                    os.pwrite(fd, data, s)
                finally:
                    os.close(fd)
                return expected_len
            except Exception as ex:
                if attempt == 7:
                    raise RuntimeError(f"{shard_name} range {s}-{e} failed: {ex}")
                if attempt >= 2:
                    with url_lock:
                        try:
                            state["url"], _ = resolve_url_and_size(url)
                        except Exception:
                            pass
                time.sleep(min(10, 1.5 ** attempt))
        return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_streams) as ex:
        futs = [ex.submit(fetch_range, rng) for rng in ranges]
        tot = sum(f.result() for f in futs)

    if tot != total_size:
        raise RuntimeError(f"Downloaded {tot} != {total_size} for {shard_name}")
    os.replace(tmp, dst)
    dt = max(time.time() - t0, 1e-6)
    log(f"Downloaded {shard_name} ({total_size/1e9:.2f} GB) in {dt:.1f}s ({total_size/dt/1e6:.1f} MB/s)")
    return dt


class SafetensorsReader:
    def __init__(self, path: Path):
        self.path = path
        self.fd = os.open(str(path), os.O_RDONLY)
        hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.header = json.loads(os.pread(self.fd, hdr_len, 8))
        self.data_base = 8 + hdr_len

    def get(self, key: str) -> Tuple[str, List[int], bytes]:
        info = self.header[key]
        s, e = info["data_offsets"]
        total = e - s
        if total <= 256 * 1024 * 1024:
            return info["dtype"], info["shape"], os.pread(self.fd, total, self.data_base + s)
        out = bytearray(total)
        mv = memoryview(out)
        off = 0
        chunk = 256 * 1024 * 1024
        while off < total:
            n = min(chunk, total - off)
            part = os.pread(self.fd, n, self.data_base + s + off)
            mv[off:off + len(part)] = part
            off += len(part)
        return info["dtype"], info["shape"], bytes(out)

    def close(self) -> None:
        os.close(self.fd)


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, List[int], bytes]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.part")
    header: Dict[str, object] = {"__metadata__": {"format": "ominix-mistral5-mxfp4-tp4"}}
    offset = 0
    ordered_keys = sorted(tensors.keys())
    for k in ordered_keys:
        dtype, shape, buf = tensors[k]
        nbytes = len(buf)
        expected = int(np.prod(shape)) * DTYPE_NBYTES[dtype]
        assert nbytes == expected, f"{k}: len={nbytes} != expected {expected} ({dtype} {shape})"
        header[k] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    hdr_bytes += b" " * pad

    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered_keys:
            buf = tensors[k][2]
            if len(buf) <= 256 * 1024 * 1024:
                f.write(buf)
            else:
                mv = memoryview(buf)
                chunk = 256 * 1024 * 1024
                for off in range(0, len(buf), chunk):
                    f.write(mv[off:off + chunk])
    os.replace(tmp, path)
    return 8 + len(hdr_bytes) + offset


def slice_1d(dtype: str, shape: List[int], raw: bytes, rank: int) -> Tuple[str, List[int], bytes]:
    assert len(shape) == 1 and shape[0] % WORLD_SIZE == 0, f"Bad 1D shape {shape}"
    eb = DTYPE_NBYTES[dtype]
    chunk = shape[0] // WORLD_SIZE
    b0 = rank * chunk * eb
    b1 = (rank + 1) * chunk * eb
    return dtype, [chunk], raw[b0:b1]


def slice_2d(dtype: str, shape: List[int], raw: bytes, axis: int, rank: int) -> Tuple[str, List[int], bytes]:
    assert len(shape) == 2, f"Expected 2D, got {shape}"
    eb = DTYPE_NBYTES[dtype]
    rows, cols = shape
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols * eb)
    if axis == 0:
        assert rows % WORLD_SIZE == 0, f"rows {rows} not div by {WORLD_SIZE}"
        chunk = rows // WORLD_SIZE
        sub = arr[rank * chunk : (rank + 1) * chunk, :]
        return dtype, [chunk, cols], sub.tobytes()
    elif axis == 1:
        assert cols % WORLD_SIZE == 0, f"cols {cols} not div by {WORLD_SIZE}"
        chunk = cols // WORLD_SIZE
        bc = chunk * eb
        sub = np.ascontiguousarray(arr[:, rank * bc : (rank + 1) * bc])
        return dtype, [rows, chunk], sub.tobytes()
    raise ValueError(axis)


def concat_rows(items: List[Tuple[str, List[int], bytes]]) -> Tuple[str, List[int], bytes]:
    dtype = items[0][0]
    cols = items[0][1][1]
    total_rows = 0
    chunks = []
    for dt, sh, raw in items:
        assert dt == dtype and len(sh) == 2 and sh[1] == cols, f"Incompatible concat: {dt} {sh}"
        total_rows += sh[0]
        chunks.append(raw)
    return dtype, [total_rows, cols], b"".join(chunks)


def fanout_file(local_path: Path, remote_host: str, remote_path: str) -> None:
    for attempt in range(4):
        try:
            subprocess.run(
                ["scp", "-q", "-o", "ConnectTimeout=10", str(local_path), f"{remote_host}:{remote_path}.part"],
                check=True,
            )
            subprocess.run(
                ["ssh", "-o", "ConnectTimeout=10", remote_host, f"mv '{remote_path}.part' '{remote_path}'"],
                check=True,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def push_and_cleanup_ranks(filename: str, rank_tmp_paths: Dict[int, Path]) -> None:
    r0_dst = OUT_ROOT / "rank0" / filename
    r0_dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(rank_tmp_paths[0], r0_dst)

    def push_one(r: int) -> None:
        host = HOSTS[r]
        remote_path = str(OUT_ROOT / f"rank{r}" / filename)
        fanout_file(rank_tmp_paths[r], host, remote_path)
        rank_tmp_paths[r].unlink()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(push_one, r) for r in (1, 2, 3)]
        for f in futs:
            f.result()


def load_tensor(key: str, weight_map: Dict[str, str], readers: Dict[str, SafetensorsReader],
                rb_reader: SafetensorsReader) -> Tuple[str, List[int], bytes]:
    if key.endswith("router_biases") and rb_reader is not None and key in rb_reader.header:
        return rb_reader.get(key)
    sh = weight_map[key]
    return readers[sh].get(key)


def build_dsa_tensors(
    raw_prefix: str,
    out_prefix: str,
    rank: int,
    weight_map: Dict[str, str],
    readers: Dict[str, SafetensorsReader],
    rb_reader: SafetensorsReader,
) -> Dict[str, Tuple[str, List[int], bytes]]:
    out: Dict[str, Tuple[str, List[int], bytes]] = {}
    wq = slice_2d(*load_tensor(f"{raw_prefix}.wq.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    wk = load_tensor(f"{raw_prefix}.wk.weight", weight_map, readers, rb_reader)
    wv = load_tensor(f"{raw_prefix}.wv.weight", weight_map, readers, rb_reader)
    out[f"{out_prefix}.qkv_proj.weight"] = concat_rows([wq, wk, wv])
    out[f"{out_prefix}.wo.weight"] = slice_2d(
        *load_tensor(f"{raw_prefix}.wo.weight", weight_map, readers, rb_reader), axis=1, rank=rank
    )
    # Indexer (replicated)
    for suf in ("q_input_norm.weight", "q_input_norm.bias", "wq_b.weight", "k_norm.weight", "k_norm.bias"):
        out[f"{out_prefix}.indexer.{suf}"] = load_tensor(
            f"{raw_prefix}.indexer.{suf}", weight_map, readers, rb_reader
        )
    idx_wk = load_tensor(f"{raw_prefix}.indexer.wk.weight", weight_map, readers, rb_reader)
    idx_wp = load_tensor(f"{raw_prefix}.indexer.weights_proj.weight", weight_map, readers, rb_reader)
    out[f"{out_prefix}.indexer.wk_weights.weight"] = concat_rows([idx_wk, idx_wp])
    return out


def build_gdp_tensors(
    raw_prefix: str,
    out_prefix: str,
    rank: int,
    weight_map: Dict[str, str],
    readers: Dict[str, SafetensorsReader],
    rb_reader: SafetensorsReader,
) -> Dict[str, Tuple[str, List[int], bytes]]:
    out: Dict[str, Tuple[str, List[int], bytes]] = {}
    wq = slice_2d(*load_tensor(f"{raw_prefix}.wq.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    wk = slice_2d(*load_tensor(f"{raw_prefix}.wk.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    wv = slice_2d(*load_tensor(f"{raw_prefix}.wv.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    wg = slice_2d(*load_tensor(f"{raw_prefix}.wo_gate.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    out[f"{out_prefix}.wqkv_gate.weight"] = concat_rows([wq, wk, wv, wg])

    wd = slice_2d(*load_tensor(f"{raw_prefix}.w_decay.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    wb = slice_2d(*load_tensor(f"{raw_prefix}.w_beta.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    out[f"{out_prefix}.w_decay_beta.weight"] = concat_rows([wd, wb])

    qc = slice_2d(*load_tensor(f"{raw_prefix}.q_conv1d.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    kc = slice_2d(*load_tensor(f"{raw_prefix}.k_conv1d.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    vc = slice_2d(*load_tensor(f"{raw_prefix}.v_conv1d.weight", weight_map, readers, rb_reader), axis=0, rank=rank)
    out[f"{out_prefix}.conv1d.weight"] = concat_rows([qc, kc, vc])

    # A_log & dt_bias: BF16 [40] -> slice [10] -> F32 [10]
    a_dt, a_sh, a_raw = slice_1d(*load_tensor(f"{raw_prefix}.decay.A_log", weight_map, readers, rb_reader), rank=rank)
    d_dt, d_sh, d_raw = slice_1d(*load_tensor(f"{raw_prefix}.decay.dt_bias", weight_map, readers, rb_reader), rank=rank)
    assert a_dt == "BF16" and d_dt == "BF16"
    out[f"{out_prefix}.a_log"] = ("F32", a_sh, bf16_bytes_to_f32_bytes(a_raw))
    out[f"{out_prefix}.dt_bias"] = ("F32", d_sh, bf16_bytes_to_f32_bytes(d_raw))

    out[f"{out_prefix}.o_norm.weight"] = slice_1d(
        *load_tensor(f"{raw_prefix}.o_norm.weight", weight_map, readers, rb_reader), rank=rank
    )
    out[f"{out_prefix}.wo.weight"] = slice_2d(
        *load_tensor(f"{raw_prefix}.wo.weight", weight_map, readers, rb_reader), axis=1, rank=rank
    )
    return out


def build_moe_tensors_all_ranks(
    raw_prefix: str,
    out_prefix: str,
    has_shortcut: bool,
    num_experts: int,
    weight_map: Dict[str, str],
    readers: Dict[str, SafetensorsReader],
    rb_reader: SafetensorsReader,
) -> Dict[int, Dict[str, Tuple[str, List[int], bytes]]]:
    per_rank: Dict[int, Dict[str, Tuple[str, List[int], bytes]]] = {r: {} for r in range(WORLD_SIZE)}

    # Replicated tensors
    rep_map = [
        ("gate.weight", "gate.weight"),
        ("router_biases", "router_biases"),
        ("routed_expert_down_proj.weight", "down_proj.weight"),
        ("routed_expert_norm.weight", "latent_norm.weight"),
        ("routed_expert_up_proj.weight", "up_proj.weight"),
    ]
    if has_shortcut:
        rep_map.extend([
            ("shortcut_moe_pre_norm.weight", "shortcut_norm.weight"),
            ("shortcut_moe_reader.read_logit", "shortcut_read_logit"),
        ])
    for src_suf, dst_suf in rep_map:
        val = load_tensor(f"{raw_prefix}.{src_suf}", weight_map, readers, rb_reader)
        for r in range(WORLD_SIZE):
            per_rank[r][f"{out_prefix}.{dst_suf}"] = val

    # Shared experts: w1 row-sharded, w2 col-sharded
    sw1 = load_tensor(f"{raw_prefix}.shared_experts.w1.weight", weight_map, readers, rb_reader)
    sw2 = load_tensor(f"{raw_prefix}.shared_experts.w2.weight", weight_map, readers, rb_reader)
    for r in range(WORLD_SIZE):
        per_rank[r][f"{out_prefix}.shared.w1.weight"] = slice_2d(*sw1, axis=0, rank=r)
        per_rank[r][f"{out_prefix}.shared.w2.weight"] = slice_2d(*sw2, axis=1, rank=r)

    # Routed MXFP4 experts (512): read each expert once, slice into all 4 ranks directly!
    # w1.weight: U8 [7168, 768] -> row-shard [1792, 768] -> U32 [512, 1792, 192]
    # w1.weight_scale: U8 [7168, 48] -> row-shard [1792, 48] -> U8 [512, 1792, 48]
    # w2.weight: U8 [1536, 3584] -> col-shard [1536, 896] -> U32 [512, 1536, 224]
    # w2.weight_scale: U8 [1536, 224] -> col-shard [1536, 56] -> U8 [512, 1536, 56]
    w1_bufs = [bytearray(num_experts * 1792 * 768) for _ in range(WORLD_SIZE)]
    w1s_bufs = [bytearray(num_experts * 1792 * 48) for _ in range(WORLD_SIZE)]
    w2_bufs = [bytearray(num_experts * 1536 * 896) for _ in range(WORLD_SIZE)]
    w2s_bufs = [bytearray(num_experts * 1536 * 56) for _ in range(WORLD_SIZE)]

    for e in range(num_experts):
        dt, sh, raw = load_tensor(f"{raw_prefix}.experts.{e}.w1.weight", weight_map, readers, rb_reader)
        assert dt == "U8" and sh == [7168, 768], f"Unexpected w1 {dt} {sh}"
        row_bytes = 1792 * 768
        for r in range(WORLD_SIZE):
            off = e * row_bytes
            w1_bufs[r][off : off + row_bytes] = raw[r * row_bytes : (r + 1) * row_bytes]

        dt, sh, raw = load_tensor(f"{raw_prefix}.experts.{e}.w1.weight_scale", weight_map, readers, rb_reader)
        assert dt == "U8" and sh == [7168, 48], f"Unexpected w1_scale {dt} {sh}"
        s_bytes = 1792 * 48
        for r in range(WORLD_SIZE):
            off = e * s_bytes
            w1s_bufs[r][off : off + s_bytes] = raw[r * s_bytes : (r + 1) * s_bytes]

        dt, sh, raw = load_tensor(f"{raw_prefix}.experts.{e}.w2.weight", weight_map, readers, rb_reader)
        assert dt == "U8" and sh == [1536, 3584], f"Unexpected w2 {dt} {sh}"
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(1536, 3584)
        e_bytes = 1536 * 896
        for r in range(WORLD_SIZE):
            off = e * e_bytes
            w2_bufs[r][off : off + e_bytes] = np.ascontiguousarray(arr[:, r * 896 : (r + 1) * 896]).tobytes()

        dt, sh, raw = load_tensor(f"{raw_prefix}.experts.{e}.w2.weight_scale", weight_map, readers, rb_reader)
        assert dt == "U8" and sh == [1536, 224], f"Unexpected w2_scale {dt} {sh}"
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(1536, 224)
        es_bytes = 1536 * 56
        for r in range(WORLD_SIZE):
            off = e * es_bytes
            w2s_bufs[r][off : off + es_bytes] = np.ascontiguousarray(arr[:, r * 56 : (r + 1) * 56]).tobytes()

    for r in range(WORLD_SIZE):
        per_rank[r][f"{out_prefix}.experts.w1.weight"] = ("U32", [num_experts, 1792, 192], bytes(w1_bufs[r]))
        per_rank[r][f"{out_prefix}.experts.w1.scales"] = ("U8", [num_experts, 1792, 48], bytes(w1s_bufs[r]))
        per_rank[r][f"{out_prefix}.experts.w2.weight"] = ("U32", [num_experts, 1536, 224], bytes(w2_bufs[r]))
        per_rank[r][f"{out_prefix}.experts.w2.scales"] = ("U8", [num_experts, 1536, 56], bytes(w2s_bufs[r]))

    return per_rank


def shard_unit(
    unit: str,
    unit_keys: List[str],
    block_mixer: List[str],
    block_ffn: List[str],
    block_sublayers: Dict[int, List[int]],
    num_experts: int,
    weight_map: Dict[str, str],
    readers: Dict[str, SafetensorsReader],
    rb_reader: SafetensorsReader,
) -> None:
    done_marker = DONE_DIR / f"{unit}.done"
    if done_marker.exists():
        return
    t0 = time.time()
    rank_tensors: Dict[int, Dict[str, Tuple[str, List[int], bytes]]] = {r: {} for r in range(WORLD_SIZE)}

    if unit == "global":
        emb = load_tensor("tok_embeddings.weight", weight_map, readers, rb_reader)
        norm = load_tensor("norm.weight", weight_map, readers, rb_reader)
        wrr = load_tensor("wide_residual_readout.read_logit", weight_map, readers, rb_reader)
        out_w = load_tensor("output.weight", weight_map, readers, rb_reader)
        for r in range(WORLD_SIZE):
            rank_tensors[r]["tok_embeddings.weight"] = emb
            rank_tensors[r]["norm.weight"] = norm
            rank_tensors[r]["wide_residual_readout.read_logit"] = wrr
            rank_tensors[r]["output.weight"] = slice_2d(*out_w, axis=0, rank=r)
        out_fn = "global.safetensors"

    elif unit == "vision":
        vis_dict: Dict[str, Tuple[str, List[int], bytes]] = {}
        for k in sorted(unit_keys):
            vis_dict[k] = load_tensor(k, weight_map, readers, rb_reader)
        for r in range(WORLD_SIZE):
            rank_tensors[r] = vis_dict
        out_fn = "vision.safetensors"

    elif unit == "mtp":
        for src, dst in [
            ("mtp_norm_e.weight", "mtp.norm_e.weight"),
            ("mtp_norm_h.weight", "mtp.norm_h.weight"),
            ("mtp_linear.weight", "mtp.linear.weight"),
            ("mtp_norm.weight", "mtp.norm.weight"),
            ("mtp_layers.0.attention_norm.weight", "mtp.attn_norm.weight"),
            ("mtp_layers.0.ffn_norm.weight", "mtp.ffn_norm.weight"),
        ]:
            val = load_tensor(src, weight_map, readers, rb_reader)
            for r in range(WORLD_SIZE):
                rank_tensors[r][dst] = val
        for r in range(WORLD_SIZE):
            rank_tensors[r].update(
                build_dsa_tensors("mtp_layers.0.attention", "mtp.dsa", r, weight_map, readers, rb_reader)
            )
        moe_ranks = build_moe_tensors_all_ranks(
            "mtp_layers.0", "mtp.moe", False, num_experts, weight_map, readers, rb_reader
        )
        for r in range(WORLD_SIZE):
            rank_tensors[r].update(moe_ranks[r])
        out_fn = "mtp.safetensors"

    elif unit.startswith("block_"):
        b = int(unit.split("_")[1])
        subs = sorted(block_sublayers[b])
        mixer_sub = subs[0]
        mixer_kind = block_mixer[b]
        ffn_kind = block_ffn[b]

        # Common mixer norm & wide residual connection
        for src, dst in [
            (f"layers.{mixer_sub}.attention_norm.weight", "attn_norm.weight"),
            (f"layers.{mixer_sub}.attention_connection.reader.read_logit", "attn_conn.read_logit"),
            (f"layers.{mixer_sub}.attention_connection.writer.write_logit", "attn_conn.write_logit"),
            (f"layers.{mixer_sub}.attention_connection.writer.discount.retention_logit", "attn_conn.retention_logit"),
        ]:
            val = load_tensor(src, weight_map, readers, rb_reader)
            for r in range(WORLD_SIZE):
                rank_tensors[r][dst] = val

        for r in range(WORLD_SIZE):
            if mixer_kind == "gdp":
                rank_tensors[r].update(
                    build_gdp_tensors(f"layers.{mixer_sub}.attention", "gdp", r, weight_map, readers, rb_reader)
                )
            else:
                rank_tensors[r].update(
                    build_dsa_tensors(f"layers.{mixer_sub}.attention", "dsa", r, weight_map, readers, rb_reader)
                )

        if ffn_kind == "dense":
            assert len(subs) == 2, f"Dense block {b} expected 2 sublayers, got {subs}"
            ffn_sub = subs[1]
            for src, dst in [
                (f"layers.{ffn_sub}.ffn_norm.weight", "ffn_norm.weight"),
                (f"layers.{ffn_sub}.ffn_connection.reader.read_logit", "ffn_conn.read_logit"),
                (f"layers.{ffn_sub}.ffn_connection.writer.write_logit", "ffn_conn.write_logit"),
                (f"layers.{ffn_sub}.ffn_connection.writer.discount.retention_logit", "ffn_conn.retention_logit"),
            ]:
                val = load_tensor(src, weight_map, readers, rb_reader)
                for r in range(WORLD_SIZE):
                    rank_tensors[r][dst] = val
            w1 = load_tensor(f"layers.{ffn_sub}.ffn.ffn.w1.weight", weight_map, readers, rb_reader)
            w2 = load_tensor(f"layers.{ffn_sub}.ffn.ffn.w2.weight", weight_map, readers, rb_reader)
            for r in range(WORLD_SIZE):
                rank_tensors[r]["ffn.w1.weight"] = slice_2d(*w1, axis=0, rank=r)
                rank_tensors[r]["ffn.w2.weight"] = slice_2d(*w2, axis=1, rank=r)

        elif ffn_kind == "moe":
            # In Mistral consolidated checkpoints, MoE tensors are fused under mixer_sub!
            for src, dst in [
                (f"layers.{mixer_sub}.ffn_norm.weight", "ffn_norm.weight"),
                (f"layers.{mixer_sub}.ffn_connection.reader.read_logit", "ffn_conn.read_logit"),
                (f"layers.{mixer_sub}.ffn_connection.writer.write_logit", "ffn_conn.write_logit"),
                (f"layers.{mixer_sub}.ffn_connection.writer.discount.retention_logit", "ffn_conn.retention_logit"),
            ]:
                val = load_tensor(src, weight_map, readers, rb_reader)
                for r in range(WORLD_SIZE):
                    rank_tensors[r][dst] = val
            moe_ranks = build_moe_tensors_all_ranks(
                f"layers.{mixer_sub}", "moe", True, num_experts, weight_map, readers, rb_reader
            )
            for r in range(WORLD_SIZE):
                rank_tensors[r].update(moe_ranks[r])
        out_fn = f"{unit}.safetensors"
    else:
        raise ValueError(f"Unknown unit {unit}")

    # Write all 4 rank files and fan out
    rank_tmp_paths: Dict[int, Path] = {}
    tot_r0 = 0
    for r in range(WORLD_SIZE):
        p = STAGE_DIR / f"out_{unit}_r{r}.safetensors"
        sz = write_safetensors(p, rank_tensors[r])
        if r == 0:
            tot_r0 = sz
        rank_tmp_paths[r] = p

    push_and_cleanup_ranks(out_fn, rank_tmp_paths)
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text("ok\n")
    log(f"Sharded & distributed {out_fn} ({tot_r0/1e6:.1f} MB/rank) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(META_DIR / "params.json") as f:
        params = json.load(f)
    with open(META_DIR / "consolidated.safetensors.index.json") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    sublayer_to_block, block_mixer, block_ffn = parse_hybrid_pattern(params["hybrid_layer_pattern"])
    num_blocks = len(block_mixer)
    num_experts = int(params["moe"]["num_experts"])
    block_sublayers: Dict[int, List[int]] = collections.defaultdict(list)
    for sub, blk in enumerate(sublayer_to_block):
        block_sublayers[blk].append(sub)

    unit_keys: Dict[str, List[str]] = collections.defaultdict(list)
    unit_shards: Dict[str, Set[str]] = collections.defaultdict(set)
    all_shards = sorted(set(weight_map.values()))
    rb_keys: List[str] = []

    for k, sh in weight_map.items():
        u = classify_tensor(k, sublayer_to_block)
        unit_keys[u].append(k)
        if k.endswith("router_biases"):
            rb_keys.append(k)
        else:
            unit_shards[u].add(sh)

    expected_units = ["global", "vision", "mtp"] + [f"block_{b:02d}" for b in range(num_blocks)]
    assert set(unit_keys.keys()) == set(expected_units), (
        f"Unit mismatch: missing={set(expected_units)-set(unit_keys)}, extra={set(unit_keys)-set(expected_units)}"
    )
    assert sum(len(v) for v in unit_keys.values()) == len(weight_map)
    log(f"Validated all {len(weight_map)} tensors across {len(expected_units)} units ({num_blocks} blocks + global/vision/mtp), {len(rb_keys)} router_biases.")

    if args.dry_run:
        # Verify max raw shards alive simultaneously
        alive: Set[str] = set()
        done: Set[str] = set()
        max_alive = 0
        for sh in all_shards:
            alive.add(sh)
            for u in expected_units:
                if u not in done and unit_shards[u].issubset(alive):
                    done.add(u)
            still_needed: Set[str] = set()
            for u in expected_units:
                if u not in done:
                    still_needed |= unit_shards[u]
            max_alive = max(max_alive, len(alive))
            alive &= still_needed
        log(f"DRY RUN OK: all {len(done)}/{len(expected_units)} units complete; peak raw shards on disk = {max_alive} (~{max_alive*20} GB)")
        return

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "rank0").mkdir(parents=True, exist_ok=True)

    # Create directories and push metadata files to all 4 Macs
    for r, host in enumerate(HOSTS):
        rdir = OUT_ROOT / f"rank{r}"
        if r == 0:
            rdir.mkdir(parents=True, exist_ok=True)
            for fn in META_FILES:
                shutil.copy2(META_DIR / fn, rdir / fn)
                shutil.copy2(META_DIR / fn, OUT_ROOT / fn)
        else:
            subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, f"mkdir -p '{rdir}'"], check=True)
            for fn in META_FILES:
                fanout_file(META_DIR / fn, host, str(rdir / fn))
    log("Synced metadata (params.json, tekken.json, README.md, LICENSE.md) to ms001..ms004.")

    rb_file = STAGE_DIR / "router_biases.safetensors"
    downloaded: Set[str] = set()
    readers: Dict[str, SafetensorsReader] = {}
    rb_reader: SafetensorsReader = None

    def is_unit_done(u: str) -> bool:
        return (DONE_DIR / f"{u}.done").exists()

    # Check if all units are already done
    if all(is_unit_done(u) for u in expected_units):
        log("All units already done!")
        return

    # Prefetch executor (1 shard ahead)
    dl_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    prefetch_fut = None
    prefetch_name = None

    def needed_shards_remaining() -> Set[str]:
        s: Set[str] = set()
        if not rb_file.exists():
            s.add(all_shards[0])
        for u in expected_units:
            if not is_unit_done(u):
                s |= unit_shards[u]
        return s

    try:
        remaining_shards = needed_shards_remaining()
        ordered_todo = [sh for sh in all_shards if sh in remaining_shards]
        log(f"Need {len(ordered_todo)}/{len(all_shards)} raw shards to complete remaining units.")

        for idx, sh in enumerate(ordered_todo):
            dst = RAW_DIR / sh
            if prefetch_fut is not None and prefetch_name == sh:
                prefetch_fut.result()
                prefetch_fut = None
                prefetch_name = None
            else:
                download_shard_parallel(sh, dst)

            # Kick off prefetch of next shard immediately!
            if idx + 1 < len(ordered_todo):
                next_sh = ordered_todo[idx + 1]
                prefetch_name = next_sh
                prefetch_fut = dl_pool.submit(download_shard_parallel, next_sh, RAW_DIR / next_sh)

            readers[sh] = SafetensorsReader(dst)
            downloaded.add(sh)

            # Extract all router_biases from shard 1 on first arrival
            if sh == all_shards[0] and not rb_file.exists():
                rb_dict = {}
                for k in rb_keys:
                    assert weight_map[k] == sh, f"Expected {k} in {sh}, got {weight_map[k]}"
                    rb_dict[k] = readers[sh].get(k)
                write_safetensors(rb_file, rb_dict)
                log(f"Extracted {len(rb_dict)} router_biases into {rb_file}")

            if rb_reader is None and rb_file.exists():
                rb_reader = SafetensorsReader(rb_file)

            # Shard every newly ready unit!
            for u in expected_units:
                if not is_unit_done(u) and unit_shards[u].issubset(downloaded):
                    shard_unit(
                        u,
                        unit_keys[u],
                        block_mixer,
                        block_ffn,
                        block_sublayers,
                        num_experts,
                        weight_map,
                        readers,
                        rb_reader,
                    )

            # Garbage-collect any downloaded raw shard no longer needed!
            still_needed = needed_shards_remaining()
            for old_sh in list(downloaded):
                if old_sh not in still_needed:
                    readers[old_sh].close()
                    del readers[old_sh]
                    downloaded.remove(old_sh)
                    raw_p = RAW_DIR / old_sh
                    if raw_p.exists():
                        raw_p.unlink()
                        log(f"Deleted raw shard {old_sh} (all dependent units done)")
    finally:
        dl_pool.shutdown(wait=True)
        for rdr in readers.values():
            rdr.close()
        if rb_reader is not None:
            rb_reader.close()

    # Final verification across all 4 ranks!
    assert all(is_unit_done(u) for u in expected_units), "Not all units finished!"
    log("ALL 55 UNITS (52 blocks + global + vision + mtp) SHARDED & VERIFIED ACROSS ms001..ms004!")
    shutil.rmtree(RAW_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
