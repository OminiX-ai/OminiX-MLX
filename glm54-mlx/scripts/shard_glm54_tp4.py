#!/Users/Shared/mlx-env/venv/bin/python3
"""Streaming multi-connection HuggingFace downloader + lossless TP=4 pre-sharder
for official native FP8 E4M3 zai-org/GLM-5.4-FP8 (757 GB, 78 main Loop layers + Layer 78 MTP + 24L Vision).

Design:
  - Streams shards 00001..00142 in order with 16 parallel HTTP range connections (~100 MB/s).
  - Keeps at most 2-3 raw shards (~15 GB) in staging at any instant, deleting each raw
    shard as soon as all layers/visual tensors referencing it have been sharded and fanned out.
  - Converts safetensors dtype F8_E4M3 -> U8 (exact same raw 1-byte FP8 E4M3 bits,
    zero dequantization, directly loadable as Uint8 by MLX & custom Metal FP8 kernels).
  - Stacks the 256 MoE experts per layer into contiguous TP=4 [256, out_local, in_local]
    weights and [256, out_blk, in_blk] exact F32 weight_scale_inv tensors.
  - Bundles global embeddings, final norm, TP=4 lm_head, and loop_region_gate_1_{0,1}
    into rank{r}/global.safetensors.
  - Bundles the 24-layer BF16 vision tower (model.visual.*) into visual.safetensors
    synced across all 4 Macs.
  - Writes rank 0 locally on ms001 and fans out rank 1/2/3 in parallel over 10GbE to
    ms002/ms003/ms004 under /Users/Shared/models/GLM-5.4-FP8-TP4/rank{r}/.
  - Zero GPU usage, peak CPU RAM < 3.5 GB (safe alongside live dsv41-serve).
  - Fully resumable via per-layer/global/visual .done markers.
"""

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

REPO = "zai-org/GLM-5.4-FP8"
HF_BASE = f"https://huggingface.co/{REPO}/resolve/main"
OUT_ROOT = Path("/Users/Shared/models/GLM-5.4-FP8-TP4")
STAGE_DIR = Path("/Users/Shared/tmp_glm54_stage")
DONE_DIR = STAGE_DIR / "done"
HOSTS = ["ms001", "ms002", "ms003", "ms004"]  # rank 0..3
WORLD_SIZE = 4

META_FILES = [
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
]

ROW_SHARD_KEYS = {
    "self_attn.q_b_proj.weight",
    "self_attn.q_b_proj.weight_scale_inv",
    "self_attn.kv_b_proj.weight",
    "self_attn.kv_b_proj.weight_scale_inv",
    "mlp.gate_proj.weight",
    "mlp.gate_proj.weight_scale_inv",
    "mlp.up_proj.weight",
    "mlp.up_proj.weight_scale_inv",
    "mlp.shared_experts.gate_proj.weight",
    "mlp.shared_experts.gate_proj.weight_scale_inv",
    "mlp.shared_experts.up_proj.weight",
    "mlp.shared_experts.up_proj.weight_scale_inv",
}

COL_SHARD_KEYS = {
    "self_attn.o_proj.weight",
    "self_attn.o_proj.weight_scale_inv",
    "mlp.down_proj.weight",
    "mlp.down_proj.weight_scale_inv",
    "mlp.shared_experts.down_proj.weight",
    "mlp.shared_experts.down_proj.weight_scale_inv",
}

REPLICATED_KEYS = {
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_proj.weight_scale_inv",
    "self_attn.q_a_layernorm.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_a_proj_with_mqa.weight_scale_inv",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.indexer.wq_b.weight",
    "self_attn.indexer.wq_b.weight_scale_inv",
    "self_attn.indexer.wk.weight",
    "self_attn.indexer.wk.weight_scale_inv",
    "self_attn.indexer.k_norm.weight",
    "self_attn.indexer.k_norm.bias",
    "self_attn.indexer.weights_proj.weight",
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    # Layer 78 MTP keys
    "eh_proj.weight",
    "enorm.weight",
    "hnorm.weight",
    "shared_head.norm.weight",
}

DTYPE_NBYTES = {
    "F8_E4M3": 1,
    "U8": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
}


def hf_headers(extra: Dict[str, str] = None) -> Dict[str, str]:
    h = {"User-Agent": "ominix-glm54-sharder/1.0"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    if extra:
        h.update(extra)
    return h


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def resolve_url_and_size(url: str) -> Tuple[str, int]:
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, method="HEAD", headers=hf_headers())
            with urllib.request.urlopen(req, timeout=30) as r:
                final_url = r.geturl()
                size = int(r.headers["Content-Length"])
                return final_url, size
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed HEAD {url}")


def download_small(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=hf_headers())
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
            os.replace(tmp, dst)
            return
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def download_shard_parallel(shard_name: str, dst: Path, num_streams: int = 16, chunk_mb: int = 16) -> float:
    url = f"{HF_BASE}/{shard_name}"
    if dst.exists():
        _, expected = resolve_url_and_size(url)
        if dst.stat().st_size == expected:
            return 0.0
        dst.unlink()

    final_url, total_size = resolve_url_and_size(url)
    tmp = dst.with_suffix(".safetensors.part")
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
                req = urllib.request.Request(cur_url, headers={"Range": f"bytes={s}-{e}"})
                with urllib.request.urlopen(req, timeout=60) as r:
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
    mb_s = total_size / dt / 1e6
    log(f"Downloaded {shard_name} ({total_size/1e9:.2f} GB) in {dt:.1f}s ({mb_s:.1f} MB/s)")
    return dt


def fetch_single_tensor_remote(shard_name: str, tensor_name: str) -> Tuple[str, List[int], bytes]:
    url = f"{HF_BASE}/{shard_name}"
    final_url, _ = resolve_url_and_size(url)
    req = urllib.request.Request(final_url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=30) as r:
        hdr_len = struct.unpack("<Q", r.read())[0]
    req = urllib.request.Request(final_url, headers={"Range": f"bytes=8-{8 + hdr_len - 1}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        hdr = json.loads(r.read())
    info = hdr[tensor_name]
    data_base = 8 + hdr_len
    s, e = info["data_offsets"]
    req = urllib.request.Request(final_url, headers={"Range": f"bytes={data_base + s}-{data_base + e - 1}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    assert len(raw) == e - s
    return info["dtype"], info["shape"], raw


class SafetensorsReader:
    def __init__(self, path: Path):
        self.path = path
        self.fd = os.open(str(path), os.O_RDONLY)
        hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.header = json.loads(os.pread(self.fd, hdr_len, 8))
        self.data_base = 8 + hdr_len

    def get_view(self, key: str) -> Tuple[str, List[int], bytes]:
        info = self.header[key]
        s, e = info["data_offsets"]
        return info["dtype"], info["shape"], os.pread(self.fd, e - s, self.data_base + s)

    def close(self) -> None:
        os.close(self.fd)


def write_safetensors(
    path: Path,
    tensors: Dict[str, Tuple[str, List[int], bytes]],
    fmt: str = "ominix-glm54-fp8-tp4",
) -> int:
    """Write a safetensors file with 64-byte aligned offsets (standard & mmap-friendly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.part")
    header = {"__metadata__": {"format": fmt}}
    offset = 0
    ordered_keys = sorted(tensors.keys())
    for k in ordered_keys:
        dtype, shape, buf = tensors[k]
        out_dtype = "U8" if dtype == "F8_E4M3" else dtype
        nbytes = len(buf)
        expected = int(np.prod(shape)) * DTYPE_NBYTES[out_dtype]
        assert nbytes == expected, f"{k}: len={nbytes} != expected {expected} ({out_dtype} {shape})"
        header[k] = {
            "dtype": out_dtype,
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
            f.write(tensors[k][2])
    os.replace(tmp, path)
    return 8 + len(hdr_bytes) + offset


def slice_2d(dtype: str, shape: List[int], view: bytes, axis: int, rank: int) -> Tuple[str, List[int], bytes]:
    assert len(shape) == 2, f"Expected 2D tensor, got {shape}"
    elem_bytes = DTYPE_NBYTES[dtype]
    rows, cols = shape
    arr = np.frombuffer(view, dtype=np.uint8).reshape(rows, cols * elem_bytes)
    if axis == 0:
        assert rows % WORLD_SIZE == 0, f"rows {rows} not divisible by {WORLD_SIZE}"
        chunk = rows // WORLD_SIZE
        sub = arr[rank * chunk : (rank + 1) * chunk, :]
        out_shape = [chunk, cols]
    elif axis == 1:
        assert cols % WORLD_SIZE == 0, f"cols {cols} not divisible by {WORLD_SIZE}"
        chunk = cols // WORLD_SIZE
        bchunk = chunk * elem_bytes
        sub = np.ascontiguousarray(arr[:, rank * bchunk : (rank + 1) * bchunk])
        out_shape = [rows, chunk]
    else:
        raise ValueError(axis)
    return dtype, out_shape, sub.tobytes()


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


def shard_global(shard1_path: Path, norm_shard: str) -> None:
    done_marker = DONE_DIR / "global.done"
    if done_marker.exists():
        log("Skipping global (already done)")
        return
    t0 = time.time()
    norm_dt, norm_sh, norm_raw = fetch_single_tensor_remote(norm_shard, "model.language_model.norm.weight")
    reader = SafetensorsReader(shard1_path)
    try:
        emb_dt, emb_sh, emb_bytes = reader.get_view("model.language_model.embed_tokens.weight")
        lm_dt, lm_sh, lm_bytes = reader.get_view("lm_head.weight")
        gate_tensors = {}
        for gk in (
            "loop_region_gate_1_0.weight",
            "loop_region_gate_1_0.bias",
            "loop_region_gate_1_1.weight",
            "loop_region_gate_1_1.bias",
        ):
            gate_tensors[gk] = reader.get_view(gk)

        rank_tmp_paths = {}
        for r in range(WORLD_SIZE):
            lm_slice = slice_2d(lm_dt, lm_sh, lm_bytes, axis=0, rank=r)
            tensors = {
                "model.embed_tokens.weight": (emb_dt, emb_sh, emb_bytes),
                "model.norm.weight": (norm_dt, norm_sh, norm_raw),
                "lm_head.weight": lm_slice,
            }
            tensors.update(gate_tensors)
            p = STAGE_DIR / f"out_global_r{r}.safetensors"
            write_safetensors(p, tensors)
            rank_tmp_paths[r] = p
    finally:
        reader.close()

    push_and_cleanup_ranks("global.safetensors", rank_tmp_paths)
    done_marker.write_text("ok\n")
    sz_mb = (OUT_ROOT / "rank0" / "global.safetensors").stat().st_size / 1e6
    log(f"Sharded & distributed global.safetensors ({sz_mb:.1f} MB/rank) in {time.time() - t0:.1f}s")


def shard_visual(visual_keys: List[str], weight_map: Dict[str, str], shard_dir: Path) -> None:
    done_marker = DONE_DIR / "visual.done"
    if done_marker.exists():
        log("Skipping visual (already done)")
        return
    t0 = time.time()
    prefix = "model.visual."
    needed_shards = sorted({weight_map[k] for k in visual_keys})
    readers = {s: SafetensorsReader(shard_dir / s) for s in needed_shards}
    try:
        out_tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
        for full_k in visual_keys:
            assert full_k.startswith(prefix), full_k
            short_k = full_k[len(prefix) :]
            out_tensors[short_k] = readers[weight_map[full_k]].get_view(full_k)
        tmp_vis = STAGE_DIR / "out_visual.safetensors"
        write_safetensors(tmp_vis, out_tensors, fmt="ominix-glm54-visual-bf16")
    finally:
        for rdr in readers.values():
            rdr.close()

    dst_local = OUT_ROOT / "visual.safetensors"
    os.replace(tmp_vis, dst_local)

    def push_vis(r: int) -> None:
        fanout_file(dst_local, HOSTS[r], str(OUT_ROOT / "visual.safetensors"))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(push_vis, r) for r in (1, 2, 3)]
        for f in futs:
            f.result()

    done_marker.write_text("ok\n")
    sz_mb = dst_local.stat().st_size / 1e6
    log(f"Packaged & synced visual.safetensors ({len(visual_keys)} tensors, {sz_mb:.1f} MB) in {time.time() - t0:.1f}s")


def shard_layer(layer_idx: int, layer_keys: List[str], weight_map: Dict[str, str], shard_dir: Path) -> None:
    done_marker = DONE_DIR / f"layer_{layer_idx:02d}.done"
    if done_marker.exists():
        log(f"Skipping layer {layer_idx:02d} (already done)")
        return
    t0 = time.time()
    prefix = f"model.language_model.layers.{layer_idx}."
    needed_shards = sorted({weight_map[k] for k in layer_keys})
    readers = {s: SafetensorsReader(shard_dir / s) for s in needed_shards}

    try:
        expert_re = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
        normal_keys = []
        expert_map: Dict[Tuple[str, str], Dict[int, str]] = collections.defaultdict(dict)

        for full_k in layer_keys:
            assert full_k.startswith(prefix), full_k
            short_k = full_k[len(prefix) :]
            m = expert_re.match(short_k)
            if m:
                e_id = int(m.group(1))
                proj = m.group(2)
                kind = m.group(3)
                expert_map[(proj, kind)][e_id] = full_k
            else:
                normal_keys.append((short_k, full_k))

        if expert_map:
            assert len(expert_map) == 6, f"L{layer_idx}: expected 6 expert tensor groups, got {len(expert_map)}"
            for gk, emap in expert_map.items():
                assert len(emap) == 256, f"L{layer_idx} {gk}: expected 256 experts, got {len(emap)}"

        rank_tmp_paths: Dict[int, Path] = {}
        for r in range(WORLD_SIZE):
            out_tensors: Dict[str, Tuple[str, List[int], bytes]] = {}

            for short_k, full_k in normal_keys:
                dt, sh, mv = readers[weight_map[full_k]].get_view(full_k)
                if short_k in ROW_SHARD_KEYS:
                    out_tensors[short_k] = slice_2d(dt, sh, mv, axis=0, rank=r)
                elif short_k in COL_SHARD_KEYS:
                    out_tensors[short_k] = slice_2d(dt, sh, mv, axis=1, rank=r)
                elif short_k in REPLICATED_KEYS:
                    out_tensors[short_k] = (dt, sh, mv)
                else:
                    raise KeyError(f"Unhandled tensor key: {full_k} ({short_k})")

            for proj, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                for kind in ("weight", "weight_scale_inv"):
                    if (proj, kind) not in expert_map:
                        continue
                    emap = expert_map[(proj, kind)]
                    k0 = emap[0]
                    dt0, sh0, _ = readers[weight_map[k0]].get_view(k0)
                    elem_b = DTYPE_NBYTES[dt0]
                    rows, cols = sh0
                    if axis == 0:
                        out_rows, out_cols = rows // WORLD_SIZE, cols
                    else:
                        out_rows, out_cols = rows, cols // WORLD_SIZE
                    per_e_bytes = out_rows * out_cols * elem_b
                    stacked = bytearray(256 * per_e_bytes)
                    dst_arr = np.frombuffer(stacked, dtype=np.uint8).reshape(256, out_rows, out_cols * elem_b)

                    for e in range(256):
                        fk = emap[e]
                        dt, sh, mv = readers[weight_map[fk]].get_view(fk)
                        assert dt == dt0 and sh == sh0
                        src_arr = np.frombuffer(mv, dtype=np.uint8).reshape(rows, cols * elem_b)
                        if axis == 0:
                            dst_arr[e] = src_arr[r * out_rows : (r + 1) * out_rows, :]
                        else:
                            bchunk = out_cols * elem_b
                            dst_arr[e] = src_arr[:, r * bchunk : (r + 1) * bchunk]

                    out_key = f"mlp.switch_mlp.{proj}.{kind}"
                    out_tensors[out_key] = (dt0, [256, out_rows, out_cols], stacked)

            p = STAGE_DIR / f"out_l{layer_idx:02d}_r{r}.safetensors"
            write_safetensors(p, out_tensors)
            rank_tmp_paths[r] = p

    finally:
        for rdr in readers.values():
            rdr.close()

    push_and_cleanup_ranks(f"layer_{layer_idx:02d}.safetensors", rank_tmp_paths)
    done_marker.write_text("ok\n")
    dt_s = time.time() - t0
    sz_mb = (OUT_ROOT / "rank0" / f"layer_{layer_idx:02d}.safetensors").stat().st_size / 1e6
    log(f"Layer {layer_idx:02d}/78 sharded & distributed ({sz_mb:.1f} MB/rank) in {dt_s:.1f}s")


def sync_metadata() -> Dict[str, str]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "rank0").mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    DONE_DIR.mkdir(parents=True, exist_ok=True)

    for r in (1, 2, 3):
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", HOSTS[r], f"mkdir -p '{OUT_ROOT}/rank{r}'"],
            check=True,
        )

    for mf in META_FILES:
        dst = OUT_ROOT / mf
        if not dst.exists():
            log(f"Downloading metadata {mf}...")
            download_small(f"{HF_BASE}/{mf}", dst)
        for r in (1, 2, 3):
            subprocess.run(
                ["scp", "-q", "-o", "ConnectTimeout=10", str(dst), f"{HOSTS[r]}:{OUT_ROOT}/{mf}"],
                check=True,
            )

    with open(OUT_ROOT / "model.safetensors.index.json") as f:
        return json.load(f)["weight_map"]


def main() -> None:
    max_layers_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 79
    t_start = time.time()
    weight_map = sync_metadata()
    log(f"Metadata synced to all 4 Macs. Total tensors: {len(weight_map)}")

    global_shard = weight_map["model.language_model.embed_tokens.weight"]
    norm_shard = weight_map["model.language_model.norm.weight"]

    layer_keys: Dict[int, List[str]] = collections.defaultdict(list)
    layer_shards: Dict[int, Set[str]] = collections.defaultdict(set)
    visual_keys: List[str] = []
    visual_shards: Set[str] = set()

    for k, s in weight_map.items():
        if k.startswith("model.visual."):
            visual_keys.append(k)
            visual_shards.add(s)
        elif k.startswith("model.language_model.layers."):
            parts = k.split(".")
            l = int(parts[3])
            layer_keys[l].append(k)
            layer_shards[l].add(s)

    all_shards = sorted(set(weight_map.values()))
    pending_layers = {l for l in range(79) if not (DONE_DIR / f"layer_{l:02d}.done").exists()}
    need_global = not (DONE_DIR / "global.done").exists()
    need_visual = not (DONE_DIR / "visual.done").exists()
    log(f"Pending layers: {len(pending_layers)}/79, need_global={need_global}, need_visual={need_visual}")

    needed_shards: Set[str] = set()
    for l in pending_layers:
        needed_shards |= layer_shards[l]
    if need_global:
        needed_shards.add(global_shard)
    if need_visual:
        needed_shards |= visual_shards

    ordered_shards = [s for s in all_shards if s in needed_shards]
    log(f"Shards to stream: {len(ordered_shards)}/{len(all_shards)}")

    if not ordered_shards:
        log("ALL 79 LAYERS + GLOBAL + VISUAL COMPLETE!")
        return

    rem_shards = {l: set(layer_shards[l]) for l in pending_layers}
    rem_visual = set(visual_shards) if need_visual else set()
    shard_to_layers: Dict[str, List[int]] = collections.defaultdict(list)
    for l in pending_layers:
        for s in layer_shards[l]:
            shard_to_layers[s].append(l)

    downloaded_shards: Set[str] = set()
    layers_done_count = 79 - len(pending_layers)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_exec:
        def start_dl(idx: int):
            if idx < len(ordered_shards):
                sn = ordered_shards[idx]
                return dl_exec.submit(download_shard_parallel, sn, STAGE_DIR / sn, 16, 16)
            return None

        next_fut = start_dl(0)
        for idx, shard_name in enumerate(ordered_shards):
            next_fut.result()
            downloaded_shards.add(shard_name)

            next_fut = (
                start_dl(idx + 1)
                if (idx + 1 < len(ordered_shards) and layers_done_count < max_layers_arg)
                else None
            )

            if need_global and shard_name == global_shard:
                shard_global(STAGE_DIR / shard_name, norm_shard)
                need_global = False

            ready_layers = []
            for l in sorted(shard_to_layers[shard_name]):
                if l in rem_shards:
                    rem_shards[l].discard(shard_name)
                    if not rem_shards[l]:
                        ready_layers.append(l)

            for l in ready_layers:
                shard_layer(l, layer_keys[l], weight_map, STAGE_DIR)
                del rem_shards[l]
                layers_done_count += 1

            if need_visual and shard_name in rem_visual:
                rem_visual.discard(shard_name)
                if not rem_visual:
                    shard_visual(visual_keys, weight_map, STAGE_DIR)
                    need_visual = False

            still_needed: Set[str] = set()
            for l in rem_shards:
                still_needed |= layer_shards[l]
            if need_global:
                still_needed.add(global_shard)
            if need_visual:
                still_needed |= rem_visual | (visual_shards & downloaded_shards)

            for ds in list(downloaded_shards):
                if ds not in still_needed:
                    p = STAGE_DIR / ds
                    if p.exists():
                        p.unlink()
                    downloaded_shards.discard(ds)

            elapsed_min = (time.time() - t_start) / 60.0
            log(
                f"Progress: shard {idx+1}/{len(ordered_shards)}, "
                f"layers {layers_done_count}/79, visual={'ok' if not need_visual else 'pending'}, "
                f"cached_raw={len(downloaded_shards)}, elapsed={elapsed_min:.1f}m"
            )
            if layers_done_count >= max_layers_arg and not need_visual:
                if next_fut is not None:
                    next_fut.result()
                log(f"Reached requested max_layers={max_layers_arg}; exiting cleanly.")
                return

    log(f"ALL 79 LAYERS + GLOBAL + VISUAL SHARDED & DISTRIBUTED IN {(time.time() - t_start)/60.0:.1f} min!")


if __name__ == "__main__":
    main()
