#!/usr/bin/env python3
"""
Stream-download DAGroup-PKU/RBA-MAGI-2-NVFP4 (277.81 GiB = 37 shards), pre-unswizzle CuTe
32x4x4 E4M3FN scales + pack E2M1 nibbles into uint32 for zero-copy MLX Metal 4 NAX nvfp4,
and distribute EP=4 shards (4 MoE heads = 1024 experts per Mac) across ms001..ms004.

Peak extra scratch disk on ms001: ~14 GiB.
Final disk footprint: ~99 GiB on ms001, ~96 GiB each on ms002..ms004.
100% CPU-only (zero GPU usage -> safe alongside live dsv41-serve & h3-daemon) and resumable.
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Keep HF/Xet caches inside raw_scratch and purge after each shard so ms001's SSD never accumulates 278 GiB!
_XET_CACHE = "/Users/Shared/models/MAGI-2-NVFP4/raw_scratch/xet_cache"
_HUB_CACHE = "/Users/Shared/models/MAGI-2-NVFP4/raw_scratch/hub_cache"
os.environ["HF_XET_CACHE"] = _XET_CACHE
os.environ["HF_HUB_CACHE"] = _HUB_CACHE

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file, save_file

REPO = "DAGroup-PKU/RBA-MAGI-2-NVFP4"
ROOT = Path("/Users/Shared/models/MAGI-2-NVFP4")
SCRATCH = ROOT / "raw_scratch"
EP4_DIR = ROOT / "ep4"
HOSTS = ["ms001", "ms002", "ms003", "ms004"]

# Fast direct TB5 link-local IPs from ms001 to ms002..ms004 (fall back to ssh host alias if needed)
RSYNC_TARGETS = {
    "ms002": "ms002",
    "ms003": "ms003",
    "ms004": "ms004",
}


def run(cmd):
    subprocess.run(cmd, check=True)


def remote_exists(host: str, path: str, min_bytes: int) -> bool:
    if host == "ms001":
        p = Path(path)
        return p.exists() and p.stat().st_size >= min_bytes
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
         f"test -f {path} && test $(stat -f%z {path}) -ge {min_bytes}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def ensure_remote_dirs():
    EP4_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for h in HOSTS[1:]:
        run(["ssh", "-o", "BatchMode=yes", h, f"mkdir -p {EP4_DIR}"])


def unswizzle_scales(swz: np.ndarray, n: int, k: int) -> np.ndarray:
    e = swz.shape[0]
    g = k // 16
    assert n % 128 == 0 and g % 4 == 0
    return np.ascontiguousarray(
        swz.reshape(e, n // 128, g // 4, 32, 4, 4)
        .transpose(0, 1, 4, 3, 2, 5)
        .reshape(e, n, g)
    )


def pack_u8_to_u32(qw_u8: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(qw_u8)
    assert c.dtype == np.uint8 and c.shape[-1] % 4 == 0
    return c.view(np.uint32)


def sync_file_to_host(local_path: Path, host: str, remote_path: str):
    run([
        "rsync", "-a", "--partial",
        "-e", "ssh -o BatchMode=yes -o Compression=no",
        str(local_path), f"{RSYNC_TARGETS[host]}:{remote_path}",
    ])


def purge_hf_caches():
    for d in (_XET_CACHE, _HUB_CACHE, str(SCRATCH / ".cache"), str(ROOT / ".cache")):
        shutil.rmtree(d, ignore_errors=True)


def prepare_shard1():
    """Download model-00001-of-00037.safetensors (34.81 GiB non-expert BF16/FP32) and sync to all 4 Macs."""
    fname = "model-00001-of-00037.safetensors"
    dst = ROOT / fname
    min_sz = 37_000_000_000  # ~37.37 GB
    if not (dst.exists() and dst.stat().st_size >= min_sz):
        t0 = time.time()
        print(f"[shard 1/37] Downloading {fname} (34.81 GiB)...", flush=True)
        hf_hub_download(REPO, fname, local_dir=str(ROOT))
        purge_hf_caches()
        print(f"[shard 1/37] Downloaded in {time.time() - t0:.1f}s ({dst.stat().st_size / 1024**3:.2f} GiB)", flush=True)
    else:
        print(f"[shard 1/37] Already present on ms001 ({dst.stat().st_size / 1024**3:.2f} GiB)", flush=True)

    # Sync metadata + shard 1 to ms002..ms004 in parallel
    meta_files = ["config.json", "configs.json", "model.safetensors.index.json", "audio_latent_stats.safetensors"]
    missing_hosts = [h for h in HOSTS[1:] if not remote_exists(h, str(dst), min_sz)]
    if missing_hosts:
        t0 = time.time()
        print(f"[shard 1/37] Syncing to {missing_hosts} in parallel...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = []
            for h in missing_hosts:
                for mf in meta_files:
                    mp = ROOT / mf
                    if mp.exists():
                        sync_file_to_host(mp, h, str(ROOT / mf))
                futs.append(ex.submit(sync_file_to_host, dst, h, str(dst)))
            for f in futs:
                f.result()
        print(f"[shard 1/37] Synced to {missing_hosts} in {time.time() - t0:.1f}s", flush=True)
    else:
        print("[shard 1/37] Already synced on all 4 Macs.", flush=True)


def prepare_moe_layer(layer_idx: int):
    """Stream-download layer_idx (2..37), unswizzle & split into 4 rank files (1.69 GiB each), sync, cleanup."""
    fname = f"model-{layer_idx:05d}-of-00037.safetensors"
    min_rank_sz = 1_750_000_000  # ~1.81 GB per rank file

    # Check if all 4 ranks already have this layer ready
    all_done = all(
        remote_exists(HOSTS[r], str(EP4_DIR / f"layer_{layer_idx:02d}_rank{r}.safetensors"), min_rank_sz)
        for r in range(4)
    )
    if all_done:
        print(f"[layer {layer_idx:02d}/37] Already ready on all 4 Macs, skipping.", flush=True)
        raw_p = SCRATCH / fname
        if raw_p.exists():
            raw_p.unlink()
        return

    t0 = time.time()
    raw_p = SCRATCH / fname
    if not (raw_p.exists() and raw_p.stat().st_size >= 7_000_000_000):
        print(f"[layer {layer_idx:02d}/37] Downloading {fname} (6.75 GiB)...", flush=True)
        hf_hub_download(REPO, fname, local_dir=str(SCRATCH))
    t_dl = time.time() - t0

    t1 = time.time()
    raw = load_file(str(raw_p))
    prefix = f"block.layers.{layer_idx}.mlp.moe_mlp"

    tmp_remote_files = []
    for r in range(4):
        p0, p1 = 2 * r, 2 * r + 1
        out_name = f"layer_{layer_idx:02d}_rank{r}.safetensors"
        out_path = EP4_DIR / out_name if r == 0 else SCRATCH / out_name

        if not remote_exists(HOSTS[r], str(EP4_DIR / out_name), min_rank_sz):
            gu_qw = np.concatenate([
                raw[f"{prefix}.W_gate_up.part_{p0}.qweight"],
                raw[f"{prefix}.W_gate_up.part_{p1}.qweight"],
            ], axis=0)
            gu_sc = np.concatenate([
                raw[f"{prefix}.W_gate_up.part_{p0}.scales_swizzled"],
                raw[f"{prefix}.W_gate_up.part_{p1}.scales_swizzled"],
            ], axis=0)
            dn_qw = np.concatenate([
                raw[f"{prefix}.W_down.part_{p0}.qweight"],
                raw[f"{prefix}.W_down.part_{p1}.qweight"],
            ], axis=0)
            dn_sc = np.concatenate([
                raw[f"{prefix}.W_down.part_{p0}.scales_swizzled"],
                raw[f"{prefix}.W_down.part_{p1}.scales_swizzled"],
            ], axis=0)

            tensors = {
                "W_gate_up.qweight_u32": pack_u8_to_u32(gu_qw),
                "W_gate_up.scales_u8": unswizzle_scales(gu_sc, 4096, 512),
                "W_down.qweight_u32": pack_u8_to_u32(dn_qw),
                "W_down.scales_u8": unswizzle_scales(dn_sc, 512, 2048),
            }
            save_file(tensors, str(out_path))
            del gu_qw, gu_sc, dn_qw, dn_sc, tensors
            if r > 0:
                tmp_remote_files.append((r, out_path, str(EP4_DIR / out_name)))
    del raw
    t_conv = time.time() - t1

    t2 = time.time()
    if tmp_remote_files:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(sync_file_to_host, lp, HOSTS[r], rp) for (r, lp, rp) in tmp_remote_files]
            for f in futs:
                f.result()
        for (_, lp, _) in tmp_remote_files:
            if lp.exists():
                lp.unlink()
    t_sync = time.time() - t2

    # Remove raw 6.75 GiB shard and HF/Xet caches immediately to keep peak disk tiny!
    if raw_p.exists():
        raw_p.unlink()
    purge_hf_caches()
    print(
        f"[layer {layer_idx:02d}/37] DONE (dl={t_dl:.1f}s, unswizzle+save={t_conv:.1f}s, rsync={t_sync:.1f}s)",
        flush=True,
    )


def main():
    ensure_remote_dirs()
    layers = list(range(2, 38))
    if len(sys.argv) > 1 and sys.argv[1] == "--layers-only":
        for L in layers:
            prepare_moe_layer(L)
        return
    # Process layer 2 first (already in raw_scratch), then shard 1, then layers 3..37!
    prepare_moe_layer(2)
    prepare_shard1()
    for L in range(3, 38):
        prepare_moe_layer(L)
    print("ALL 37 SHARDS OF RBA-MAGI-2-NVFP4 PREPARED & DISTRIBUTED ACROSS ms001..ms004!", flush=True)


if __name__ == "__main__":
    main()
