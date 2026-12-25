#!/Users/Shared/agentx/venv/bin/python
"""Bit-exact TP=4 -> TP=2 weight shard merger for Mistral 5 Flash (`NemoChonk-Flash-422B-MXFP4`).

Merges two adjacent TP=4 rank directories `(rank_a, rank_b)` into a single TP=2 rank directory:
  - TP=2 rank0 (ms003): merges TP=4 rank0 (ms001) + rank1 (ms002)
  - TP=2 rank1 (ms004): merges TP=4 rank2 (ms003) + rank3 (ms004)

Handles every fused projection with exact sub-tensor interleaving:
  - `*.dsa.qkv_proj.weight`: splits `[wq(2048), wk(256), wv(256)]` -> `[wq_a, wq_b, wk, wv]` (`[4608, 5632]`)
  - `gdp.wqkv_gate.weight`: splits `[wq(1280), wk(3840), wv(1920), wg(640)]` -> interleaved `[15360, 5632]`
  - `gdp.w_decay_beta.weight`: splits `[wd(10), wb(30)]` -> interleaved `[80, 5632]`
  - `gdp.conv1d.weight`: splits `[qc(1280), kc(3840), vc(1920)]` -> interleaved `[14080, 4]`
  - `*.experts.w1.{weight,scales}`: concat along axis 1 (`[512, 3584, 192]` U32 / `[512, 3584, 48]` U8)
  - `*.experts.w2.{weight,scales}`: concat along axis 2 (`[512, 1536, 448]` U32 / `[512, 1536, 112]` U8)
  - Row-sharded (`output.weight`, `ffn.w1`, `shared.w1`, `gdp.a_log`, `gdp.dt_bias`, `gdp.o_norm`): axis 0
  - Col-sharded (`ffn.w2`, `shared.w2`, `gdp.wo`, `*.dsa.wo`): axis 1
  - Replicated (`tok_embeddings`, `norm`, `wide_residual_readout`, `vision`, `indexer`, `gate`, `down_proj`, `up_proj`, etc.): verbatim from rank_a

Streams one `.safetensors` file at a time from remote hosts via `scp` into a tiny temp dir (<4 GB peak)
so zero HuggingFace re-download is needed and disk headroom stays huge.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DTYPE_NBYTES = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}


def read_safetensors(path: Path) -> Dict[str, Tuple[str, List[int], bytes]]:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        header = json.loads(os.pread(fd, hdr_len, 8))
        base = 8 + hdr_len
        out: Dict[str, Tuple[str, List[int], bytes]] = {}
        for k, info in header.items():
            if k == "__metadata__":
                continue
            s, e = info["data_offsets"]
            total = e - s
            if total <= 256 * 1024 * 1024:
                buf = os.pread(fd, total, base + s)
            else:
                ba = bytearray(total)
                mv = memoryview(ba)
                off = 0
                while off < total:
                    n = min(256 * 1024 * 1024, total - off)
                    chunk = os.pread(fd, n, base + s + off)
                    mv[off : off + len(chunk)] = chunk
                    off += len(chunk)
                buf = bytes(ba)
            out[k] = (info["dtype"], list(info["shape"]), buf)
        return out
    finally:
        os.close(fd)


def write_safetensors(path: Path, tensors: Dict[str, Tuple[str, List[int], bytes]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.part")
    header: Dict[str, object] = {"__metadata__": {"format": "ominix-mistral5-mxfp4-tp2"}}
    offset = 0
    ordered = sorted(tensors.keys())
    for k in ordered:
        dt, sh, buf = tensors[k]
        expected = int(np.prod(sh)) * DTYPE_NBYTES[dt]
        assert len(buf) == expected, f"{k}: len={len(buf)} != expected {expected} ({dt} {sh})"
        header[k] = {"dtype": dt, "shape": list(sh), "data_offsets": [offset, offset + len(buf)]}
        offset += len(buf)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    hdr_bytes += b" " * pad
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered:
            buf = tensors[k][2]
            if len(buf) <= 256 * 1024 * 1024:
                f.write(buf)
            else:
                mv = memoryview(buf)
                for off in range(0, len(buf), 256 * 1024 * 1024):
                    f.write(mv[off : off + 256 * 1024 * 1024])
    os.replace(tmp, path)
    return 8 + len(hdr_bytes) + offset


def as_u8(dt: str, sh: List[int], buf: bytes) -> np.ndarray:
    eb = DTYPE_NBYTES[dt]
    return np.frombuffer(buf, dtype=np.uint8).reshape(*sh[:-1], sh[-1] * eb)


def merge_axis(a: Tuple[str, List[int], bytes], b: Tuple[str, List[int], bytes], axis: int) -> Tuple[str, List[int], bytes]:
    dt_a, sh_a, buf_a = a
    dt_b, sh_b, buf_b = b
    assert dt_a == dt_b and sh_a == sh_b, f"Shape/dtype mismatch: {dt_a} {sh_a} vs {dt_b} {sh_b}"
    if axis == 0:
        out_sh = [sh_a[0] * 2] + sh_a[1:]
        return dt_a, out_sh, buf_a + buf_b
    arr_a = as_u8(dt_a, sh_a, buf_a)
    arr_b = as_u8(dt_b, sh_b, buf_b)
    cat = np.ascontiguousarray(np.concatenate([arr_a, arr_b], axis=axis))
    out_sh = list(sh_a)
    out_sh[axis] *= 2
    return dt_a, out_sh, cat.tobytes()


def merge_interleaved_rows(
    a: Tuple[str, List[int], bytes],
    b: Tuple[str, List[int], bytes],
    splits: List[int],
    replicated_tail: int = 0,
) -> Tuple[str, List[int], bytes]:
    dt_a, sh_a, buf_a = a
    dt_b, sh_b, buf_b = b
    assert dt_a == dt_b and sh_a == sh_b and len(sh_a) == 2
    rows, cols = sh_a
    assert sum(splits) + replicated_tail == rows, f"Bad splits {splits}+{replicated_tail} for rows={rows}"
    eb = DTYPE_NBYTES[dt_a]
    row_bytes = cols * eb
    parts: List[bytes] = []
    off = 0
    for s in splits:
        n = s * row_bytes
        parts.append(buf_a[off : off + n])
        parts.append(buf_b[off : off + n])
        off += n
    if replicated_tail > 0:
        n = replicated_tail * row_bytes
        parts.append(buf_a[off : off + n])
    out_rows = sum(splits) * 2 + replicated_tail
    return dt_a, [out_rows, cols], b"".join(parts)


def merge_tensor(key: str, a: Tuple[str, List[int], bytes], b: Tuple[str, List[int], bytes]) -> Tuple[str, List[int], bytes]:
    # 1. Special fused multi-part projections
    if key.endswith(".qkv_proj.weight"):
        # [wq(2048), wk(256), wv(256)] -> [wq_a(2048), wq_b(2048), wk(256), wv(256)]
        return merge_interleaved_rows(a, b, [2048], replicated_tail=512)
    if key == "gdp.wqkv_gate.weight":
        # [wq(1280), wk(3840), wv(1920), wg(640)] -> interleaved [15360, 5632]
        return merge_interleaved_rows(a, b, [1280, 3840, 1920, 640])
    if key == "gdp.w_decay_beta.weight":
        # [wd(10), wb(30)] -> interleaved [80, 5632]
        return merge_interleaved_rows(a, b, [10, 30])
    if key == "gdp.conv1d.weight":
        # [qc(1280), kc(3840), vc(1920)] -> interleaved [14080, 4]
        return merge_interleaved_rows(a, b, [1280, 3840, 1920])

    # 2. 3D routed MXFP4 experts
    if key.endswith(".experts.w1.weight") or key.endswith(".experts.w1.scales"):
        return merge_axis(a, b, axis=1)
    if key.endswith(".experts.w2.weight") or key.endswith(".experts.w2.scales"):
        return merge_axis(a, b, axis=2)

    # 3. Simple row-sharded (axis 0)
    if key in (
        "output.weight",
        "ffn.w1.weight",
        "gdp.a_log",
        "gdp.dt_bias",
        "gdp.o_norm.weight",
    ) or key.endswith(".shared.w1.weight"):
        return merge_axis(a, b, axis=0)

    # 4. Simple col-sharded (axis 1)
    if key in ("ffn.w2.weight", "gdp.wo.weight") or key.endswith(".shared.w2.weight") or key.endswith(".dsa.wo.weight") or key == "dsa.wo.weight":
        return merge_axis(a, b, axis=1)

    # 5. Everything else is replicated — sanity check identical shape & dtype
    assert a[0] == b[0] and a[1] == b[1], f"Unexpected replicated mismatch on {key}: {a[0]} {a[1]} vs {b[0]} {b[1]}"
    return a


def fetch_file(spec: str, filename: str, tmp_dir: Path, tag: str) -> Tuple[Path, bool]:
    """Return `(local_path, is_temp)` for `spec` = `/local/dir` or `host:/remote/dir`."""
    if ":" in spec:
        host, rdir = spec.split(":", 1)
        dst = tmp_dir / f"{tag}_{filename}"
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", f"{host}:{rdir}/{filename}", str(dst)],
            check=True,
        )
        return dst, True
    return Path(spec) / filename, False


def push_file(local_path: Path, dst_spec: str, filename: str) -> None:
    if ":" in dst_spec:
        host, rdir = dst_spec.split(":", 1)
        rpath = f"{rdir}/{filename}"
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", str(local_path), f"{host}:{rpath}.part"],
            check=True,
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f"mv -f '{rpath}.part' '{rpath}'"],
            check=True,
        )
        local_path.unlink(missing_ok=True)
    else:
        dst_p = Path(dst_spec) / filename
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        os.replace(local_path, dst_p)


def remote_existing_files(dst_spec: str) -> set:
    if ":" in dst_spec:
        host, rdir = dst_spec.split(":", 1)
        subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f"mkdir -p '{rdir}'"], check=True)
        out = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, f"ls -1 '{rdir}' 2>/dev/null || true"],
            text=True,
        )
        return {line.strip() for line in out.splitlines() if line.strip() and not line.strip().endswith(".part")}
    p = Path(dst_spec)
    p.mkdir(parents=True, exist_ok=True)
    return {x.name for x in p.iterdir() if x.is_file() and x.stat().st_size > 0 and not x.name.endswith(".part")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-a", required=True, help="Local path or host:/path to TP=4 rank_a (e.g. rank0 or rank2)")
    ap.add_argument("--src-b", required=True, help="Local path or host:/path to TP=4 rank_b (e.g. rank1 or rank3)")
    ap.add_argument("--dst", required=True, help="Local path or host:/path output TP=2 rank directory")
    ap.add_argument("--workers", type=int, default=2, help="Parallel block workers")
    args = ap.parse_args()

    existing = remote_existing_files(args.dst)
    tmp_dir = Path(tempfile.mkdtemp(prefix="m5_tp2_merge_"))
    t0 = time.monotonic()

    try:
        # Copy metadata + vision verbatim from src-a
        for meta in ("params.json", "tekken.json", "vision.safetensors"):
            if meta in existing:
                print(f"[skip] {meta}", flush=True)
                continue
            src_p, is_tmp = fetch_file(args.src_a, meta, tmp_dir, "a")
            stage_p = tmp_dir / f"out_{meta}"
            if is_tmp:
                os.replace(src_p, stage_p)
            else:
                shutil.copy2(src_p, stage_p)
            sz = stage_p.stat().st_size
            push_file(stage_p, args.dst, meta)
            print(f"[copy] {meta} ({sz/1e6:.1f} MB)", flush=True)

        files = ["global.safetensors", "mtp.safetensors"] + [f"block_{i:02d}.safetensors" for i in range(52)]
        todo = [(idx, fn) for idx, fn in enumerate(files, 1) if fn not in existing]
        print(f"Merging {len(todo)}/{len(files)} files ({len(existing)} already present) -> {args.dst}", flush=True)

        from concurrent.futures import ThreadPoolExecutor, as_completed

        def do_one(idx: int, fn: str) -> str:
            tf = time.monotonic()
            pa, tmp_a = fetch_file(args.src_a, fn, tmp_dir, f"a_{idx}")
            pb, tmp_b = fetch_file(args.src_b, fn, tmp_dir, f"b_{idx}")
            ta = read_safetensors(pa)
            tb = read_safetensors(pb)
            if tmp_a:
                pa.unlink(missing_ok=True)
            if tmp_b:
                pb.unlink(missing_ok=True)
            assert set(ta.keys()) == set(tb.keys()), f"Key mismatch in {fn}"
            merged = {k: merge_tensor(k, ta[k], tb[k]) for k in ta}
            stage_p = tmp_dir / f"out_{idx}_{fn}"
            sz = write_safetensors(stage_p, merged)
            del ta, tb, merged
            push_file(stage_p, args.dst, fn)
            return f"[{idx:2d}/{len(files)}] merged {fn:20s} -> {sz/1e6:7.1f} MB in {time.monotonic()-tf:.2f}s"

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(do_one, idx, fn) for idx, fn in todo]
            for fut in as_completed(futs):
                print(fut.result(), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"=== TP=2 merge complete in {time.monotonic()-t0:.1f}s -> {args.dst} ===", flush=True)


if __name__ == "__main__":
    main()
