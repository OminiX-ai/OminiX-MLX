#!/usr/bin/env python3
"""Pure-Python converter: Wan2.2_VAE.pth (PyTorch zip) -> wan22_vae_enc.safetensors (encoder + conv1).

Zero PyTorch dependency. Preserves all 86 FP32 encoder + conv1 weights verbatim for
`magi2-mlx/src/wan_vae_enc.rs` (I2V first-frame & R2V reference image/video encoding).
"""

import argparse
import io
import os
import pickle
import time
import zipfile
from collections import OrderedDict

import mlx.core as mx
import numpy as np

STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
    "IntStorage": np.int32,
    "LongStorage": np.int64,
    "ByteStorage": np.uint8,
}


class _Storage:
    def __init__(self, key: str, stype_name: str, size: int):
        self.key = key
        self.stype_name = stype_name
        self.size = size


class _Tensor:
    def __init__(self, storage: _Storage, offset: int, shape, stride):
        self.storage = storage
        self.offset = offset
        self.shape = tuple(shape)
        self.stride = tuple(stride)


def _rebuild_tensor_v2(storage, offset, shape, stride, *args):
    return _Tensor(storage, offset, shape, stride)


class _Unpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        _, stype, key, _loc, size = pid
        name = getattr(stype, "__name__", str(stype))
        return _Storage(str(key), name, int(size))

    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        return type(name, (), {"__name__": name})


def convert(src_pth: str, dst_safetensors: str, include_decoder: bool = False):
    t0 = time.time()
    with zipfile.ZipFile(src_pth, "r") as zf:
        names = zf.namelist()
        pkl_name = [n for n in names if n.endswith("data.pkl")][0]
        prefix = pkl_name[: -len("data.pkl")]
        raw_dict = _Unpickler(io.BytesIO(zf.read(pkl_name))).load()
        if isinstance(raw_dict, dict) and "state_dict" in raw_dict:
            raw_dict = raw_dict["state_dict"]

        storage_cache = {}
        out_tensors = {}
        total_bytes = 0
        for key, tensor in raw_dict.items():
            if not include_decoder and not (key.startswith("encoder.") or key.startswith("conv1.")):
                continue
            st = tensor.storage
            if st.key not in storage_cache:
                data_path = f"{prefix}data/{st.key}"
                raw_bytes = zf.read(data_path)
                if st.stype_name == "BFloat16Storage":
                    u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
                    arr_flat = (u16.astype(np.uint32) << 16).view(np.float32)
                else:
                    dt = STORAGE_DTYPES[st.stype_name]
                    arr_flat = np.frombuffer(raw_bytes, dtype=dt)
                storage_cache[st.key] = arr_flat
            flat = storage_cache[st.key]
            numel = int(np.prod(tensor.shape)) if tensor.shape else 1
            arr = np.array(flat[tensor.offset : tensor.offset + numel], dtype=np.float32).reshape(tensor.shape)
            out_tensors[key] = mx.array(arr)
            total_bytes += arr.nbytes

    os.makedirs(os.path.dirname(os.path.abspath(dst_safetensors)), exist_ok=True)
    mx.save_safetensors(dst_safetensors, out_tensors)
    dt_s = time.time() - t0
    print(
        f"[convert_wan22_vae_enc] Converted {len(out_tensors)} tensors "
        f"({total_bytes / (1024 ** 2):.1f} MiB) -> {dst_safetensors} in {dt_s:.2f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Convert Wan2.2_VAE.pth encoder weights to safetensors")
    ap.add_argument("--src", default="/Users/Shared/models/MAGI-2-NVFP4/vae/Wan2.2_VAE.pth")
    ap.add_argument("--dst", default="/Users/Shared/models/MAGI-2-NVFP4/vae/wan22_vae_enc.safetensors")
    ap.add_argument("--include-decoder", action="store_true")
    args = ap.parse_args()
    convert(args.src, args.dst, args.include_decoder)


if __name__ == "__main__":
    main()
