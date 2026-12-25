#!/usr/bin/env python3
"""
Convert photorealistic 2x Neural SR checkpoints (`2xNomosUni_span_multijpg_ldl` &
`2xNomosUni_compact_multijpg_ldl`) from safetensors directly into Apple ANE-native
CoreML `.mlpackage` / `.mlmodelc` bundles (zero PyTorch dependency, zero-copy CVPixelBuffer I/O).
"""

import argparse
import os
import subprocess
import time
import numpy as np
from safetensors.numpy import load_file
import coremltools as ct
from coremltools.proto import FeatureTypes_pb2 as ft
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def set_rgb_image_output(mlmodel, out_w: int, out_h: int):
    """Ensure CoreML mlprogram output is a native 32BGRA CVPixelBuffer (ImageType RGB)."""
    spec = mlmodel.get_spec()
    out = spec.description.output[0]
    out.type.imageType.colorSpace = ft.ImageFeatureType.RGB
    out.type.imageType.width = out_w
    out.type.imageType.height = out_h
    return ct.models.MLModel(spec, weights_dir=mlmodel.weights_dir)


def fold_conv3xc(w_map: dict, prefix: str):
    """Exact Conv3XC reparameterization (1x1 -> 3x3 -> 1x1 + 1x1 skip -> single 3x3 conv)."""
    w1 = w_map[f"{prefix}.conv.0.weight"].astype(np.float64)  # [mid1, c_in, 1, 1]
    b1 = w_map[f"{prefix}.conv.0.bias"].astype(np.float64)    # [mid1]
    w2 = w_map[f"{prefix}.conv.1.weight"].astype(np.float64)  # [mid2, mid1, 3, 3]
    b2 = w_map[f"{prefix}.conv.1.bias"].astype(np.float64)    # [mid2]
    w3 = w_map[f"{prefix}.conv.2.weight"].astype(np.float64)  # [c_out, mid2, 1, 1]
    b3 = w_map[f"{prefix}.conv.2.bias"].astype(np.float64)    # [c_out]
    sk_w = w_map[f"{prefix}.sk.weight"].astype(np.float64)    # [c_out, c_in, 1, 1]
    sk_b = w_map[f"{prefix}.sk.bias"].astype(np.float64)      # [c_out]

    # Exact composition of 1x1 (w1) -> 3x3 (w2) -> 1x1 (w3)
    w12 = np.einsum("omkh,mc->ockh", w2, w1[:, :, 0, 0])
    b12 = np.einsum("omkh,m->o", w2, b1) + b2
    w123 = np.einsum("po,ockh->pckh", w3[:, :, 0, 0], w12)
    b123 = np.einsum("po,o->p", w3[:, :, 0, 0], b12) + b3

    w_folded = w123.copy()
    w_folded[:, :, 1, 1] += sk_w[:, :, 0, 0]
    b_folded = b123 + sk_b
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


CRD_TO_DCR = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]


def build_span_mlpackage(safetensors_path: str, width: int, height: int, out_pkg: str):
    w_map = load_file(safetensors_path)
    has_no_norm = "no_norm" in w_map
    use_norm = not has_no_norm

    # Verify our folding matches saved eval_conv (if saved after eval)
    wf_chk, bf_chk = fold_conv3xc(w_map, "block_1.c1_r")
    diff_eval = np.max(np.abs(wf_chk - w_map["block_1.c1_r.eval_conv.weight"]))
    print(f"[SPAN] Reparam check vs eval_conv max_diff={diff_eval:.6f} (use_norm={use_norm})")

    layers = {}
    for name in ["conv_1", "conv_2"] + [f"block_{b}.c{c}_r" for b in range(1, 7) for c in (1, 2, 3)]:
        layers[name] = fold_conv3xc(w_map, name)
    w_cat = w_map["conv_cat.weight"].astype(np.float32)
    b_cat = w_map["conv_cat.bias"].astype(np.float32)
    # Permute final 12-ch conv from PyTorch CRD -> CoreML DCR so native ANE depth_to_space is bit-exact!
    w_up = w_map["upsampler.0.weight"].astype(np.float32)[CRD_TO_DCR]
    b_up = w_map["upsampler.0.bias"].astype(np.float32)[CRD_TO_DCR]

    # For SPAN with use_norm=True: x_norm = (x_01 - rgb_mean) * 255.0 = x_255 - rgb_mean * 255.0
    rgb_mean_255 = (np.array([0.4488, 0.4371, 0.4040], dtype=np.float32) * 255.0).reshape(1, 3, 1, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, height, width), dtype=types.fp32)])
    def prog(input_image):
        if use_norm:
            x = mb.sub(x=input_image, y=rgb_mean_255)
        else:
            x = mb.mul(x=input_image, y=np.float32(1.0 / 255.0))

        def conv3(inp, key):
            w, b = layers[key]
            return mb.conv(x=inp, weight=w, bias=b, pad_type="same")

        def spab(inp, b_idx):
            o1 = conv3(inp, f"block_{b_idx}.c1_r")
            o1_a = mb.silu(x=o1)
            o2 = conv3(o1_a, f"block_{b_idx}.c2_r")
            o2_a = mb.silu(x=o2)
            o3 = conv3(o2_a, f"block_{b_idx}.c3_r")
            att = mb.sub(x=mb.sigmoid(x=o3), y=np.float32(0.5))
            out = mb.mul(x=mb.add(x=o3, y=inp), y=att)
            return out, o1_a  # Upstream PyTorch SPAB uses SiLU(inplace=True), mutating out1 in-place!

        f0 = conv3(x, "conv_1")
        b1, _ = spab(f0, 1)
        b2, _ = spab(b1, 2)
        b3, _ = spab(b2, 3)
        b4, _ = spab(b3, 4)
        b5, _ = spab(b4, 5)
        b6, b5_2 = spab(b5, 6)

        b6c = conv3(b6, "conv_2")
        cat = mb.concat(values=[f0, b6c, b1, b5_2], axis=1)
        fused = mb.conv(x=cat, weight=w_cat, bias=b_cat, pad_type="valid")
        up = mb.conv(x=fused, weight=w_up, bias=b_up, pad_type="same")

        rgb01 = mb.depth_to_space(x=up, block_size=2)
        rgb255 = mb.clip(x=mb.mul(x=rgb01, y=np.float32(255.0)), alpha=0.0, beta=255.0)
        return mb.identity(x=rgb255, name="output_image")

    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
        inputs=[ct.ImageType(name="input_image", shape=(1, 3, height, width), color_layout=ct.colorlayout.RGB, scale=1.0)],
        outputs=[ct.ImageType(name="output_image", color_layout=ct.colorlayout.RGB)],
    )
    mlmodel = set_rgb_image_output(mlmodel, width * 2, height * 2)
    mlmodel.save(out_pkg)
    print(f"[SPAN] Saved {out_pkg}")


def build_compact_mlpackage(safetensors_path: str, width: int, height: int, out_pkg: str):
    w_map = load_file(safetensors_path)
    # Count conv+prelu pairs: body.0/1, body.2/3, ..., body.32/33, final conv body.34
    conv_indices = sorted(
        int(k.split(".")[1]) for k in w_map.keys() if k.startswith("body.") and k.endswith(".bias")
    )
    print(f"[Compact] {len(conv_indices)} convs: {conv_indices[0]}..{conv_indices[-1]}")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, height, width), dtype=types.fp32)])
    def prog(input_image):
        x01 = mb.mul(x=input_image, y=np.float32(1.0 / 255.0))
        h = x01
        for ci in conv_indices[:-1]:
            w = w_map[f"body.{ci}.weight"].astype(np.float32)
            b = w_map[f"body.{ci}.bias"].astype(np.float32)
            alpha = w_map[f"body.{ci + 1}.weight"].astype(np.float32)
            h = mb.conv(x=h, weight=w, bias=b, pad_type="same")
            h = mb.prelu(x=h, alpha=alpha)

        last_ci = conv_indices[-1]
        up = mb.conv(
            x=h,
            weight=w_map[f"body.{last_ci}.weight"].astype(np.float32)[CRD_TO_DCR],
            bias=w_map[f"body.{last_ci}.bias"].astype(np.float32)[CRD_TO_DCR],
            pad_type="same",
        )
        res = mb.depth_to_space(x=up, block_size=2)

        base = mb.upsample_nearest_neighbor(x=x01, scale_factor_height=2, scale_factor_width=2)
        rgb01 = mb.add(x=res, y=base)
        rgb255 = mb.clip(x=mb.mul(x=rgb01, y=np.float32(255.0)), alpha=0.0, beta=255.0)
        return mb.identity(x=rgb255, name="output_image")

    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
        inputs=[ct.ImageType(name="input_image", shape=(1, 3, height, width), color_layout=ct.colorlayout.RGB, scale=1.0)],
        outputs=[ct.ImageType(name="output_image", color_layout=ct.colorlayout.RGB)],
    )
    mlmodel = set_rgb_image_output(mlmodel, width * 2, height * 2)
    mlmodel.save(out_pkg)
    print(f"[Compact] Saved {out_pkg}")


def compile_mlmodelc(pkg_path: str, out_dir: str):
    import json
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(pkg_path))[0] + ".mlmodelc"
    dst = os.path.join(out_dir, name)
    swift_code = (
        "import CoreML\n"
        "import Foundation\n"
        f"let src = URL(fileURLWithPath: {json.dumps(pkg_path)})\n"
        f"let dst = URL(fileURLWithPath: {json.dumps(dst)})\n"
        "let tmp = try MLModel.compileModel(at: src)\n"
        "try? FileManager.default.removeItem(at: dst)\n"
        "try FileManager.default.moveItem(at: tmp, to: dst)\n"
    )
    subprocess.run(["swift", "-e", swift_code], check=True)
    print(f"[coremlc] Compiled {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/Users/Shared/models/SR-2x/coreml")
    ap.add_argument("--models", default="span,compact")
    ap.add_argument("--sizes", default="768x448,896x512")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",") if s.strip()]

    for m in models:
        for w, h in sizes:
            pkg = os.path.join(args.out_dir, f"sr2x_{m}_{w}x{h}.mlpackage")
            if m == "span":
                build_span_mlpackage("/Users/Shared/models/SR-2x/2xNomosUni_span_multijpg_ldl.safetensors", w, h, pkg)
            elif m == "compact":
                build_compact_mlpackage("/Users/Shared/models/SR-2x/2xNomosUni_compact_multijpg_ldl.safetensors", w, h, pkg)
            compile_mlmodelc(pkg, args.out_dir)


if __name__ == "__main__":
    main()
