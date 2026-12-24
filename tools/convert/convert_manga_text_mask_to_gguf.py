#!/usr/bin/env python
"""Convert LinguaGacha lg_text_mask_onnx (text_mask.onnx) -> GGUF F32 / F16.

Pure-Python ONNX protobuf parser (requires only ``numpy`` and ``gguf``, no
``onnx`` package dependency).

Architecture (184 ONNX nodes, 79 Convs, all BatchNorms pre-folded):
  MobileNetV3-Large encoder (detail_1x, enc2, enc4, enc8, enc16, enc32) +
  5-stage depthwise-separable UNet decoder (up16, up8, up4, up2, up1) +
  1x1 head -> Sigmoid.
  Input : [1, 4, H, W] float32 (RGB/255 + binary prompt mask), H/W multiples of 32
  Output: [1, 1, H, W] float32 probability map in [0, 1]

Names: every Conv node is named mechanically from its ONNX node path by
stripping ``/model/`` and ``/Conv`` and dropping redundant container prefixes
(e.g. ``/model/enc8/enc8.0/block/block.2/fc1/Conv`` -> ``enc8.0.block.2.fc1``).
Every Conv emits ``<name>.weight`` and ``<name>.bias`` (158 tensors total).

Usage:
    python tools/convert/convert_manga_text_mask_to_gguf.py --src model/manga
    python tools/convert/convert_manga_text_mask_to_gguf.py --src model/manga --f16
"""
import argparse
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = "text_mask.onnx"
DST_F32 = "text_mask.f32.gguf"
DST_F16 = "text_mask.f16.gguf"


# ---------------------------------------------------------------------------
# Minimal pure-Python ONNX protobuf reader
# ---------------------------------------------------------------------------


def _read_varint(buf, i):
    r = s = 0
    while True:
        b = buf[i]
        i += 1
        r |= (b & 0x7F) << s
        if not (b & 0x80):
            return r, i
        s += 7


def _iter_fields(buf):
    i, n = 0, len(buf)
    while i < n:
        tag, i = _read_varint(buf, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _read_varint(buf, i)
        elif wt == 1:
            v = buf[i:i + 8]
            i += 8
        elif wt == 2:
            l, i = _read_varint(buf, i)
            v = buf[i:i + l]
            i += l
        elif wt == 5:
            v = buf[i:i + 4]
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        yield fn, wt, v


def _parse_tensor_proto(buf):
    dims, name, data_type = [], "", 0
    raw_data = None
    float_data = []
    for fn, wt, v in _iter_fields(buf):
        if fn == 1:  # dims
            if wt == 0:
                dims.append(v)
            elif wt == 2:
                j = 0
                while j < len(v):
                    d, j = _read_varint(v, j)
                    dims.append(d)
        elif fn == 2:  # data_type (1 = FLOAT)
            data_type = v
        elif fn == 4:  # float_data
            if wt == 5:
                float_data.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                float_data.extend(np.frombuffer(v, dtype="<f4").tolist())
        elif fn == 8:  # name
            name = v.decode("utf-8")
        elif fn == 9:  # raw_data
            raw_data = v
    if data_type != 1:
        raise ValueError(f"Unexpected TensorProto data_type={data_type} for {name}")
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype="<f4").reshape(tuple(dims)).copy()
    else:
        arr = np.asarray(float_data, dtype=np.float32).reshape(tuple(dims))
    return name, np.ascontiguousarray(arr, dtype=np.float32)


def _parse_onnx_convs(onnx_path):
    with open(onnx_path, "rb") as f:
        raw = f.read()
    graph = next(v for fn, wt, v in _iter_fields(raw) if fn == 7)
    inits = {}
    convs = []
    for fn, wt, v in _iter_fields(graph):
        if fn == 5:  # initializer
            name, arr = _parse_tensor_proto(v)
            inits[name] = arr
        elif fn == 1:  # node
            inp, out, op, nm = [], [], "", ""
            for f2, w2, v2 in _iter_fields(v):
                if f2 == 1:
                    inp.append(v2.decode("utf-8"))
                elif f2 == 2:
                    out.append(v2.decode("utf-8"))
                elif f2 == 3:
                    nm = v2.decode("utf-8")
                elif f2 == 4:
                    op = v2.decode("utf-8")
            if op == "Conv":
                convs.append((nm, inp))
    return inits, convs


def semantic_name(node_name):
    s = node_name.strip("/")
    if s.startswith("model/"):
        s = s[len("model/"):]
    if s.endswith("/Conv"):
        s = s[:-len("/Conv")]
    parts = [p for p in s.split("/") if p]
    cleaned = []
    for i, p in enumerate(parts):
        if i + 1 < len(parts) and parts[i + 1].startswith(p + "."):
            continue
        cleaned.append(p)
    return ".".join(cleaned)


def convert(src_dir, out_dir, dry_run=False, f16=False):
    onnx_path = os.path.join(src_dir, SRC)
    inits, convs = _parse_onnx_convs(onnx_path)
    out, used = {}, set()
    for nm, inp in convs:
        key = semantic_name(nm)
        wn = inp[1]
        if wn not in inits:
            raise KeyError(f"Missing weight initializer {wn} for {nm}")
        out[key + ".weight"] = inits[wn]
        used.add(wn)
        if len(inp) > 2 and inp[2]:
            bn = inp[2]
            if bn not in inits:
                raise KeyError(f"Missing bias initializer {bn} for {nm}")
            out[key + ".bias"] = inits[bn]
            used.add(bn)

    leftover = [k for k in inits if k not in used]
    nparam = sum(v.size for v in out.values())
    print(f"\n=== text_mask (MobileNetV3-Large + UNet) ===")
    print(f"  convs {len(convs)}  ->  tensors {len(out)}  params {nparam / 1e6:.2f}M  "
          f"F32 {sum(v.nbytes for v in out.values()) / 1e6:.2f} MB")
    print(f"  leftover initializers {len(leftover)}")
    if leftover:
        print(f"  !! unused initializers: {leftover[:8]}")
        return 1
    longest = max(len(k) for k in out)
    print(f"  longest name {longest} chars")
    if dry_run:
        for k, v in list(out.items())[:12]:
            print(f"    {k:32s} {tuple(v.shape)}")
        return 0

    from gguf import GGUFWriter, GGMLQuantizationType as QT

    dst_name = DST_F16 if f16 else DST_F32
    dst_path = os.path.join(out_dir, dst_name)
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    w = GGUFWriter(dst_path, arch="text_mask_mnv3")
    w.add_string("text_mask.kind", "mobilenetv3_large_unet_f16" if f16 else "mobilenetv3_large_unet")
    w.add_uint32("text_mask.input_channels", 4)
    w.add_uint32("text_mask.output_channels", 1)
    w.add_uint32("text_mask.align", 32)
    for k, v in out.items():
        # Store standard conv weights (OC > 1, IC > 1 -> non-depthwise, non-head) as F16 when --f16.
        # Keep depthwise (IC == 1), head (OC == 1), and 1D biases as F32 for maximum kernel compat & precision.
        use_f16 = f16 and k.endswith(".weight") and v.ndim == 4 and v.shape[0] > 1 and v.shape[1] > 1
        if use_f16:
            w.add_tensor(k, np.ascontiguousarray(v.astype(np.float16)), raw_dtype=QT.F16)
        else:
            w.add_tensor(k, np.ascontiguousarray(v.astype(np.float32)), raw_dtype=QT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"  wrote {dst_path}  ({os.path.getsize(dst_path) / 1e6:.2f} MB)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "model", "manga"))
    ap.add_argument("--out", default=None, help="output dir (default: --src)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--f16", action="store_true",
                    help="store standard 4D conv weights as FP16 (~6 MB)")
    a = ap.parse_args()
    return convert(a.src, a.out or a.src, a.dry_run, f16=a.f16)


if __name__ == "__main__":
    sys.exit(main())
