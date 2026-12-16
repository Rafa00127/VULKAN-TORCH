#!/usr/bin/env python
"""Convert SegmentationBubble ONNX (bubble.onnx) -> GGUF F32.

Source weights: https://huggingface.co/neavo/SegmentationBubble-ONNX-FP32
    model.onnx  (11,441,936 bytes, opset 17, Ultralytics 8.3.228 YOLO11n-seg,
                 single class "balloon", imgsz 1600, dynamic H/W)
ModelScope mirror: https://modelscope.cn/models/neavo7/SegmentationBubble-ONNX-FP32
License: CC-BY-NC-4.0 (non-commercial).

The ONNX graph is the complete segmentation forward (backbone C3k2 / C2PSA /
SPPF, FPN-PAN neck, YOLO11 seg head with Proto + 2 DFL convs + box decode).
Its 201 initializers are already the official torch weights, with readable
Ultralytics module-path names (`model.2.cv1.conv.weight`, ...) and the official
[OC, IC, KH, KW] / [IC, OC, KH, KW] layouts that example/python/manga_vt/bubble_seg.py
expects, so the converter just copies every initializer verbatim as F32.
(All BN layers were folded into the convs at export time; no BatchNormalization
nodes remain in the graph.)

Usage:
    python tools/convert/convert_manga_bubble_to_gguf.py --src model/manga
Needs `onnx`, `numpy` and `gguf`.
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = "bubble.onnx"
DST = "bubble.f32.gguf"


def convert(src_dir, out_dir, dry_run=False):
    m = onnx.load(os.path.join(src_dir, SRC))
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    used = set()
    for n in g.node:
        used.update(n.input)
    missing = sorted(k for k in init if k not in used)
    nparam = sum(v.size for v in init.values())
    print("\n=== segmentation bubble ===")
    print(f"  tensors {len(init)}  params {nparam / 1e6:.2f}M  "
          f"F32 {sum(v.nbytes for v in init.values()) / 1e6:.1f} MB")
    if missing:
        print(f"  !! {len(missing)} initializers not consumed by any node: {missing[:8]}")
        return 1
    if any(v.dtype != np.float32 for v in init.values()):
        print("  !! non-f32 initializers found")
        return 1
    longest = max(len(k) for k in init)
    print(f"  longest name {longest} chars")
    for k in init:
        if not k.endswith((".weight", ".bias")):
            print(f"  !! unexpected initializer name {k}")
            return 1
    if dry_run:
        return 0

    from gguf import GGUFWriter, GGMLQuantizationType as QT
    path = os.path.join(out_dir, DST)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    w = GGUFWriter(path, arch="segmentation_bubble")
    w.add_string("bubble.kind", "yolo11n_seg_balloon")
    w.add_uint32("bubble.imgsz", 1600)
    w.add_uint32("bubble.stride", 32)
    w.add_uint32("bubble.num_classes", 1)
    w.add_uint32("bubble.mask_dim", 32)
    for k, v in init.items():
        w.add_tensor(k, np.ascontiguousarray(v), raw_dtype=QT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"  wrote {path}  ({os.path.getsize(path) / 1e6:.2f} MB)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "model", "manga"))
    ap.add_argument("--out", default=None, help="output dir (default: --src)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    return convert(a.src, a.out or a.src, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
