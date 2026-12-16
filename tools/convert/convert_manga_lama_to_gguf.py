#!/usr/bin/env python
"""Convert LaMa-Large ONNX (lama.onnx) -> GGUF F32.

Source weights: https://huggingface.co/neavo/LaMa-Large-ONNX-FP32
    model.onnx  (204.5 MB, opset 18, MIT; re-export of dreMaz/AnimeMangaInpainting)
ModelScope mirror: https://modelscope.cn/models/neavo7/LaMa-Large-ONNX-FP32
License: MIT (original weights MIT / BallonsTranslator export reference).

The ONNX graph is the classic LaMa "large" FFCResNet generator (in_channels 4 =
[image*(1-mask), mask], out_channels 3 + sigmoid):
  model.0/1   reflect-pad 3, conv 7x7 4->64, relu
  model.2     reflect-pad 1, conv 3x3 s2 64->128, relu            (in : ffc.convl2l)
  model.3     reflect-pad 1, conv 3x3 s2 128->256, relu           (in : ffc.convl2l)
  model.4     reflect-pad 1, conv 3x3 s2 256->128 (local) + 256->384 (global), relu
  model.5-22  18 x FFCResnetBlock (local 128 + global 384 = 512 ch at /8):
                conv1/conv2 = FFC: local 3x3(128->128)+3x3(384->128)->BN->relu,
                global 1x1(384->192)->relu -> FourierUnit(192, 36 per forward)
                       -> +res -> 1x1(192->384) + 3x3(128->384) -> BN -> relu
  model.23-34 concat local||global (512), 3 x ConvTranspose 3x3 s2 (512->256->128->64)
              with fused BN bias + relu, reflect-pad 3, conv 7x7 64->3, sigmoid
The Fourier unit of the ONNX export builds its real DFT matrices from the
input size (sin/cos + matmuls); here the converter only stores the conv/BN
params and example/python/manga_vt/lama_inpaint.py builds those DFT matrices
as fixed device tensors per spatial size.

Names: every Conv / ConvTranspose / BatchNormalization is named from its ONNX
output path, `model.<N>.<submodule path>` (e.g. `model.5.conv1.ffc.convl2l`).
  * Conv / ConvTranspose       -> `<name>.weight` [OC,IC,KH,KW] / [IC,OC,KH,KW],
                                  `<name>.bias`
  * BatchNormalization         -> pre-folded `<name>.scale` (gamma/sqrt(var+eps))
                                  and `<name>.shift` (beta - mean*scale)
  * fu conv_layer              -> its channel layout [real0,imag0,real1,imag1,...]
                                  is permuted to block order [all real | all imag]
                                  to match the vulkantorch forward.

Usage:
    python tools/convert/convert_manga_lama_to_gguf.py --src model/manga
Needs `onnx`, `numpy` and `gguf`.
"""
import argparse
import os
import re
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = "lama.onnx"
DST = "lama.f32.gguf"

# small non-parameter initializers the exporter leaves in the graph
_CONST_PAT = re.compile(
    r"^(/Constant|/Unsqueeze|/generator/model/model\.\d+/.*/Constant_\d+|"
    r"/generator/model/model\.\d+/ffc/.*/Reshape_1_output_0$)")


def semantic_name(out_name):
    m = re.match(r"/generator/model/model\.(\d+)(?:/(.*))?$", out_name)
    if not m:
        raise ValueError(f"unexpected output name {out_name}")
    idx, rest = m.group(1), m.group(2) or ""
    parts = [p for p in rest.split("/") if p]
    if parts and parts[-1].endswith("_output_0"):
        parts = parts[:-1]
    return ".".join([f"model.{idx}"] + parts)


def convert(src_dir, out_dir, dry_run=False):
    m = onnx.load(os.path.join(src_dir, SRC))
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    out, used = {}, set()
    n_conv = n_bn = 0
    for n in g.node:
        if n.op_type in ("Conv", "ConvTranspose"):
            name = semantic_name(n.output[0])
            wn = n.input[1]
            W = init[wn]
            used.add(wn)
            B = None
            if len(n.input) > 2 and n.input[2]:
                bn = n.input[2]
                B = init[bn]
                used.add(bn)
            if "/fu/conv_layer/" in n.output[0]:
                c = W.shape[0]
                perm = np.concatenate([np.arange(0, c, 2), np.arange(1, c, 2)])
                W = W[perm][:, perm]
                B = B[perm]
            out[name + ".weight"] = np.ascontiguousarray(W, dtype=np.float32)
            if B is not None:
                out[name + ".bias"] = np.ascontiguousarray(B, dtype=np.float32)
            n_conv += 1
        elif n.op_type == "BatchNormalization":
            name = semantic_name(n.output[0])
            gamma, beta, mean, var = (init[n.input[i]] for i in range(1, 5))
            eps = 1e-5
            for a in n.attribute:
                if a.name == "epsilon":
                    eps = float(a.f)
            scale = gamma / np.sqrt(var + eps)
            shift = beta - mean * scale
            used.update(n.input[1:5])
            out[name + ".scale"] = np.ascontiguousarray(scale, dtype=np.float32)
            out[name + ".shift"] = np.ascontiguousarray(shift, dtype=np.float32)
            n_bn += 1
        elif n.op_type == "Sigmoid":
            if n.output[0] != "inpainted":
                raise ValueError(f"unexpected Sigmoid output {n.output[0]}")

    leftover = [k for k in init if k not in used]
    # everything the converter does not map must be a small shape/pad/DFL constant
    suspicious = [k for k in leftover if init[k].size > 8]
    nparam = sum(v.size for v in out.values())
    print("\n=== lama large (FFCResNet generator) ===")
    print(f"  conv/convt {n_conv}  bn {n_bn}  ->  tensors {len(out)}  "
          f"params {nparam / 1e6:.2f}M  F32 {sum(v.nbytes for v in out.values()) / 1e6:.1f} MB")
    print(f"  leftover initializers {len(leftover)} (constants)")
    if suspicious:
        print(f"  !! suspicious unused initializers: {suspicious[:8]}")
        return 1
    longest = max(len(k) for k in out)
    print(f"  longest name {longest} chars")
    if dry_run:
        return 0

    from gguf import GGUFWriter, GGMLQuantizationType as QT
    path = os.path.join(out_dir, DST)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    w = GGUFWriter(path, arch="lama_large")
    w.add_string("lama.kind", "ffc_resnet_large")
    w.add_uint32("lama.input_channels", 4)
    w.add_uint32("lama.output_channels", 3)
    w.add_uint32("lama.align", 64)
    for k, v in out.items():
        w.add_tensor(k, v, raw_dtype=QT.F32)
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
