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
params.  example/python/manga_vt/lama_inpaint.py runs the FourierUnit with the
native 2D real FFT ops (GGML_OP_FFT_R2C / FFT_C2R) when the /8 spatial sides
are 7-smooth (2,3,5,7) and <= 512, and falls back to building those DFT
matrices as fixed device tensors per spatial size otherwise.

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


def _load_tensors_from_gguf(gguf_path):
    from gguf import GGUFReader
    reader = GGUFReader(gguf_path)
    out = {}
    for t in reader.tensors:
        # GGUF stores shape in reversed (ggml) order; numpy array is already C-order PT shape.
        shape = tuple(int(d) for d in reversed(t.shape))
        out[t.name] = np.ascontiguousarray(t.data.view(np.float32).reshape(shape))
    return out


def convert(src_dir, out_dir, dry_run=False, f16_opt=False):
    f32_path = os.path.join(src_dir, DST)
    if f16_opt and os.path.isfile(f32_path):
        out = _load_tensors_from_gguf(f32_path)
        print(f"\n=== lama large (from {f32_path}) ===")
        print(f"  loaded {len(out)} tensors ({sum(v.nbytes for v in out.values()) / 1e6:.1f} MB)")
        if dry_run:
            return 0
    else:
        import onnx
        from onnx import numpy_helper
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

    def write_gguf(path, tensors_dict, dtype_map=None, kind="ffc_resnet_large"):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        w = GGUFWriter(path, arch="lama_large")
        w.add_string("lama.kind", kind)
        w.add_uint32("lama.input_channels", 4)
        w.add_uint32("lama.output_channels", 3)
        w.add_uint32("lama.align", 64)
        for k, v in tensors_dict.items():
            qt = dtype_map[k] if dtype_map is not None else QT.F32
            w.add_tensor(k, v, raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        print(f"  wrote {path}  ({os.path.getsize(path) / 1e6:.2f} MB)")

    if not f16_opt:
        write_gguf(os.path.join(out_dir, DST), out)
        return 0

    # Pre-optimize for zero-overhead GPU load:
    #   1) fold FFC bn_l / bn_g into conv weights & biases
    #   2) merge convl2l (128->128) + convl2g (128->384) -> convl2lg (128->512)
    #   3) flatten 1x1 conv weights to 2D [OC, IC] F16 for direct matmul
    #   4) store remaining 4D conv/conv_t weights as F16; biases stay F32
    opt = {k: v.copy() for k, v in out.items()}
    for i in range(5, 23):
        for ck in ("conv1", "conv2"):
            c = f"model.{i}.{ck}"
            pf = c + ".ffc."
            sl = opt.pop(c + ".bn_l.scale")
            bl = opt.pop(c + ".bn_l.shift")
            opt[pf + "convl2l.weight"] *= sl[:, None, None, None]
            opt[pf + "convg2l.weight"] *= sl[:, None, None, None]
            b_l2l = opt.pop(pf + "convl2l.bias", np.zeros_like(sl))
            b_g2l = opt.pop(pf + "convg2l.bias", np.zeros_like(sl))
            opt[pf + "convl2l.bias"] = (b_l2l + b_g2l) * sl + bl

            sg = opt.pop(c + ".bn_g.scale")
            bg = opt.pop(c + ".bn_g.shift")
            opt[pf + "convl2g.weight"] *= sg[:, None, None, None]
            opt[pf + "convg2g.conv2.weight"] *= sg[:, None, None, None]
            b_l2g = opt.pop(pf + "convl2g.bias", np.zeros_like(sg))
            b_c2 = opt.pop(pf + "convg2g.conv2.bias", np.zeros_like(sg))
            opt[pf + "convl2g.bias"] = (b_l2g + b_c2) * sg + bg

            wl = opt.pop(pf + "convl2l.weight")
            wg = opt.pop(pf + "convl2g.weight")
            opt[pf + "convl2lg.weight"] = np.ascontiguousarray(np.concatenate([wl, wg], axis=0))
            bl_m = opt.pop(pf + "convl2l.bias")
            bg_m = opt.pop(pf + "convl2g.bias")
            opt[pf + "convl2lg.bias"] = np.ascontiguousarray(np.concatenate([bl_m, bg_m], axis=0))

    opt_packed, dtypes = {}, {}
    for k, a in opt.items():
        if k.endswith(".weight") and a.ndim == 4:
            if a.shape[2] == 1 and a.shape[3] == 1:
                a2 = np.ascontiguousarray(a.reshape(a.shape[0], a.shape[1]).astype(np.float16))
            else:
                a2 = np.ascontiguousarray(a.astype(np.float16))
            opt_packed[k] = a2
            dtypes[k] = QT.F16
        else:
            opt_packed[k] = np.ascontiguousarray(a.astype(np.float32))
            dtypes[k] = QT.F32

    write_gguf(os.path.join(out_dir, "lama.f16.gguf"), opt_packed, dtypes, kind="ffc_resnet_large_f16_opt")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "model", "manga"))
    ap.add_argument("--out", default=None, help="output dir (default: --src)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--f16-opt", action="store_true",
                    help="emit pre-folded/merged F16 lama.f16.gguf (~102 MB) for fast cold start")
    a = ap.parse_args()
    return convert(a.src, a.out or a.src, a.dry_run, f16_opt=a.f16_opt)


if __name__ == "__main__":
    sys.exit(main())
