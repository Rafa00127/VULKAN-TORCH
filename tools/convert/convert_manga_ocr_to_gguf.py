#!/usr/bin/env python
"""Convert PP-OCRv6-Manga ONNX (manga_det.onnx / manga_rec.onnx) -> GGUF F32.

Source weights: https://huggingface.co/neavo/PP-OCRv6-Manga
    det/manga_det.onnx   rec/manga_rec.onnx   ppocrv6_dict.txt
(ModelScope mirror: neavo7/PP-OCRv6-Manga; same files.)

These are Paddle2ONNX exports of a small PaddleOCR PP-OCRv6-mobile style model
fine-tuned for manga — a PPLCNetV4 (MetaFormer) backbone with:
  det: 4-level FPN (lateral 1x1 + hard-sigmoid SE alpha 0.2, top-down add), per-scale
       dw5x5 -> 1x1 -> SE(16->4->16), upsample/concat, conv3x3 -> 2x ConvTranspose -> sigmoid
  rec: 2 LightSVTR blocks (hidden 120, 8 heads x 15, FFN 240) + CTC head (19055 classes)

This converter maps the p2o tensor names (conv2d_NNN.w_0 / .b_0 etc.) to the semantic
names that example/python/ocr_vt/{backbone,manga_det,manga_rec}.py read:
  * the backbone keeps the PaddleX-style names ocr_vt/backbone.py already uses;
  * rec's 3 BatchNorms (conv_block.0/1/2, hidden=120, eps 1e-5) are folded into their
    convs (exact in f32);
  * ONNX MatMul weights ([in, out]) are transposed to the library's linear layout
    (PT [out, in]); conv weights stay [OC, IC, KH, KW] (ONNX/Paddle convention);
  * everything is written as F32 GGUF (arch "ppocrv6_manga"), same writer the other
    OCR converter uses.

Usage:
    python tools/convert/convert_manga_ocr_to_gguf.py \
        --src model/manga --out model/manga
Needs `onnx`, `numpy` and `gguf` (pip install onnx; gguf ships with the llama.cpp
python package this repo already uses for the other converters).
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DET_SRC, REC_SRC = "manga_det.onnx", "manga_rec.onnx"
DET_DST, REC_DST = "manga_det.f32.gguf", "manga_rec.f32.gguf"

# ---------------------------------------------------------------------------
# semantic name tables (keyed by the p2o conv id: conv2d_<N> / conv2d_transpose_<N>)
# ---------------------------------------------------------------------------

STEM_DET = ["conv2d_108", "conv2d_109", "conv2d_110", "conv2d_111", "conv2d_112"]
STEM_REC = ["conv2d_242", "conv2d_243", "conv2d_244", "conv2d_245", "conv2d_246"]
STEM_NAMES = ["stem1", "stem2a", "stem2b", "stem3", "stem4"]

# (stage, block, rep, se, {dw, se0, se1, c1, c2})
DET_BLOCKS = [
    (0, 0, True, True, dict(dw="conv2d_114", se0="conv2d_7", se1="conv2d_8",
                            c1="conv2d_115", c2="conv2d_116")),
    (0, 1, True, False, dict(dw="conv2d_118", c1="conv2d_119", c2="conv2d_120")),
    (1, 0, False, False, dict(dw="conv2d_121", c1="conv2d_122", c2="conv2d_123")),
    (1, 1, True, True, dict(dw="conv2d_125", se0="conv2d_20", se1="conv2d_21",
                            c1="conv2d_126", c2="conv2d_127")),
    (1, 2, True, False, dict(dw="conv2d_129", c1="conv2d_130", c2="conv2d_131")),
    (2, 0, False, False, dict(dw="conv2d_132", c1="conv2d_133", c2="conv2d_134")),
    (2, 1, True, True, dict(dw="conv2d_136", se0="conv2d_33", se1="conv2d_34",
                            c1="conv2d_137", c2="conv2d_138")),
    (2, 2, True, False, dict(dw="conv2d_140", c1="conv2d_141", c2="conv2d_142")),
    (2, 3, True, True, dict(dw="conv2d_144", se0="conv2d_43", se1="conv2d_44",
                            c1="conv2d_145", c2="conv2d_146")),
    (2, 4, True, False, dict(dw="conv2d_148", c1="conv2d_149", c2="conv2d_150")),
    (3, 0, False, False, dict(dw="conv2d_151", c1="conv2d_152", c2="conv2d_153")),
    (3, 1, True, True, dict(dw="conv2d_155", se0="conv2d_56", se1="conv2d_57",
                            c1="conv2d_156", c2="conv2d_157")),
    (3, 2, True, False, dict(dw="conv2d_159", c1="conv2d_160", c2="conv2d_161")),
]

REC_BLOCKS = [
    (0, 0, True, True, dict(dw="conv2d_248", se0="conv2d_181", se1="conv2d_182",
                            c1="conv2d_249", c2="conv2d_250")),
    (0, 1, True, False, dict(dw="conv2d_252", c1="conv2d_253", c2="conv2d_254")),
    (0, 2, True, False, dict(dw="conv2d_256", c1="conv2d_257", c2="conv2d_258")),
    (1, 0, False, False, dict(dw="conv2d_259", c1="conv2d_260", c2="conv2d_261")),
    (1, 1, True, True, dict(dw="conv2d_263", se0="conv2d_198", se1="conv2d_199",
                            c1="conv2d_264", c2="conv2d_265")),
    (1, 2, True, False, dict(dw="conv2d_267", c1="conv2d_268", c2="conv2d_269")),
    (1, 3, True, True, dict(dw="conv2d_271", se0="conv2d_208", se1="conv2d_209",
                            c1="conv2d_272", c2="conv2d_273")),
    (1, 4, True, False, dict(dw="conv2d_275", c1="conv2d_276", c2="conv2d_277")),
    (1, 5, True, True, dict(dw="conv2d_279", se0="conv2d_218", se1="conv2d_219",
                            c1="conv2d_280", c2="conv2d_281")),
    (1, 6, True, False, dict(dw="conv2d_283", c1="conv2d_284", c2="conv2d_285")),
    (2, 0, False, False, dict(dw="conv2d_286", c1="conv2d_287", c2="conv2d_288")),
    (2, 1, True, True, dict(dw="conv2d_290", se0="conv2d_231", se1="conv2d_232",
                            c1="conv2d_291", c2="conv2d_292")),
    (2, 2, True, False, dict(dw="conv2d_294", c1="conv2d_295", c2="conv2d_296")),
]

# det neck + head: semantic prefix -> p2o conv id (weight `w_0`, bias `b_0`)
DET_EXTRA = {
    # stage3 (160) -> 64
    "neck.lateral.0.conv": "conv2d_91",
    "neck.lateral.0.se.0": "conv2d_92",
    "neck.lateral.0.se.2": "conv2d_93",
    # stage2 (64) -> 64
    "neck.lateral.1.conv": "conv2d_82",
    "neck.lateral.1.se.0": "conv2d_83",
    "neck.lateral.1.se.2": "conv2d_84",
    # stage1 (48) -> 64
    "neck.lateral.2.conv": "conv2d_73",
    "neck.lateral.2.se.0": "conv2d_74",
    "neck.lateral.2.se.2": "conv2d_75",
    # stage0 (32) -> 64
    "neck.lateral.3.conv": "conv2d_64",
    "neck.lateral.3.se.0": "conv2d_65",
    "neck.lateral.3.se.2": "conv2d_66",
    # per-scale dw5x5 -> 1x1 64->16 -> SE(16->4->16)
    "neck.block.0.dw": "conv2d_165",
    "neck.block.0.conv": "conv2d_97",
    "neck.block.0.se.0": "conv2d_98",
    "neck.block.0.se.2": "conv2d_99",
    "neck.block.1.dw": "conv2d_164",
    "neck.block.1.conv": "conv2d_88",
    "neck.block.1.se.0": "conv2d_89",
    "neck.block.1.se.2": "conv2d_90",
    "neck.block.2.dw": "conv2d_163",
    "neck.block.2.conv": "conv2d_79",
    "neck.block.2.se.0": "conv2d_80",
    "neck.block.2.se.2": "conv2d_81",
    "neck.block.3.dw": "conv2d_162",
    "neck.block.3.conv": "conv2d_70",
    "neck.block.3.se.0": "conv2d_71",
    "neck.block.3.se.2": "conv2d_72",
    # head
    "head.conv": "conv2d_166",
    "head.up1": "conv2d_transpose_16",
    "head.up2": "conv2d_transpose_1",
}

# rec head: semantic prefix -> (conv id, BatchNorm id or None)
REC_CONV = {
    "head.conv_block.0": ("conv2d_241", "batch_norm2d_123"),
    "head.conv_block.1": ("conv2d_239", "batch_norm2d_121"),
    "head.conv_block.2": ("conv2d_240", "batch_norm2d_122"),
}
# semantic prefix -> ONNX MatMul id (weight [in,out] -> transposed to [out,in])
REC_LINEAR = {
    "head.svtr.0.qkv": "linear_0",
    "head.svtr.0.proj": "linear_1",
    "head.svtr.0.fc1": "linear_2",
    "head.svtr.0.fc2": "linear_3",
    "head.svtr.1.qkv": "linear_4",
    "head.svtr.1.proj": "linear_5",
    "head.svtr.1.fc1": "linear_6",
    "head.svtr.1.fc2": "linear_7",
    "head.head": "linear_8",
}
REC_NORM = {
    "head.svtr.0.ln1": "layer_norm_0",
    "head.svtr.0.ln2": "layer_norm_1",
    "head.svtr.1.ln1": "layer_norm_2",
    "head.svtr.1.ln2": "layer_norm_3",
    "head.norm": "layer_norm_4",
}


class Src:
    """ONNX initializers + BatchNorm eps lookup."""
    def __init__(self, path):
        m = onnx.load(path)
        self.init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
        self.bn_eps = {}
        for n in m.graph.node:
            if n.op_type == "BatchNormalization":
                eps = 1e-5
                for a in n.attribute:
                    if a.name == "epsilon":
                        eps = float(a.f)
                # X, scale, B, mean, var
                scale = n.input[1]
                bn_id = scale.rsplit(".", 1)[0]
                self.bn_eps[bn_id] = eps
        self.used = set()

    def w(self, name):
        if name not in self.init:
            raise KeyError(f"missing initializer {name}")
        self.used.add(name)
        return self.init[name].astype(np.float64)

    def conv(self, name):
        """conv2d_<N> -> (weight [OC,IC,KH,KW], bias [OC] or None; some neck convs
        are bias=False in the exporter)."""
        b = self.w(name + ".b_0") if name + ".b_0" in self.init else None
        return self.w(name + ".w_0"), b


def put_conv(out, src, out_name, conv_id):
    w, b = src.conv(conv_id)
    out[out_name + ".weight"] = np.ascontiguousarray(w.astype(np.float32))
    if b is not None:
        out[out_name + ".bias"] = np.ascontiguousarray(b.astype(np.float32))


def put_conv_bn(out, src, out_name, conv_id, bn_id):
    """Fold a BatchNorm (scale/B/mean/var + eps) into the preceding conv.

    conv has no bias in the exporter; BN(x) = gamma*(x-mean)/sqrt(var+eps) + beta."""
    w = src.w(conv_id + ".w_0")
    gamma = src.w(bn_id + ".w_0")     # scale
    beta = src.w(bn_id + ".b_0")      # B
    mean = src.w(bn_id + ".w_1")      # input_mean
    var = src.w(bn_id + ".w_2")       # input_var
    eps = src.bn_eps.get(bn_id, 1e-5)
    scale = gamma / np.sqrt(var + eps)
    if w.ndim == 4:
        wf = w * scale.reshape(-1, 1, 1, 1)
    else:
        wf = w * scale
    bias = beta - mean * scale
    out[out_name + ".weight"] = np.ascontiguousarray(wf.astype(np.float32))
    out[out_name + ".bias"] = np.ascontiguousarray(bias.astype(np.float32))


def put_linear(out, src, out_name, matmul_id):
    w = src.w(matmul_id + ".w_0")      # ONNX [in, out]
    b = src.w(matmul_id + ".b_0")
    out[out_name + ".weight"] = np.ascontiguousarray(w.T.astype(np.float32))
    out[out_name + ".bias"] = np.ascontiguousarray(b.astype(np.float32))


def put_norm(out, src, out_name, ln_id):
    out[out_name + ".weight"] = np.ascontiguousarray(src.w(ln_id + ".w_0").astype(np.float32))
    out[out_name + ".bias"] = np.ascontiguousarray(src.w(ln_id + ".b_0").astype(np.float32))


def add_backbone(out, src, stem, blocks):
    for name, cid in zip(STEM_NAMES, stem):
        put_conv(out, src, f"model.backbone.encoder.convolution.{name}.convolution", cid)
    for stage, block, rep, se, ids in blocks:
        p = f"model.backbone.encoder.blocks.{stage}.blocks.{block}."
        put_conv(out, src, p + ("token_conv" if rep else "token_conv.convolution"), ids["dw"])
        if se:
            put_conv(out, src, p + "token_squeeze_excitation.convolutions.0", ids["se0"])
            put_conv(out, src, p + "token_squeeze_excitation.convolutions.2", ids["se1"])
        put_conv(out, src, p + "channel_conv1.convolution", ids["c1"])
        put_conv(out, src, p + "channel_conv2.convolution", ids["c2"])


def convert_det(src_dir, out_dir, dry_run=False):
    src = Src(os.path.join(src_dir, DET_SRC))
    out = {}
    add_backbone(out, src, STEM_DET, DET_BLOCKS)
    for name, cid in DET_EXTRA.items():
        put_conv(out, src, name, cid)
    return write_gguf("det", out, src, os.path.join(out_dir, DET_DST), dry_run)


def convert_rec(src_dir, out_dir, dry_run=False):
    src = Src(os.path.join(src_dir, REC_SRC))
    out = {}
    add_backbone(out, src, STEM_REC, REC_BLOCKS)
    for name, (cid, bid) in REC_CONV.items():
        if bid is None:
            put_conv(out, src, name, cid)
        else:
            put_conv_bn(out, src, name, cid, bid)
    for name, mid in REC_LINEAR.items():
        put_linear(out, src, name, mid)
    for name, nid in REC_NORM.items():
        put_norm(out, src, name, nid)
    return write_gguf("rec", out, src, os.path.join(out_dir, REC_DST), dry_run)


def write_gguf(kind, out, src, path, dry_run):
    # p2o emits its shape/scalar constants as initializers too; only real tensors matter
    unused = sorted(n for n in (set(src.init) - src.used)
                    if not (n.startswith("helper.") or n.startswith("p2o.pd_op.full")))
    nparam = sum(v.size for v in out.values())
    print(f"\n=== manga {kind} ===")
    print(f"  tensors {len(out)}  params {nparam/1e6:.2f}M  F32 {sum(v.nbytes for v in out.values())/1e6:.1f} MB")
    if unused:
        print(f"  !! {len(unused)} ONNX weight initializers not mapped (first 8): {unused[:8]}")
        return 1
    longest = max(len(k) for k in out)
    print(f"  longest name {longest} chars")
    if dry_run:
        return 0

    from gguf import GGUFWriter, GGMLQuantizationType as QT
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    w = GGUFWriter(path, arch="ppocrv6_manga")
    w.add_string("manga_ocr.kind", kind)
    for k, v in out.items():
        w.add_tensor(k, np.ascontiguousarray(v), raw_dtype=QT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"  wrote {path}  ({os.path.getsize(path)/1e6:.2f} MB)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "model", "manga"))
    ap.add_argument("--out", default=None, help="output dir (default: --src)")
    ap.add_argument("--which", default="both", choices=["det", "rec", "both"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out_dir = a.out or a.src
    rc = 0
    if a.which in ("det", "both"):
        rc |= convert_det(a.src, out_dir, a.dry_run)
    if a.which in ("rec", "both"):
        rc |= convert_rec(a.src, out_dir, a.dry_run)
    return rc


if __name__ == "__main__":
    sys.exit(main())
