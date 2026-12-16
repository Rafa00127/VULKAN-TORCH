"""PP-OCRv6-Manga recognition (manga_rec.onnx -> GGUF).

Backbone: PPLCNetV4 (the same MetaFormer block as ocr_vt/backbone.py), channels
    96 (3 blocks) -> 192 (7) -> 384 (3); H downsampled x2 at blocks 4 and 11
    (stride (2, 1) — width is never pooled inside the backbone).
Head (EncoderWithLightSVTR-like, hidden 120):
  avgpool (k 3x2, s 3x2)            [384, H/4, W/4] -> [384, 1, W/8]
  conv1x1 384->120 + BN + swish     -> residual branch (res)
  conv1x1 384->120 + BN + swish -> dw conv 1x7 (pad 3) + BN + swish -> add  -> seq
  seq: [C,1,T] -> [T, C];  2 x SVTR block:
      LN(1e-5) -> qkv linear (120->360, layout [3][8][15]) -> 8-head attention
        (head_dim 15) -> proj linear (120->120) -> residual
      LN(1e-5) -> fc1 (120->240) -> swish -> fc2 (240->120) -> residual
  final LN(1e-6) -> + res -> linear head (120->19055) -> softmax
(BNs are folded into the conv weights/biases by the converter.)

Input  x: [3, 48, W]  (BGR, (px/255-0.5)/0.5), W arbitrary (dynamic width)
Output   : softmax logits [T, 19055] (T = W/8); ``forward_ids`` returns CTC
           argmax ids [T] straight from the GPU.
"""
import vulkantorch as mt

from ocr_vt import backbone, nn as N

HIDDEN, NHEAD, DEPTH = 120, 8, 2
HEAD_DIM = HIDDEN // NHEAD       # 15
EPS_LN = 1e-5                    # the 4 block LayerNorms
EPS_OUT = 1e-6                   # the final LayerNorm

BLOCKS = [
    [[3, 96, 96, 1, True], [3, 96, 96, 1, False], [3, 96, 96, 1, False]],
    [[3, 96, 192, (2, 1), False], [3, 192, 192, 1, True], [3, 192, 192, 1, False],
     [3, 192, 192, 1, True], [3, 192, 192, 1, False], [3, 192, 192, 1, True],
     [3, 192, 192, 1, False]],
    [[3, 192, 384, (2, 1), False], [3, 384, 384, 1, True], [3, 384, 384, 1, False]],
]


def _svtr_block(x, w, p):
    r = x
    ln1 = N.layernorm_affine(x, w[p + "ln1.weight"], w[p + "ln1.bias"], EPS_LN)
    qkv = N.linear_bias(ln1, w[p + "qkv.weight"], w[p + "qkv.bias"])
    T = qkv.shape[0]
    nb1 = 3 * HIDDEN * 4
    q = mt.view_2d(qkv, HIDDEN, T, nb1, 0)
    k = mt.view_2d(qkv, HIDDEN, T, nb1, HIDDEN * 4)
    v = mt.view_2d(qkv, HIDDEN, T, nb1, 2 * HIDDEN * 4)
    scale = HEAD_DIM ** -0.5
    heads = None
    for h in range(NHEAD):
        off = h * HEAD_DIM * 4
        # nb1 = the parent's row stride (the full 3*HIDDEN row), NOT HEAD_DIM*4
        qh = mt.contiguous(mt.view_2d(q, HEAD_DIM, T, 3 * HIDDEN * 4, off))
        kh = mt.contiguous(mt.view_2d(k, HEAD_DIM, T, 3 * HIDDEN * 4, off))
        vh = mt.contiguous(mt.view_2d(v, HEAD_DIM, T, 3 * HIDDEN * 4, off))
        s = mt.soft_max(mt.scale(mt.matmul(qh, mt.transpose(kh)), scale))   # [T,T]
        oh = mt.matmul(s, vh)                                               # [T,HEAD_DIM]
        heads = oh if heads is None else mt.concat(heads, oh, 1)
    o = N.linear_bias(heads, w[p + "proj.weight"], w[p + "proj.bias"])
    x = mt.add(r, o)

    r = x
    ln2 = N.layernorm_affine(x, w[p + "ln2.weight"], w[p + "ln2.bias"], EPS_LN)
    y = N.silu(N.linear_bias(ln2, w[p + "fc1.weight"], w[p + "fc1.bias"]))
    y = N.linear_bias(y, w[p + "fc2.weight"], w[p + "fc2.bias"])
    return mt.add(r, y)


def _logits(x, w):
    stages = backbone.forward(x, w, BLOCKS)
    h = N.avgpool2d(stages[-1], 3, 2, 3, 2)                    # [384, 1, W/8]
    res = N.silu(N.conv(h, w["head.conv_block.0.weight"], w["head.conv_block.0.bias"], p=0))
    t = N.silu(N.conv(h, w["head.conv_block.1.weight"], w["head.conv_block.1.bias"], p=0))
    t = mt.add(t, N.silu(N.conv_dw(t, w["head.conv_block.2.weight"],
                                   w["head.conv_block.2.bias"], p=0, pw=3)))

    C, _, W2 = t.shape
    seq = mt.contiguous(mt.transpose(mt.reshape(t, [C, W2])))  # [W2, 120]
    for d in range(DEPTH):
        seq = _svtr_block(seq, w, f"head.svtr.{d}.")
    seq = N.layernorm_affine(seq, w["head.norm.weight"], w["head.norm.bias"], EPS_OUT)
    r_seq = mt.transpose(mt.reshape(res, [C, W2]))             # [W2, 120]
    seq = mt.add(seq, r_seq)
    return N.linear_bias(seq, w["head.head.weight"], w["head.head.bias"])   # [W2, 19055]


def forward(x, w):
    return mt.soft_max(_logits(x, w))


def forward_ids(x, w):
    """CTC argmax ids [T] (I32) straight from the logits (softmax is monotonic)."""
    return mt.argmax(_logits(x, w))
