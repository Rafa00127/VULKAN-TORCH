"""PP-OCRv6-Manga text detection (manga_det.onnx -> GGUF).

Structure (small PPLCNetV4 / MetaFormer backbone + 4-level FPN + transposed-conv head):

  stem:   conv3x3 s2 (3->16) -> [ k2 conv (16->8) -> k2 conv (8->16) | maxpool ] concat
          -> conv3x3 s2 -> conv1x1 (1x1)
  13 MetaFormer blocks (same block as ocr_vt/backbone.py), channels
          32 (2 blocks) -> 48 (3) -> 64 (5) -> 160 (3); stride 2 at blocks 3, 6, 11
  neck:   per-stage 1x1 lateral to 64 + residual hard-sigmoid SE (alpha 0.2):
              y = y + y * hs(conv2(relu(conv1(GAP(y)))))
          top-down add (nearest x2) to get p4' p3' p2'
          per scale:  dw5x5 -> 1x1 64->16 -> SE(16->4->16, alpha 0.2, same y+y*hs)
          upsample the 4 scales to stride 4 (x8/x4/x2/x1) and concat -> 64 ch
  head:   conv3x3 64->16 + relu -> ConvTranspose 16->16 (s2) + relu
          -> ConvTranspose 16->1 (s2) -> sigmoid

Input  x: [3, H, W]  (BGR, ImageNet-normalized, both dims /32)
Output   : [1, H, W] probability map (sigmoid), DB-postprocessed into boxes.
"""
import vulkantorch as mt

from ocr_vt import backbone, nn as N

# [kernel, in_ch, out_ch, stride, use_se]; stride is int or (h, w)
BLOCKS = [
    [[3, 32, 32, 1, True], [3, 32, 32, 1, False]],
    [[3, 32, 48, 2, False], [3, 48, 48, 1, True], [3, 48, 48, 1, False]],
    [[3, 48, 64, 2, False], [3, 64, 64, 1, True], [3, 64, 64, 1, False],
     [3, 64, 64, 1, True], [3, 64, 64, 1, False]],
    [[3, 64, 160, 2, False], [3, 160, 160, 1, True], [3, 160, 160, 1, False]],
]


def _bias(w, name):
    """Some neck convs are bias=False in the exporter; return None then."""
    return w[name + ".bias"] if (name + ".bias") in w else None


def _hs02(x):
    """hard-sigmoid with alpha 0.2 — the neck SE activation (backbone SE uses 1/6)."""
    return mt.clamp(mt.scale_bias(x, 0.2, 0.5), 0.0, 1.0)


def _se_add(x, w, p):
    """Residual hard-sigmoid SE (alpha 0.2): y = x + x * hs(fc2(relu(fc1(GAP(x)))))."""
    g = N.global_avg_pool(x)
    g = N.relu(N.conv(g, w[p + ".0.weight"], _bias(w, p + ".0"), p=0))
    g = _hs02(N.conv(g, w[p + ".2.weight"], _bias(w, p + ".2"), p=0))
    return mt.add(x, mt.mul(x, g))


def _lateral(x, w, i):
    name = f"neck.lateral.{i}.conv"
    y = N.conv(x, w[name + ".weight"], _bias(w, name), p=0)
    return _se_add(y, w, f"neck.lateral.{i}.se")


def _scale_block(x, w, i):
    p = f"neck.block.{i}."
    y = N.conv_dw(x, w[p + "dw.weight"], w[p + "dw.bias"], p=2)      # dw 5x5
    y = N.conv(y, w[p + "conv.weight"], _bias(w, p + "conv"), p=0)   # 1x1 64->16
    return _se_add(y, w, p + "se")


def forward(x, w):
    s0, s1, s2, s3 = backbone.forward(x, w, BLOCKS)

    # 1x1 lateral to 64 with residual SE (p5 = stage3 ... p2 = stage0)
    p5 = _lateral(s3, w, 0)
    p4 = _lateral(s2, w, 1)
    p3 = _lateral(s1, w, 2)
    p2 = _lateral(s0, w, 3)

    # top-down FPN (nearest x2)
    td4 = mt.add(p4, mt.upsample(p5, 2, 0))
    td3 = mt.add(p3, mt.upsample(td4, 2, 0))
    td2 = mt.add(p2, mt.upsample(td3, 2, 0))

    # per-scale dw5x5 + 1x1 + SE
    f5 = _scale_block(p5, w, 0)
    f4 = _scale_block(td4, w, 1)
    f3 = _scale_block(td3, w, 2)
    f2 = _scale_block(td2, w, 3)

    # all four scales to stride 4, channel concat (hi-res first? no: p5..p2 order
    # is what the exporter's Concat uses: [x8, x4, x2, x1])
    cat = mt.concat(mt.concat(mt.concat(mt.upsample(f5, 8, 0),
                                        mt.upsample(f4, 4, 0), 0),
                              mt.upsample(f3, 2, 0), 0),
                    f2, 0)

    h = N.relu(N.conv(cat, w["head.conv.weight"], w["head.conv.bias"], p=1))
    up1_w = w["head.up1.weight"]
    h = mt.conv_transpose_2d(up1_w, h, 2)
    h = N.relu(N._cadd(h, w["head.up1.bias"], up1_w.shape[1]))
    up2_w = w["head.up2.weight"]
    h = mt.conv_transpose_2d(up2_w, h, 2)
    h = N._cadd(h, w["head.up2.bias"], up2_w.shape[1])
    return mt.sigmoid(h)
