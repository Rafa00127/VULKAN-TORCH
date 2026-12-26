"""Bubble segmentation on vulkantorch: SegmentationBubble (YOLO11n-seg, 1 class).

Weights: `model/manga/bubble.f32.gguf` (converted by
tools/convert/convert_manga_bubble_to_gguf.py from neavo/SegmentationBubble-ONNX-FP32,
CC-BY-NC-4.0).  Architecture follows the ONNX graph (Ultralytics 8.3 YOLO11n-seg):

  model.0/1      3x3 s2 conv (16 -> 32)
  model.2        C3k2 (32 -> 64), 1 bottleneck                 /4
  model.3        conv s2 (64 -> 64)
  model.4        C3k2 (64 -> 128), 1 bottleneck                /8
  model.5        conv s2 (128 -> 128)
  model.6        C3k2 (128 -> 128), 1 C3k (2 bottlenecks)      /16
  model.7        conv s2 (128 -> 256)
  model.8        C3k2 (256 -> 256), 1 C3k (2 bottlenecks)      /32
  model.9        SPPF (3 x maxpool 5x5 s1) 256 -> 128 -> 256
  model.10       C2PSA: 2-head attention (q 32 / k 32 / v 64 per head,
                 dw 3x3 positional encoding on v) + FFN, 256 ch
  model.11-16    FPN: upsample(P5) || P4 -> C3k2 -> upsample || P3 -> C3k2   (64 ch /8)
  model.17-19    PAN: conv s2 -> || n4 -> C3k2                                (128 /16)
  model.20-22    PAN: conv s2 -> || P5 -> C3k2                                (256 /32)
  model.23 proto: p3 -> 3x3 -> ConvTranspose x2 -> 3x3 -> 1x1 -> SiLU         (32 /4)
  model.23 head i=0..2 (stride 8/16/32):
      box  : 3x3 -> 3x3 -> 1x1 (64 ch raw DFL logits)
      cls  : dw3x3 -> 1x1 -> dw3x3 -> 1x1 -> 1x1 (1 ch logit)
      coefs: 3x3 -> 3x3 -> 1x1 (32 ch mask coefficients)

The ONNX box decode (DFL softmax over 16 bins, dist2bbox, * stride) is done in
numpy after reading the raw head tensors, producing the same `output0`
[1, 37, N] = cx, cy, w, h, score, 32 coefs that the ONNX model emits; the mask
assembly follows Ultralytics retina_masks exactly like the LinguaGacha worker:

    seg = BubbleSeg()                  # or BubbleSeg(rt=..., device=...)
    items = seg.segment(bgr)           # [{box: [x0,y0,x1,y1], score, mask: HxW uint8 0/255}]
"""
import math
import os

import cv2
import numpy as np

import vulkantorch as mt

from ocr_vt import nn as N, weights

from . import _paths

IMG_SIZE = 1600          # letterbox long side
MODEL_STRIDE = 32
CONF = 0.25
IOU = 0.7
MAX_DET = 300
MAX_NMS = 30000
NUM_MASK = 32
NMS_MIN_BOX_CROP = 50    # Ultralytics retina_masks: box-crop masks when < 50 instances

# ---------------------------------------------------------------------------
# network (weights keep their ONNX / Ultralytics names)
# ---------------------------------------------------------------------------


def _silu_conv(x, w, name, p=1, s=1):
    return N.silu(N.conv(x, w[name + ".weight"], w[name + ".bias"], sh=s, sw=s, p=p))


def _dw_silu(x, w, name, p=1, s=1):
    return N.silu(N.conv_dw(x, w[name + ".weight"], w[name + ".bias"], sh=s, sw=s, p=p))


def _split2(x):
    """Split [2c, H, W] into two contiguous [c, H, W] channel halves."""
    c, h, w = x.shape
    half = c // 2
    nb1, nb2 = w * 4, w * h * 4
    a = mt.contiguous(mt.view_3d(x, w, h, half, nb1, nb2, 0))
    b = mt.contiguous(mt.view_3d(x, w, h, half, nb1, nb2, half * nb2))
    return a, b


def _bottleneck(x, w, p):
    """Ultralytics Bottleneck (e=0.5): 3x3 -> 3x3 + identity."""
    y = _silu_conv(x, w, p + "cv1.conv")
    y = _silu_conv(y, w, p + "cv2.conv")
    return mt.add(x, y)


def _c3k(x, w, p, n=2):
    """Ultralytics C3k: cv1 1x1 -> c_ ; n bottlenecks; cv2 1x1 (identity path);
    cv3 1x1 on concat([m(cv1(x)), cv2(x)])."""
    a = _silu_conv(x, w, p + "cv1.conv", p=0)
    y = a
    for i in range(n):
        y = _bottleneck(y, w, f"{p}m.{i}.")
    b = _silu_conv(x, w, p + "cv2.conv", p=0)
    z = mt.concat(mt.contiguous(y), mt.contiguous(b), 0)
    return _silu_conv(z, w, p + "cv3.conv", p=0)


def _c3k2(x, w, p, kind="bottleneck", n=1):
    """Ultralytics C2f wrapper: split(cv1(x)) -> [a, b, m0(b), ...] -> cv2."""
    a, b = _split2(_silu_conv(x, w, p + "cv1.conv", p=0))
    parts = [a, b]
    y = b
    for i in range(n):
        y = (_c3k if kind == "c3k" else _bottleneck)(y, w, f"{p}m.{i}.")
        parts.append(y)
    z = parts[0]
    for t in parts[1:]:
        z = mt.concat(z, mt.contiguous(t), 0)
    return _silu_conv(z, w, p + "cv2.conv", p=0)


def _sppf(x, w, p):
    c = _silu_conv(x, w, p + "cv1.conv", p=0)
    m1 = mt.pool_2d(c, 0, 5, 5, 1, 1, 2.0, 2.0)
    m2 = mt.pool_2d(m1, 0, 5, 5, 1, 1, 2.0, 2.0)
    m3 = mt.pool_2d(m2, 0, 5, 5, 1, 1, 2.0, 2.0)
    z = mt.concat(mt.concat(mt.concat(c, m1, 0), m2, 0), m3, 0)
    return _silu_conv(z, w, p + "cv2.conv", p=0)


def _psa(x, w, p):
    """PSABlock: multi-head self-attention (2 heads, key 32, value 64) with a
    depthwise 3x3 positional encoding on v, + FFN.  p = 'model.10.m.0.'"""
    c, h, wd = x.shape
    nt = h * wd
    pa = p + "attn."
    qkv = N.conv(x, w[pa + "qkv.conv.weight"], w[pa + "qkv.conv.bias"], p=0)  # [256,H,W]
    qkv2 = mt.reshape(qkv, [2 * c, nt])
    nb1 = nt * 4

    def chan(c0, c1):
        return mt.contiguous(mt.view_2d(qkv2, nt, c1 - c0, nb1, c0 * nb1))

    scale = 32 ** -0.5
    outs, vs = [], []
    for head in range(2):
        base = head * 128
        q = chan(base, base + 32)
        k = chan(base + 32, base + 64)
        v = chan(base + 64, base + 128)
        attn = mt.soft_max(mt.scale(mt.matmul(mt.transpose(q), k), scale))  # [NT, NT]
        outs.append(mt.matmul(v, mt.transpose(attn)))                         # [64, NT]
        vs.append(v)
    o = mt.reshape(mt.concat(outs[0], outs[1], 0), [c, h, wd])
    v = mt.reshape(mt.concat(vs[0], vs[1], 0), [c, h, wd])
    pe = N.conv_dw(v, w[pa + "pe.conv.weight"], w[pa + "pe.conv.bias"], p=1)
    y = mt.add(o, pe)
    y = N.conv(y, w[pa + "proj.conv.weight"], w[pa + "proj.conv.bias"], p=0)
    y = mt.add(x, y)
    f = _silu_conv(y, w, p + "ffn.0.conv", p=0)
    f = N.conv(f, w[p + "ffn.1.conv.weight"], w[p + "ffn.1.conv.bias"], p=0)
    return mt.add(y, f)


def _c2psa(x, w, p):
    a, b = _split2(_silu_conv(x, w, p + "cv1.conv", p=0))
    z = _psa(b, w, p + "m.0.")
    return _silu_conv(mt.concat(a, mt.contiguous(z), 0), w, p + "cv2.conv", p=0)


def _head_scale(x, w, i):
    """One YOLO11 seg scale head -> (box [64,H,W], cls [1,H,W], coef [32,H,W])."""
    p = "model.23."
    box = _silu_conv(x, w, p + f"cv2.{i}.0.conv")
    box = _silu_conv(box, w, p + f"cv2.{i}.1.conv")
    box = N.conv(box, w[p + f"cv2.{i}.2.weight"], w[p + f"cv2.{i}.2.bias"], p=0)

    cls = _dw_silu(x, w, p + f"cv3.{i}.0.0.conv")
    cls = _silu_conv(cls, w, p + f"cv3.{i}.0.1.conv", p=0)
    cls = _dw_silu(cls, w, p + f"cv3.{i}.1.0.conv")
    cls = _silu_conv(cls, w, p + f"cv3.{i}.1.1.conv", p=0)
    # 1x1 conv 64 -> 1: the weight is [1,64,1,1], whose leading 1 collapses in
    # Tensor.shape, so go straight to conv2d_direct (the op reads the raw ggml dims).
    cls = mt.conv2d_direct(w[p + f"cv3.{i}.2.weight"], cls, 1, 1, 0, 0, 1, 1)
    cls = mt.add(cls, mt.reshape(w[p + f"cv3.{i}.2.bias"], [1, 1, 1]))

    coef = _silu_conv(x, w, p + f"cv4.{i}.0.conv")
    coef = _silu_conv(coef, w, p + f"cv4.{i}.1.conv")
    coef = N.conv(coef, w[p + f"cv4.{i}.2.weight"], w[p + f"cv4.{i}.2.bias"], p=0)
    return box, cls, coef


def forward(x, w):
    """x: [3, H, W] RGB /255 (both dims /32).  Returns the 10 raw head tensors:
    (box0, cls0, coef0, box1, cls1, coef1, box2, cls2, coef2, proto)."""
    p = "model."
    x = _silu_conv(x, w, p + "0.conv", s=2)
    x = _silu_conv(x, w, p + "1.conv", s=2)
    p2 = _c3k2(x, w, p + "2.", "bottleneck", 1)          # 64  @ /4
    x = _silu_conv(p2, w, p + "3.conv", s=2)
    p3a = _c3k2(x, w, p + "4.", "bottleneck", 1)         # 128 @ /8
    x = _silu_conv(p3a, w, p + "5.conv", s=2)
    p4a = _c3k2(x, w, p + "6.", "c3k", 1)                # 128 @ /16
    x = _silu_conv(p4a, w, p + "7.conv", s=2)
    x = _c3k2(x, w, p + "8.", "c3k", 1)                  # 256 @ /32
    x = _sppf(x, w, p + "9.")
    p5 = _c2psa(x, w, p + "10.")

    # FPN (top-down) then PAN (bottom-up)
    x = mt.concat(mt.upsample(p5, 2, 0), p4a, 0)
    n4 = _c3k2(x, w, p + "13.", "bottleneck", 1)         # 128 @ /16
    x = mt.concat(mt.upsample(n4, 2, 0), p3a, 0)
    p3 = _c3k2(x, w, p + "16.", "bottleneck", 1)         # 64  @ /8
    x = mt.concat(_silu_conv(p3, w, p + "17.conv", s=2), n4, 0)
    p4 = _c3k2(x, w, p + "19.", "bottleneck", 1)         # 128 @ /16
    x = mt.concat(_silu_conv(p4, w, p + "20.conv", s=2), p5, 0)
    p5n = _c3k2(x, w, p + "22.", "c3k", 1)               # 256 @ /32

    # proto mask head from P3 (64 @ /8 -> ConvTranspose x2 -> 32 @ /4)
    hp = p + "23.proto."
    h = _silu_conv(p3, w, hp + "cv1.conv")
    up_w = w[hp + "upsample.weight"]
    h = mt.conv_transpose_2d(up_w, h, 2)
    h = N._cadd(h, w[hp + "upsample.bias"], up_w.shape[1])
    h = _silu_conv(h, w, hp + "cv2.conv")
    h = _silu_conv(h, w, hp + "cv3.conv", p=0)
    proto = h

    box0, cls0, coef0 = _head_scale(p3, w, 0)
    box1, cls1, coef1 = _head_scale(p4, w, 1)
    box2, cls2, coef2 = _head_scale(p5n, w, 2)
    return box0, cls0, coef0, box1, cls1, coef1, box2, cls2, coef2, proto


# ---------------------------------------------------------------------------
# preprocessing / postprocessing (Ultralytics letterbox + retina_masks)
# ---------------------------------------------------------------------------


def letterbox_input(bgr):
    """BGR uint8 -> [1, 3, H, W] float32 RGB /255, long side 1600, padded with 114
    to a multiple of 32 (the same letterbox the ONNX export was trained with)."""
    h, w = bgr.shape[:2]
    gain = IMG_SIZE / max(h, w)
    rh, rw = round(h * gain), round(w * gain)
    ph, pw = (IMG_SIZE - rh) % MODEL_STRIDE, (IMG_SIZE - rw) % MODEL_STRIDE
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized,
        round(ph / 2 - 0.1), round(ph / 2 + 0.1),
        round(pw / 2 - 0.1), round(pw / 2 + 0.1),
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    arr = np.ascontiguousarray(
        padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr)


def _decode_scale(stride, box_raw, cls_raw, coef_raw, dfl_bins, logit_thres=None):
    """Raw head tensors of one scale -> [M, 37] = cx, cy, w, h, score, 32 coefs
    (letterbox pixel coordinates), matching the ONNX model's output0 layout.
    When ``logit_thres`` is set, only anchors above threshold are decoded."""
    _, h, w = box_raw.shape
    n = h * w
    cls = np.asarray(cls_raw, np.float32).reshape(n)
    if logit_thres is not None:
        sel = np.flatnonzero(cls > logit_thres)
        if sel.size == 0:
            return np.empty((0, 5 + NUM_MASK), np.float32)
        b = np.asarray(box_raw, np.float32).reshape(4, 16, n)[:, :, sel]
        cls = cls[sel]
        coefs = np.asarray(coef_raw, np.float32).reshape(NUM_MASK, n)[:, sel].T
        ax = (sel % w).astype(np.float32) + 0.5
        ay = (sel // w).astype(np.float32) + 0.5
    else:
        b = np.asarray(box_raw, np.float32).reshape(4, 16, n)
        coefs = np.asarray(coef_raw, np.float32).reshape(NUM_MASK, n).T
        ax = np.tile(np.arange(w, dtype=np.float32) + 0.5, h)
        ay = np.repeat(np.arange(h, dtype=np.float32) + 0.5, w)
    b = b - b.max(axis=1, keepdims=True)
    e = np.exp(b)
    p = e / e.sum(axis=1, keepdims=True)
    d = (p * dfl_bins[None, :, None]).sum(axis=1)              # left, top, right, bottom
    x1 = (ax - d[0]) * stride
    y1 = (ay - d[1]) * stride
    x2 = (ax + d[2]) * stride
    y2 = (ay + d[3]) * stride
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    bw, bh = x2 - x1, y2 - y1
    cls = np.clip(cls, -60.0, 60.0)
    score = 1.0 / (1.0 + np.exp(-cls))                          # score = sigmoid(logit)
    return np.concatenate(
        [cx[:, None], cy[:, None], bw[:, None], bh[:, None], score[:, None], coefs], axis=1)


def _nms(boxes, scores, iou_thres, max_det):
    """Greedy class-agnostic NMS on xyxy boxes; returns kept indices (desc score)."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        order = order[1:]
        if not order.size:
            break
        inter = np.maximum(
            0.0,
            np.minimum(boxes[i, 2:], boxes[order, 2:])
            - np.maximum(boxes[i, :2], boxes[order, :2]),
        ).prod(1)
        union = ((boxes[i, 2:] - boxes[i, :2]).prod()
                 + (boxes[order, 2:] - boxes[order, :2]).prod(1) - inter)
        order = order[inter / (union + 1e-7) <= iou_thres]
    return keep


def decode_outputs(outputs, input_hw, dfl_bins, *, conf=None):
    """10 raw head tensors -> pred [M, 37] (cx, cy, w, h, score, 32 coefs).
    Passing ``conf`` pre-filters anchors before DFL softmax (50x faster)."""
    box0, cls0, coef0, box1, cls1, coef1, box2, cls2, coef2, _proto = outputs
    logit_thres = math.log(conf / (1.0 - conf)) if (conf is not None and 0.0 < conf < 1.0) else None
    parts = [
        _decode_scale(8, box0, cls0, coef0, dfl_bins, logit_thres),
        _decode_scale(16, box1, cls1, coef1, dfl_bins, logit_thres),
        _decode_scale(32, box2, cls2, coef2, dfl_bins, logit_thres),
    ]
    return np.concatenate(parts, axis=0)


def postprocess(pred, proto, image_hw, input_hw, *, conf=CONF, iou=IOU,
                max_det=MAX_DET, max_nms=MAX_NMS):
    """pred [N,37] + proto [32, mh, mw] -> list of ({box, score}, mask uint8 0/255).

    Reproduces Ultralytics `retina_masks=True` (crop the letterbox padding out of
    the prototype logits, bilinear-resize to the image, threshold > 0, and crop
    each mask to its rounded box when there are fewer than 50 instances)."""
    ih, iw = input_hw
    h, w = image_hw
    scores = pred[:, 4]
    cand = np.flatnonzero(scores > conf)
    if cand.size == 0:
        return []
    cand = cand[np.argsort(-scores[cand], kind="stable")][:max_nms]
    sub = pred[cand]
    boxes = np.concatenate(
        (sub[:, :2] - sub[:, 2:4] / 2, sub[:, :2] + sub[:, 2:4] / 2), 1)
    keep_local = _nms(boxes, sub[:, 4], iou, max_det)
    if not keep_local:
        return []
    kept_idx = cand[np.array(keep_local, dtype=np.int64)]
    kept_scores = scores[kept_idx]
    kept_boxes_letterbox = boxes[np.array(keep_local, dtype=np.int64)]

    gain = min(ih / h, iw / w)
    pad = np.array([round((iw - w * gain) / 2 - 0.1), round((ih - h * gain) / 2 - 0.1)] * 2)
    scaled = (kept_boxes_letterbox - pad) / gain
    scaled[:, [0, 2]] = scaled[:, [0, 2]].clip(0, w)
    scaled[:, [1, 3]] = scaled[:, [1, 3]].clip(0, h)

    _, mh, mw = proto.shape
    mg = min(mh / h, mw / w)
    pad_w, pad_h = (mw - w * mg) / 2, (mh - h * mg) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    bottom, right = mh - round(pad_h + 0.1), mw - round(pad_w + 0.1)
    ch, cw = bottom - top, right - left
    proto_crop = np.ascontiguousarray(proto[:, top:bottom, left:right]).reshape(NUM_MASK, ch * cw)
    all_logits = (pred[kept_idx, 5:] @ proto_crop).reshape(-1, ch, cw)

    use_roi = len(kept_idx) < NMS_MIN_BOX_CROP
    sx, sy = cw / w, ch / h
    results = []
    for logits, score, box in zip(all_logits, kept_scores, scaled):
        if use_roi:
            x0, y0, x1, y1 = np.round(box).astype(int)
            x0 = max(0, min(w, x0))
            y0 = max(0, min(h, y0))
            x1 = max(x0, min(w, x1))
            y1 = max(y0, min(h, y1))
            mask_u8 = np.zeros((h, w), dtype=np.uint8)
            if x1 > x0 and y1 > y0:
                M = np.array([[sx, 0.0, (x0 + 0.5) * sx - 0.5],
                              [0.0, sy, (y0 + 0.5) * sy - 0.5]], dtype=np.float64)
                roi = cv2.warpAffine(
                    logits, M, (x1 - x0, y1 - y0),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE)
                mask_u8[y0:y1, x0:x1] = (roi > 0).astype(np.uint8) * 255
        else:
            mask = cv2.resize(logits, (w, h), interpolation=cv2.INTER_LINEAR) > 0
            yy, xx = np.ogrid[:h, :w]
            mask &= (xx >= box[0]) & (xx < box[2]) & (yy >= box[1]) & (yy < box[3])
            mask_u8 = mask.astype(np.uint8) * 255
        results.append(({"box": [float(v) for v in box], "score": float(score)}, mask_u8))
    return results


# ---------------------------------------------------------------------------
# runner with per-shape static graphs
# ---------------------------------------------------------------------------


class BubbleSeg:
    _CACHE_MAX = 4

    def __init__(self, rt=None, device=None, model_path=None, *, stream=None, shared_weights=None):
        self.rt = stream or rt or mt.Runtime()
        # Always bind Device to the stream's own backend when a stream is given so
        # Graph(self.rt, self.dev) never submits on the parent Runtime's queue.
        self.dev = stream.gpu() if stream is not None else (device or self.rt.gpu())
        if shared_weights is not None:
            self.w = shared_weights
        else:
            path = model_path or _paths.model_file(_paths.BUBBLE_GGUF)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Bubble segmentation model not found: {path}")
            self.w = weights.Weights(path, self.dev)
        self.dfl_bins = np.frombuffer(
            self.w["model.23.dfl.conv.weight"].to_bytes(), np.float32).reshape(-1)[:16].copy()
        self._cache = {}

    def fork(self, stream):
        """Return a new BubbleSeg bound to `stream`, sharing read-only GPU weights
        with an independent per-stream static graph cache."""
        clone = object.__new__(type(self))
        clone.rt = stream
        clone.dev = stream.gpu()
        clone.w = self.w
        clone.dfl_bins = self.dfl_bins
        clone._cache = {}
        return clone

    @staticmethod
    def _read_outputs(outs):
        res = []
        for o in outs:
            buf = np.empty(list(o.shape), np.float32)
            o.read_into(buf)
            res.append(buf)
        return res

    def _run(self, arr):
        key = tuple(arr.shape)
        ent = self._cache.get(key)
        if ent is not None:
            g, x, outs, _mem = ent
            g.upload_input(x, arr)
            g.compute_static()
            return self._read_outputs(outs)

        mem = mt.Memory(self.dev, arr.nbytes)
        x = mem.tensor(list(arr.shape), arr.tobytes())
        g = mt.Graph(self.rt, self.dev)
        g.enter()
        outs = list(forward(x, self.w))
        for o in outs:
            o.mark_output()
        g.exit()
        try:
            g.alloc_static()
        except RuntimeError:
            # scheduler-alloc fallback (one-shot graph, not cached)
            return [np.frombuffer(o.to_bytes(), np.float32).reshape(list(o.shape))
                    for o in outs]
        g.upload_input(x, arr)
        g.compute_static()
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (g, x, outs, mem)
        return self._read_outputs(outs)

    def forward_raw(self, bgr):
        """Run the network only: raw numpy head tensors + letterboxed input shape."""
        arr = letterbox_input(bgr)
        outs = self._run(arr)
        return outs, (arr.shape[2], arr.shape[3])

    def segment(self, bgr):
        """BGR uint8 page -> list of ({box [x0,y0,x1,y1], score}, mask uint8 HxW 0/255)."""
        h, w = bgr.shape[:2]
        outs, in_hw = self.forward_raw(bgr)
        pred = decode_outputs(outs, in_hw, self.dfl_bins, conf=CONF)
        proto = outs[9]           # [32, mh, mw]
        return postprocess(pred, proto, (h, w), in_hw)
