"""Text-stroke segmentation mask on vulkantorch (MobileNetV3-Large + UNet).

Weights: ``model/manga/text_mask.f16.gguf`` (6.0 MB, auto-selected when present)
or ``model/manga/text_mask.f32.gguf`` (11.6 MB), converted by
``tools/convert/convert_manga_text_mask_to_gguf.py`` from LinguaGacha's
``lg_text_mask_onnx`` (``text_mask.onnx``, 184 ONNX nodes, 79 Convs with all
BatchNorms pre-folded).

Architecture:
  * detail_1x: 3x3 (4->16) ReLU -> 3x3 (16->16) ReLU                     (/1, 16)
  * enc2     : 3x3 s2 (4->16) HS -> dw3x3 ReLU -> pw1x1 + res            (/2, 16)
  * enc4     : 2 x InvertedResidual (k=3, ReLU, s2 then s1+res)          (/4, 24)
  * enc8     : 3 x InvertedResidual (k=5, ReLU, SE, s2 then 2x s1+res)   (/8, 40)
  * enc16    : 6 x InvertedResidual (k=3, HS, 2x SE at tail)             (/16, 112)
  * enc32    : 3 x InvertedResidual (k=5, HS, SE, s2 then 2x s1+res)     (/32, 160)
  * up16..1  : 2x bilinear upsample || skip -> 1x1 -> dw3x3 -> 1x1       (128..24)
  * head     : 1x1 (24->1) -> Sigmoid                                    (/1, 1)

Input : float32 ``[1, 4, H, W]`` (or ``[4, H, W]``), channels 0..2 = RGB/255,
        channel 3 = binary prompt mask (0/1); H and W must be multiples of 32.
Output: float32 ``[1, 1, H, W]`` probability map in [0, 1].
"""
import os

import numpy as np

import vulkantorch as mt

from ocr_vt import nn as N, weights

from . import _paths

ALIGN = 32


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


def _hardswish(x):
    return mt.mul(x, N.hardsigmoid(x))


def _act(x, kind):
    if kind == "relu":
        return N.relu(x)
    if kind == "hs":
        return _hardswish(x)
    return x


_MATMUL_1X1_MAX_HW = 4096


def _conv(x, w, name, s=1, p=0, act=None):
    ww = w[name + ".weight"]
    bb = w[name + ".bias"]
    if len(ww.shape) == 4 and ww.shape[2] == 1 and ww.shape[3] == 1 and s == 1 and p == 0:
        ic, h, wd = x.shape
        if h * wd <= _MATMUL_1X1_MAX_HW:
            oc = ww.shape[0]
            y = mt.reshape(mt.matmul(mt.reshape(ww, [oc, ic]), mt.reshape(x, [ic, h * wd])), [oc, h, wd])
            y = N._cadd(y, bb, oc)
            return _act(y, act)
    y = N.conv(x, ww, bb, sh=s, sw=s, p=p)
    return _act(y, act)


def _dw(x, w, name, s=1, p=1, act=None):
    y = N.conv_dw(x, w[name + ".weight"], w[name + ".bias"], sh=s, sw=s, p=p)
    return _act(y, act)


def _se(x, w, name):
    """MobileNetV3 Squeeze-and-Excitation: GAP -> fc1(ReLU) -> fc2(HardSigmoid) -> mul."""
    c = x.shape[0]
    g = mt.reshape(N.global_avg_pool(x), [1, c])
    w1 = w[name + ".fc1.weight"]
    b1 = w[name + ".fc1.bias"]
    mid = w1.shape[0]
    g = N.relu(mt.add(mt.linear(g, mt.reshape(w1, [mid, c])), b1))
    w2 = w[name + ".fc2.weight"]
    b2 = w[name + ".fc2.bias"]
    g = N.hardsigmoid(mt.add(mt.linear(g, mt.reshape(w2, [c, mid])), b2))
    return mt.mul(x, mt.reshape(g, [c, 1, 1]))


def _irb(x, w, name, *, k=3, s=1, act="relu", se=False, res=False, expand=True):
    """MobileNetV3 InvertedResidual block."""
    p = k // 2
    idx = 0
    y = x
    if expand:
        y = _conv(y, w, f"{name}.block.{idx}.0", p=0, act=act)
        idx += 1
    y = _dw(y, w, f"{name}.block.{idx}.0", s=s, p=p, act=act)
    idx += 1
    if se:
        y = _se(y, w, f"{name}.block.{idx}")
        idx += 1
    y = _conv(y, w, f"{name}.block.{idx}.0", p=0, act=None)
    return mt.add(y, x) if res else y


def _up(x, skip, w, name):
    """2x bilinear upsample + skip concat -> 1x1 ReLU -> dw3x3 ReLU -> 1x1 ReLU."""
    y = mt.concat(mt.upsample(x, 2, 1), skip, 0)
    y = _conv(y, w, name + ".conv.0", p=0, act="relu")
    y = _dw(y, w, name + ".conv.3", s=1, p=1, act="relu")
    return _conv(y, w, name + ".conv.6", p=0, act="relu")


def forward(x, w):
    """x: [4, H, W] (H, W multiples of 32) -> [H, W] or [1, H, W] sigmoid mask."""
    # High-res detail stem (/1)
    s1 = _conv(x, w, "detail_1x.0", s=1, p=1, act="relu")
    s1 = _conv(s1, w, "detail_1x.3", s=1, p=1, act="relu")

    # MobileNetV3-Large encoder
    y = _conv(x, w, "enc2.0.0", s=2, p=1, act="hs")
    s2 = _irb(y, w, "enc2.1", k=3, s=1, act="relu", se=False, res=True, expand=False)

    y = _irb(s2, w, "enc4.0", k=3, s=2, act="relu", se=False, res=False)
    s4 = _irb(y, w, "enc4.1", k=3, s=1, act="relu", se=False, res=True)

    y = _irb(s4, w, "enc8.0", k=5, s=2, act="relu", se=True, res=False)
    y = _irb(y, w, "enc8.1", k=5, s=1, act="relu", se=True, res=True)
    s8 = _irb(y, w, "enc8.2", k=5, s=1, act="relu", se=True, res=True)

    y = _irb(s8, w, "enc16.0", k=3, s=2, act="hs", se=False, res=False)
    y = _irb(y, w, "enc16.1", k=3, s=1, act="hs", se=False, res=True)
    y = _irb(y, w, "enc16.2", k=3, s=1, act="hs", se=False, res=True)
    y = _irb(y, w, "enc16.3", k=3, s=1, act="hs", se=False, res=True)
    y = _irb(y, w, "enc16.4", k=3, s=1, act="hs", se=True, res=False)
    s16 = _irb(y, w, "enc16.5", k=3, s=1, act="hs", se=True, res=True)

    y = _irb(s16, w, "enc32.0", k=5, s=2, act="hs", se=True, res=False)
    y = _irb(y, w, "enc32.1", k=5, s=1, act="hs", se=True, res=True)
    y = _irb(y, w, "enc32.2", k=5, s=1, act="hs", se=True, res=True)

    # 5-stage UNet decoder
    y = _up(y, s16, w, "up16")
    y = _up(y, s8, w, "up8")
    y = _up(y, s4, w, "up4")
    y = _up(y, s2, w, "up2")
    y = _up(y, s1, w, "up1")

    # 1x1 head (24 -> 1): leading 1 in [1, 24, 1, 1] collapses in Tensor.shape
    y = mt.conv2d_direct(w["head.weight"], y, 1, 1, 0, 0, 1, 1)
    y = mt.add(y, mt.reshape(w["head.bias"], [1, 1, 1]))
    return mt.sigmoid(y)


# ---------------------------------------------------------------------------
# runner with per-shape static graphs
# ---------------------------------------------------------------------------


def _resolve_model_path(model_path):
    """Prefer sibling ``text_mask.f16.gguf`` unless ``VT_TEXT_MASK_NO_F16=1``."""
    path = model_path or _paths.model_file(_paths.TEXT_MASK_GGUF)
    if os.environ.get("VT_TEXT_MASK_NO_F16") not in (None, "", "0"):
        return path
    base = os.path.basename(path)
    if base == "text_mask.f32.gguf":
        f16_path = os.path.join(os.path.dirname(path), "text_mask.f16.gguf")
        if os.path.isfile(f16_path):
            return f16_path
    return path


class TextMask:
    _CACHE_MAX = 32

    def __init__(self, rt=None, device=None, model_path=None, *, stream=None, shared_weights=None):
        self.rt = stream or rt or mt.Runtime()
        self.dev = device or self.rt.gpu()
        if shared_weights is not None:
            self.w = shared_weights
        else:
            path = _resolve_model_path(model_path)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Text mask model not found: {path}")
            self.w = weights.Weights(path, self.dev, arena_bytes=16 << 20)
        self._cache = {}

    def fork(self, stream):
        """Return a new TextMask bound to ``stream``, sharing read-only GPU weights
        with an independent per-stream static graph cache."""
        clone = object.__new__(type(self))
        clone.rt = stream
        clone.dev = stream.gpu()
        clone.w = self.w
        clone._cache = {}
        return clone

    def _run(self, arr):
        """Run on ``[1, 4, H, W]`` or ``[4, H, W]`` float32 -> ``[1, 1, H, W]`` float32."""
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if a.ndim == 4:
            if a.shape[0] != 1:
                raise ValueError(f"TextMask expects batch=1, got {a.shape}")
            a = np.ascontiguousarray(a[0])
        c, h, wd = a.shape
        if c != 4 or (h % ALIGN) != 0 or (wd % ALIGN) != 0:
            raise ValueError(f"TextMask expects [4, H, W] aligned to {ALIGN}, got {a.shape}")

        key = (h, wd)
        ent = self._cache.get(key)
        if ent is not None:
            g, x, out, out_buf, _mem = ent
            g.upload_input(x, a)
            g.compute_static()
            out.read_into(out_buf)
            return out_buf.reshape(1, 1, h, wd).copy()

        mem = mt.Memory(self.dev, a.nbytes)
        x = mem.tensor([4, h, wd], a.tobytes())
        g = mt.Graph(self.rt, self.dev)
        g.enter()
        out = forward(x, self.w)
        out.mark_output()
        g.exit()
        out_buf = np.empty(list(out.shape), dtype=np.float32)
        try:
            g.alloc_static()
        except RuntimeError:
            raw = np.frombuffer(out.to_bytes(), np.float32)
            return raw.reshape(1, 1, h, wd).copy()
        g.upload_input(x, a)
        g.compute_static()
        out.read_into(out_buf)
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (g, x, out, out_buf, mem)
        return out_buf.reshape(1, 1, h, wd).copy()

    def predict(self, rgb_u8, prompt_mask):
        """Convenience wrapper: HxWx3 RGB uint8 + HxW float/uint8 mask (H,W % 32 == 0)
        -> HxW float32 probability map in [0, 1]."""
        h, wd = rgb_u8.shape[:2]
        inp = np.empty((4, h, wd), dtype=np.float32)
        inp[:3] = rgb_u8.transpose(2, 0, 1) * (1.0 / 255.0)
        inp[3] = (prompt_mask > 0).astype(np.float32)
        return self._run(inp)[0, 0]
