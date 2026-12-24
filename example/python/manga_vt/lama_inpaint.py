"""LaMa-Large inpainting (FFCResNet generator) on vulkantorch.

Weights: `model/manga/lama.f32.gguf` (converted by
tools/convert/convert_manga_lama_to_gguf.py from neavo/LaMa-Large-ONNX-FP32,
MIT, re-export of dreMaz/AnimeMangaInpainting).  Architecture (see the converter
docstring): 18 FFCResnetBlocks at /8 resolution with local 128 ch + global 384 ch
streams, the global stream going through a FourierUnit whose 2D real FFT (ortho
norm) is expressed as fixed DFT matrix multiplications -- the same decomposition
as the ONNX graph.  Matrices are built on the host per spatial size and cached
with the static graph:

  F   = (C_h + i S_h) @ x @ (C_w + i S_w)            [C, h, Wf], Wf = w/2+1
  spec = interleave(Re F, Im F) -> 1x1 conv(2C) + relu   (weights pre-permuted
         to block order [Re | Im] by the converter)
  P   = C_h R + S_h I ;  Q = C_h I - S_h R           (inverse along H)
  y   = P (C_w d)^T + Q (S_w d)^T                    (inverse along W, d = 2
         for interior rfft frequencies, 1 for DC/Nyquist)

Input  rgb [3,H,W] 0..1 + mask [1,H,W] 0/1 (1 = inpaint region), H/W multiples
of 64; output sigmoid [3,H,W] 0..1 (composite inside the mask only).

  lama = LamaInpaint(rt=..., device=...)
  out = lama.inpaint(bgr, mask)      # uint8 BGR in, uint8 BGR out (mask pixels replaced)
"""
import os

import numpy as np

import vulkantorch as mt

from ocr_vt import nn as N, weights

from . import _paths

ALIGN = 64
N_BLOCKS = range(5, 23)      # model.5 .. model.22
N_LOCAL, N_GLOBAL = 128, 384
FU_CH = 192                   # input channels of the FourierUnit


# ---------------------------------------------------------------------------
# tensor helpers
# ---------------------------------------------------------------------------


def _rows(x, r0, r1):
    """Rows [r0, r1) of [C, H, W] -> contiguous [C, r1-r0, W]."""
    c, h, w = x.shape
    v = mt.view_3d(x, w, r1 - r0, c, w * 4, w * h * 4, r0 * w * 4)
    return mt.contiguous(v)


def _cols(x, c0, c1):
    """Cols [c0, c1) of [C, H, W] -> contiguous [C, H, c1-c0]."""
    c, h, w = x.shape
    v = mt.view_3d(x, c1 - c0, h, c, w * 4, w * h * 4, c0 * 4)
    return mt.contiguous(v)


def _crop(x, y0, y1, x0, x1):
    """Spatial crop [C, y0:y1, x0:x1] -> contiguous."""
    c, h, w = x.shape
    v = mt.view_3d(x, x1 - x0, y1 - y0, c, w * 4, w * h * 4, (y0 * w + x0) * 4)
    return mt.contiguous(v)


def _pad_reflect(x, p):
    """ReflectionPad2d(p) on [C, H, W] built from row/col views + concat
    (ggml has no 2D reflect pad; p is 1 for the FFC blocks, 3 for the stem/tail)."""
    if p <= 0:
        return x
    _, h, w = x.shape
    # H
    top = _rows(x, p, p + 1)
    for j in range(p - 1, 0, -1):
        top = mt.concat(top, _rows(x, j, j + 1), 1)
    bottom = _rows(x, h - 2, h - 1)
    for j in range(h - 3, h - 2 - p, -1):
        bottom = mt.concat(bottom, _rows(x, j, j + 1), 1)
    y = mt.concat(mt.concat(top, x, 1), bottom, 1)
    # W (on the H-padded tensor, which gives the reflected corners for free)
    left = _cols(y, p, p + 1)
    for j in range(p - 1, 0, -1):
        left = mt.concat(left, _cols(y, j, j + 1), 2)
    right = _cols(y, w - 2, w - 1)
    for j in range(w - 3, w - 2 - p, -1):
        right = mt.concat(right, _cols(y, j, j + 1), 2)
    return mt.concat(mt.concat(left, y, 2), right, 2)


def _conv(x, w, name, p=0, s=1):
    ww = w[name + ".weight"]
    bb = w[name + ".bias"] if (name + ".bias") in w else None
    return N.conv(x, ww, bb, sh=s, sw=s, p=p)


def _bn(x, w, name):
    """BatchNorm folded to scale/shift (y = x * scale + shift, per channel)."""
    c = x.shape[0]
    s = mt.reshape(w[name + ".scale"], [c, 1, 1])
    b = mt.reshape(w[name + ".shift"], [c, 1, 1])
    return mt.add(mt.mul(x, s), b)


def _split2(x):
    """[2c, H, W] -> two contiguous [c, H, W] halves (channel blocks)."""
    c, h, w = x.shape
    half = c // 2
    nb1, nb2 = w * 4, w * h * 4
    a = mt.contiguous(mt.view_3d(x, w, h, half, nb1, nb2, 0))
    b = mt.contiguous(mt.view_3d(x, w, h, half, nb1, nb2, half * nb2))
    return a, b


def _conv_t(x, w, name, oc):
    """ConvTranspose 3x3 stride 2 pad 1 output_padding 1: full conv (2H+1) then
    drop the first row/col (2H) + fused BN bias."""
    full = mt.conv_transpose_2d(w[name + ".weight"], x, 2)
    _, h2, w2 = full.shape
    y = _crop(full, 1, h2, 1, w2)
    return N._cadd(y, w[name + ".bias"], oc)


# ---------------------------------------------------------------------------
# Fourier unit (DFT matrices as matmuls)
# ---------------------------------------------------------------------------


def dft_matrices(h, wd):
    """DFT matrices for an [h, wd] spatial size (float32, row=sample col=freq):
    Ch/Sh [h,h], Cw/Sw [wd, wd//2+1], and the inverse-W matrices Mc/Ms [Wf, wd]
    with the rfft Hermitian weight d = 2 (interior) / 1 (DC, Nyquist)."""
    wf = wd // 2 + 1
    nh = np.arange(h, dtype=np.float64)[:, None]
    kh = np.arange(h, dtype=np.float64)[None, :]
    ang = 2.0 * np.pi * nh * kh / h
    ch = np.cos(ang) / np.sqrt(h)
    sh = -np.sin(ang) / np.sqrt(h)
    nw = np.arange(wd, dtype=np.float64)[:, None]
    kw = np.arange(wf, dtype=np.float64)[None, :]
    angw = 2.0 * np.pi * nw * kw / wd
    cw = np.cos(angw) / np.sqrt(wd)
    sw = -np.sin(angw) / np.sqrt(wd)
    k = np.arange(wf)
    d = np.where((k > 0) & (2 * k < wd), 2.0, 1.0)[None, :]
    mc = (cw * d).T
    ms = (sw * d).T
    return tuple(np.ascontiguousarray(m.astype(np.float32)) for m in (ch, sh, cw, sw, mc, ms))


def _fu(x, w, p, mats):
    """FourierUnit on x [192, h, wd] -> [192, h, wd]."""
    ch, sh, cw, sw, mc, ms = mats
    c, h, wd = x.shape
    wf = wd // 2 + 1
    x2 = mt.reshape(x, [c * h, wd])
    a = mt.reshape(mt.matmul(x2, cw), [c, h, wf])
    b = mt.reshape(mt.matmul(x2, sw), [c, h, wf])
    at = mt.reshape(mt.contiguous(mt.transpose(a)), [c * wf, h])
    bt = mt.reshape(mt.contiguous(mt.transpose(b)), [c * wf, h])
    re_t = mt.sub(mt.matmul(at, ch), mt.matmul(bt, sh))
    im_t = mt.add(mt.matmul(bt, ch), mt.matmul(at, sh))
    re = mt.reshape(mt.contiguous(mt.transpose(mt.reshape(re_t, [c, wf, h]))), [c, h, wf])
    im = mt.reshape(mt.contiguous(mt.transpose(mt.reshape(im_t, [c, wf, h]))), [c, h, wf])
    spec = mt.concat(re, im, 0)
    spec = mt.relu(_conv(spec, w, p + "conv_layer"))
    r, i = _split2(spec)
    rt = mt.reshape(mt.contiguous(mt.transpose(r)), [c * wf, h])
    it = mt.reshape(mt.contiguous(mt.transpose(i)), [c * wf, h])
    pt = mt.add(mt.matmul(rt, ch), mt.matmul(it, sh))
    qt = mt.sub(mt.matmul(it, ch), mt.matmul(rt, sh))
    pp = mt.reshape(mt.contiguous(mt.transpose(mt.reshape(pt, [c, wf, h]))), [c * h, wf])
    qq = mt.reshape(mt.contiguous(mt.transpose(mt.reshape(qt, [c, wf, h]))), [c * h, wf])
    y = mt.add(mt.matmul(pp, mc), mt.matmul(qq, ms))
    return mt.reshape(y, [c, h, wd])


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------


def _ffc(xl, xg, w, c, mats):
    """FFC(xl 128, xg 384) with BN + ReLU on both outputs; c = 'model.N.convK'."""
    pf = c + ".ffc."
    xl_p = _pad_reflect(xl, 1)
    xg_p = _pad_reflect(xg, 1)
    yl = _conv(xl_p, w, pf + "convl2l")
    yl = mt.add(yl, _conv(xg_p, w, pf + "convg2l"))
    yl = mt.relu(_bn(yl, w, c + ".bn_l"))
    g = mt.relu(_conv(xg, w, pf + "convg2g.conv1.conv1.0"))
    g = mt.add(g, _fu(g, w, pf + "convg2g.fu.", mats))
    g = _conv(g, w, pf + "convg2g.conv2")
    yg = mt.add(_conv(xl_p, w, pf + "convl2g"), g)
    yg = mt.relu(_bn(yg, w, c + ".bn_g"))
    return yl, yg


def forward(x, w, mats):
    """x: [4, H, W] = [rgb*(1-mask), mask], H/W multiples of 64 -> [3, H, W] 0..1."""
    x = _pad_reflect(x, 3)
    x = mt.relu(_conv(x, w, "model.1.ffc.convl2l"))
    x = mt.relu(_conv(_pad_reflect(x, 1), w, "model.2.ffc.convl2l", s=2))
    x = mt.relu(_conv(_pad_reflect(x, 1), w, "model.3.ffc.convl2l", s=2))
    xp = _pad_reflect(x, 1)
    xl = mt.relu(_conv(xp, w, "model.4.ffc.convl2l", s=2))
    xg = mt.relu(_conv(xp, w, "model.4.ffc.convl2g", s=2))
    for i in N_BLOCKS:
        c = f"model.{i}."
        yl, yg = _ffc(xl, xg, w, c + "conv1", mats)
        zl, zg = _ffc(yl, yg, w, c + "conv2", mats)
        xl = mt.add(xl, zl)
        xg = mt.add(xg, zg)
    x = mt.concat(xl, xg, 0)
    x = mt.relu(_conv_t(x, w, "model.25", 256))
    x = mt.relu(_conv_t(x, w, "model.28", 128))
    x = mt.relu(_conv_t(x, w, "model.31", 64))
    x = _pad_reflect(x, 3)
    x = _conv(x, w, "model.34")
    return mt.sigmoid(x)


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------


class LamaInpaint:
    _CACHE_MAX = 6

    def __init__(self, rt=None, device=None, model_path=None, *, stream=None, shared_weights=None):
        self.rt = stream or rt or mt.Runtime()
        self.dev = device or self.rt.gpu()
        if shared_weights is not None:
            self.w = shared_weights
        else:
            path = model_path or _paths.model_file(_paths.LAMA_GGUF)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"LaMa model not found: {path}")
            self.w = weights.Weights(path, self.dev)
        self._cache = {}

    def fork(self, stream):
        """Return a new LamaInpaint bound to `stream`, sharing read-only GPU weights
        with an independent per-stream static graph cache."""
        clone = object.__new__(type(self))
        clone.rt = stream
        clone.dev = stream.gpu()
        clone.w = self.w
        clone._cache = {}
        return clone

    def _build(self, shape):
        h, w = shape
        mats_np = dft_matrices(h // 8, w // 8)
        mats_mem = [mt.Memory(self.dev, m.nbytes) for m in mats_np]
        mats = [mem.tensor(list(m.shape), m.tobytes()) for mem, m in zip(mats_mem, mats_np)]
        return mats, mats_mem

    def _run(self, x):
        """x numpy [4, H, W] float32 -> numpy [3, H, W] float32 (sigmoid output).
        H/W must be multiples of 64 (the generator divides by 8 three times and
        the FourierUnit needs an even width)."""
        x = np.ascontiguousarray(x, np.float32)
        h, w = x.shape[1], x.shape[2]
        if h % ALIGN or w % ALIGN:
            raise ValueError(f"LaMa input must be a multiple of {ALIGN}, got {h}x{w}")
        key = (h, w)
        ent = self._cache.get(key)
        if ent is not None:
            g, xt, out, _mem, _mats, _mats_mem = ent
            g.set_input(xt, x.tobytes())
            g.compute_static()
            return np.frombuffer(out.to_bytes(), np.float32).reshape(list(out.shape))

        mats, mats_mem = self._build((h, w))
        mem = mt.Memory(self.dev, x.nbytes)
        xt = mem.tensor(list(x.shape), x.tobytes())
        g = mt.Graph(self.rt, self.dev)
        g.enter()
        out = forward(xt, self.w, mats)
        out.mark_output()
        g.exit()
        try:
            g.alloc_static()
        except RuntimeError:
            # scheduler-alloc fallback (one-shot graph, not cached)
            return np.frombuffer(out.to_bytes(), np.float32).reshape(list(out.shape))
        g.set_input(xt, x.tobytes())
        g.compute_static()
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (g, xt, out, mem, mats, mats_mem)
        return np.frombuffer(out.to_bytes(), np.float32).reshape(list(out.shape))

    def run_rgb(self, rgb, mask):
        """rgb [3,H,W] float32 0..1, mask [1,H,W] float32 0/1 (1=inpaint)."""
        rgb = np.asarray(rgb, np.float32)
        mask = np.asarray(mask, np.float32).reshape(1, rgb.shape[1], rgb.shape[2])
        x = np.concatenate([rgb * (1.0 - mask), mask], axis=0)
        return self._run(x)

    def inpaint(self, bgr, mask):
        """BGR uint8 image + HxW mask (nonzero = erase) -> BGR uint8 result with
        only the masked pixels replaced.  Pads both dims to a multiple of 64
        (edge replicate for the image, zeros for the mask), runs, crops back."""
        h, w = bgr.shape[:2]
        m = (np.asarray(mask) != 0).astype(np.float32)
        ph, pw = (-h) % ALIGN, (-w) % ALIGN
        rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
            m = np.pad(m, ((0, ph), (0, pw)), mode="constant")
        out = self.run_rgb(rgb.transpose(2, 0, 1), m[None])[:, :h, :w]
        out = out.transpose(1, 2, 0) * 255.0
        res = bgr.astype(np.float32) * (1.0 - m[:h, :w])[..., None] + out * m[:h, :w][..., None]
        return np.clip(res + 0.5, 0, 255).astype(np.uint8)

