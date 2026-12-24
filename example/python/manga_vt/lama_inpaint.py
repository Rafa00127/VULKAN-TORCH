"""LaMa-Large inpainting (FFCResNet generator) on vulkantorch.

Weights: `model/manga/lama.f32.gguf` (converted by
tools/convert/convert_manga_lama_to_gguf.py from neavo/LaMa-Large-ONNX-FP32,
MIT, re-export of dreMaz/AnimeMangaInpainting).  Architecture (see the converter
docstring): 18 FFCResnetBlocks at /8 resolution with local 128 ch + global 384 ch
streams, the global stream going through a FourierUnit whose 2D real FFT (ortho
norm) is expressed as a 2D real FFT over the feature map.  Two backends:

  * native FFT (default when both /8 spatial sides are 7-smooth and <= 512):
    `mt.fft_r2c_2d` (ggml FFT_R2C; Vulkan warp-shuffle kernels for power-of-two
    lengths 8..128, mixed-radix Stockham otherwise) -> pointwise 1x1 conv +
    relu on the [2C, Wf, h] layout -> `mt.fft_c2r_2d` (FFT_C2R).
  * DFT-matrix fallback for any other size: 2D rfft/irfft written as fixed
    DFT matmuls (same decomposition as the ONNX graph).  Matrices are built on
    the host per spatial size, stored transposed (PT [out, in]) so the forward
    applies them via `mt.linear` without building per-call transpose nodes.

The [c, Wf, h] layout (Re/Im in channel blocks, H innermost) is kept through
the pointwise 1x1 conv for both paths:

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

import cv2
import numpy as np

import vulkantorch as mt

from ocr_vt import nn as N, weights

from . import _paths

ALIGN = 64
N_BLOCKS = range(5, 23)      # model.5 .. model.22
N_LOCAL, N_GLOBAL = 128, 384
FU_CH = 192                   # input channels of the FourierUnit
_FFT_MAX_N = 512              # keep in sync with GGML_FFT_MAX_N (ggml.h)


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
    """ReflectionPad2d(p) on [C, H, W]. Uses native 1-dispatch pad_reflect_2d when
    available in vulkantorch, else falls back to row/col views + concat."""
    if p <= 0:
        return x
    pad_fn = getattr(mt, "pad_reflect_2d", None)
    if pad_fn is not None:
        return pad_fn(x, p, p, p, p)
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
    if len(ww.shape) == 2 and p == 0 and s == 1:
        # Pre-flattened 1x1 conv weight [OC, IC]: run directly via mul_mat (faster than conv2d).
        ic, h, wd = x.shape
        oc = ww.shape[0]
        y = mt.reshape(mt.matmul(ww, mt.reshape(x, [ic, h * wd])), [oc, h, wd])
        return N._cadd(y, bb, oc) if bb is not None else y
    return N.conv(x, ww, bb, sh=s, sw=s, p=p)


def _bn(x, w, name):
    """BatchNorm folded to scale/shift (y = x * scale + shift, per channel)."""
    c = x.shape[0]
    s = mt.reshape(w[name + ".scale"], [c, 1, 1])
    b = mt.reshape(w[name + ".shift"], [c, 1, 1])
    return mt.add(mt.mul(x, s), b)


def _split2(x):
    """[2c, H, W] -> two [c, H, W] channel-block views (contiguous in memory,
    so no copy: the view keeps the parent's strides and starts at a channel
    boundary).  Callers that consume them through reshape/matmul need no copy."""
    c, h, w = x.shape
    half = c // 2
    nb1, nb2 = w * 4, w * h * 4
    a = mt.view_3d(x, w, h, half, nb1, nb2, 0)
    b = mt.view_3d(x, w, h, half, nb1, nb2, half * nb2)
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


def _fft_radices(n):
    """(r2, r3, r5, r7) factor counts of n over {2,3,5,7}, or None if not 7-smooth
    (or too large for the native FFT shared-memory budget)."""
    if n < 2 or n > _FFT_MAX_N:
        return None
    counts = []
    for p in (2, 3, 5, 7):
        c = 0
        while n % p == 0:
            n //= p
            c += 1
        counts.append(c)
    return tuple(counts) if n == 1 else None


def _fft_supported(h, wd):
    """Native 2D FFT needs both transform lengths 7-smooth and the row length
    even (true for every LaMa /8 side since H,W are multiples of 64)."""
    return (wd % 2) == 0 and _fft_radices(h) is not None and _fft_radices(wd) is not None


def _fu_fft(x, w, p):
    """FourierUnit on x [192, h, wd] -> [192, h, wd] with the native FFT ops.
    rfft2 returns [2c, wf, h] (block [Re|Im]); the pointwise 1x1 conv is spatial
    layout agnostic, so only the inverse FFT converts back to [c, h, wd]."""
    spec = mt.fft_r2c_2d(x)
    spec = mt.relu(_conv(spec, w, p + "conv_layer"))
    return mt.fft_c2r_2d(spec)


def _fu(x, w, p, mats):
    """FourierUnit on x [192, h, wd] -> [192, h, wd].

    mats are the DFT matrices of dft_matrices() stored transposed (PT [out, in]);
    mt.linear(x, M^T) is x @ M with no per-call transpose of the constant matrix.
    After the forward width rfft the complex tensor stays in [c, wf, h] layout:
    the H transform then needs no reshape/transpose beyond the first flip, and
    the pointwise 1x1 conv is spatial-layout agnostic, so the transpose back to
    [c, h, wf] only happens once before the inverse width transform."""
    chT, shT, cwT, swT, mcT, msT = mats
    c, h, wd = x.shape
    wf = wd // 2 + 1
    x2 = mt.reshape(x, [c * h, wd])
    a = mt.reshape(mt.linear(x2, cwT), [c, h, wf])
    b = mt.reshape(mt.linear(x2, swT), [c, h, wf])
    # forward along H, staying in [c, wf, h] for the conv
    at = mt.reshape(mt.contiguous(mt.transpose(a)), [c * wf, h])
    bt = mt.reshape(mt.contiguous(mt.transpose(b)), [c * wf, h])
    re_t = mt.sub(mt.linear(at, chT), mt.linear(bt, shT))
    im_t = mt.add(mt.linear(bt, chT), mt.linear(at, shT))
    spec = mt.concat(mt.reshape(re_t, [c, wf, h]), mt.reshape(im_t, [c, wf, h]), 0)
    spec = mt.relu(_conv(spec, w, p + "conv_layer"))
    r, i = _split2(spec)
    # inverse along H, still in [c, wf, h]
    rt = mt.reshape(r, [c * wf, h])
    it = mt.reshape(i, [c * wf, h])
    pt = mt.add(mt.linear(rt, chT), mt.linear(it, shT))
    qt = mt.sub(mt.linear(it, chT), mt.linear(rt, shT))
    # back to [c, h, wf] for the inverse width transform
    pp = mt.reshape(mt.contiguous(mt.transpose(mt.reshape(pt, [c, wf, h]))), [c * h, wf])
    qq = mt.reshape(mt.contiguous(mt.transpose(mt.reshape(qt, [c, wf, h]))), [c * h, wf])
    y = mt.add(mt.linear(pp, mcT), mt.linear(qq, msT))
    return mt.reshape(y, [c, h, wd])


def _fu_dispatch(x, w, p, mats):
    return _fu_fft(x, w, p) if mats is None else _fu(x, w, p, mats)


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------


def _ffc(xl, xg, w, c, mats):
    """FFC(xl 128, xg 384) with BN + ReLU on both outputs; c = 'model.N.convK'."""
    pf = c + ".ffc."
    xl_p = _pad_reflect(xl, 1)
    xg_p = _pad_reflect(xg, 1)
    if (pf + "convl2lg.weight") in w:
        # Optimized prepared weights: BN folded into convs & convl2l+convl2g merged (128->512).
        lg = _conv(xl_p, w, pf + "convl2lg")
        _, h, wd = lg.shape
        nb1, nb2 = wd * 4, wd * h * 4
        yl_a = mt.view_3d(lg, wd, h, N_LOCAL, nb1, nb2, 0)
        yg_a = mt.view_3d(lg, wd, h, N_GLOBAL, nb1, nb2, N_LOCAL * nb2)
        yl = mt.relu(mt.add(yl_a, _conv(xg_p, w, pf + "convg2l")))
        g = mt.relu(_conv(xg, w, pf + "convg2g.conv1.conv1.0"))
        g = mt.add(g, _fu_dispatch(g, w, pf + "convg2g.fu.", mats))
        g = _conv(g, w, pf + "convg2g.conv2")
        yg = mt.relu(mt.add(yg_a, g))
        return yl, yg

    yl = _conv(xl_p, w, pf + "convl2l")
    yl = mt.add(yl, _conv(xg_p, w, pf + "convg2l"))
    yl = mt.relu(_bn(yl, w, c + ".bn_l"))
    g = mt.relu(_conv(xg, w, pf + "convg2g.conv1.conv1.0"))
    g = mt.add(g, _fu_dispatch(g, w, pf + "convg2g.fu.", mats))
    g = _conv(g, w, pf + "convg2g.conv2")
    yg = mt.add(_conv(xl_p, w, pf + "convl2g"), g)
    yg = mt.relu(_bn(yg, w, c + ".bn_g"))
    return yl, yg


def forward(x, w, mats=None):
    """x: [4, H, W] = [rgb*(1-mask), mask], H/W multiples of 64 -> [3, H, W] 0..1.
    mats=None selects the native 2D FFT path; a DFT-matrix tuple selects fallback."""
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


class _PreparedWeights:
    """Device-resident prepared LaMa weights (BN folded, convl2l+convl2g merged, F16 convs,
    2D 1x1 matmul weights). Drop-in replacement for ocr_vt.weights.Weights."""
    def __init__(self, tensors, mem):
        self.t = tensors
        self._mem = mem

    def __getitem__(self, name):
        return self.t[name]

    def __contains__(self, name):
        return name in self.t

    def __len__(self):
        return len(self.t)


def _prepare_lama_weights(raw_w, dev):
    """Fold FFC BatchNorms, merge convl2l+convl2g into 128->512, flatten 1x1 convs to 2D
    matmul weights, and store 4D/2D conv weights as FP16 on GPU (halves VRAM & bandwidth).
    If ``raw_w`` is already pre-optimized (e.g. loaded from ``lama.f16.gguf``), returns it as-is."""
    if isinstance(raw_w, _PreparedWeights) or "model.5.conv1.ffc.convl2lg.weight" in raw_w:
        return raw_w
    npw = {}
    for k, t in raw_w.t.items():
        npw[k] = np.frombuffer(t.to_bytes(), np.float32).reshape(list(t.shape)).copy()

    # 1. Fold bn_l / bn_g into FFC conv weights and biases
    for i in N_BLOCKS:
        for ck in ("conv1", "conv2"):
            c = f"model.{i}.{ck}"
            pf = c + ".ffc."
            if (c + ".bn_l.scale") not in npw:
                continue
            sl = npw.pop(c + ".bn_l.scale")
            bl = npw.pop(c + ".bn_l.shift")
            npw[pf + "convl2l.weight"] *= sl[:, None, None, None]
            npw[pf + "convg2l.weight"] *= sl[:, None, None, None]
            b_l2l = npw.pop(pf + "convl2l.bias", np.zeros_like(sl))
            b_g2l = npw.pop(pf + "convg2l.bias", np.zeros_like(sl))
            npw[pf + "convl2l.bias"] = (b_l2l + b_g2l) * sl + bl

            sg = npw.pop(c + ".bn_g.scale")
            bg = npw.pop(c + ".bn_g.shift")
            npw[pf + "convl2g.weight"] *= sg[:, None, None, None]
            npw[pf + "convg2g.conv2.weight"] *= sg[:, None, None, None]
            b_l2g = npw.pop(pf + "convl2g.bias", np.zeros_like(sg))
            b_c2 = npw.pop(pf + "convg2g.conv2.bias", np.zeros_like(sg))
            npw[pf + "convl2g.bias"] = (b_l2g + b_c2) * sg + bg

            # 2. Merge convl2l (128->128) + convl2g (128->384) -> convl2lg (128->512)
            wl = npw.pop(pf + "convl2l.weight")
            wg = npw.pop(pf + "convl2g.weight")
            npw[pf + "convl2lg.weight"] = np.ascontiguousarray(np.concatenate([wl, wg], axis=0))
            bl_m = npw.pop(pf + "convl2l.bias")
            bg_m = npw.pop(pf + "convl2g.bias")
            npw[pf + "convl2lg.bias"] = np.ascontiguousarray(np.concatenate([bl_m, bg_m], axis=0))

    # 3. Upload to GPU: 1x1 convs -> 2D F16 for matmul; other 4D weights -> F16; biases -> F32
    total_bytes = 0
    packed = {}
    for k, a in npw.items():
        if k.endswith(".weight") and a.ndim == 4:
            if a.shape[2] == 1 and a.shape[3] == 1:
                a2 = np.ascontiguousarray(a.reshape(a.shape[0], a.shape[1]).astype(np.float16))
            else:
                a2 = np.ascontiguousarray(a.astype(np.float16))
            dt = mt.F16
        else:
            a2 = np.ascontiguousarray(a.astype(np.float32))
            dt = mt.F32
        packed[k] = (a2, dt)
        total_bytes += ((a2.nbytes + 255) // 256) * 256

    mem = mt.Memory(dev, total_bytes + 4096)
    tensors = {}
    for k, (a2, dt) in packed.items():
        tensors[k] = mem.tensor(list(a2.shape), dt, a2.tobytes())
    return _PreparedWeights(tensors, mem)


def _resolve_lama_path(model_path):
    """Prefer pre-optimized sibling ``lama.f16.gguf`` (half size, zero CPU folding on load)
    unless ``VT_LAMA_NO_F16=1`` is set."""
    path = model_path or _paths.model_file(_paths.LAMA_GGUF)
    if os.environ.get("VT_LAMA_NO_F16") not in (None, "", "0"):
        return path
    base = os.path.basename(path)
    if base == "lama.f32.gguf":
        f16_path = os.path.join(os.path.dirname(path), "lama.f16.gguf")
        if os.path.isfile(f16_path):
            return f16_path
    return path


class LamaInpaint:
    _CACHE_MAX = 6

    def __init__(self, rt=None, device=None, model_path=None, *, stream=None, shared_weights=None):
        self.rt = stream or rt or mt.Runtime()
        self.dev = device or self.rt.gpu()
        if shared_weights is not None:
            self.w = _prepare_lama_weights(shared_weights, self.dev)
        else:
            path = _resolve_lama_path(model_path)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"LaMa model not found: {path}")
            if os.path.basename(path).endswith(".f16.gguf"):
                raw_w = weights.Weights(path, self.dev, arena_bytes=128 << 20)
                self.w = _prepare_lama_weights(raw_w, self.dev)
            else:
                # Load F32 GGUF on CPU so BN-fold/merge/F16-cast avoids a 204 MB GPU->CPU roundtrip
                raw_w = weights.Weights(path, self.rt.cpu())
                self.w = _prepare_lama_weights(raw_w, self.dev)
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
        hh, wd = h // 8, w // 8
        if _fft_supported(hh, wd):
            # native FFT ops: no host tables needed
            return None, []
        # fallback: transpose on the host once; _fu consumes the DFT matrices via
        # mt.linear (x @ M), which wants M stored as [out, in] = [freq, sample].
        mats_np = [np.ascontiguousarray(m.T) for m in dft_matrices(hh, wd)]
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
            g.upload_input(xt, x)
            g.compute_static()
            res = np.empty(list(out.shape), np.float32)
            out.read_into(res)
            return res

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
        g.upload_input(xt, x)
        g.compute_static()
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (g, xt, out, mem, mats, mats_mem)
        res = np.empty(list(out.shape), np.float32)
        out.read_into(res)
        return res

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
        m_bool = np.asarray(mask) != 0
        if not m_bool.any():
            return bgr.copy()
        m = m_bool.astype(np.float32)
        ph, pw = (-h) % ALIGN, (-w) % ALIGN
        if ph or pw:
            bgr_p = cv2.copyMakeBorder(bgr, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
            m_p = np.pad(m, ((0, ph), (0, pw)), mode="constant")
        else:
            bgr_p, m_p = bgr, m
        rgb = bgr_p[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        out = self.run_rgb(rgb.transpose(2, 0, 1), m_p[None])[:, :h, :w]
        out_bgr = out.transpose(1, 2, 0)[:, :, ::-1] * 255.0
        res = bgr.copy()
        res[m_bool] = np.clip(out_bgr[m_bool] + 0.5, 0, 255).astype(np.uint8)
        return res

    def inpaint_batch(self, items, *, max_side=512, gutter=16):
        """Inpaint a list of ``(bgr, mask)`` crops. Small crops that fit inside
        ``max_side x max_side`` (with a ``gutter`` px edge-replicated zero-mask
        border around each tile to prevent cross-tile bleed) are shelf-packed
        into shared canvases so multiple bubbles execute in one LaMa forward and
        reuse the same cached static graph. Larger crops run individually."""
        n = len(items)
        if n == 0:
            return []
        if n == 1:
            return [self.inpaint(items[0][0], items[0][1])]

        results = [None] * n
        packable = []
        limit = max_side - 2 * gutter
        for idx, (bgr, mask) in enumerate(items):
            h, w = bgr.shape[:2]
            if h <= limit and w <= limit and np.any(mask):
                packable.append((idx, bgr, mask, h + 2 * gutter, w + 2 * gutter))
            else:
                results[idx] = self.inpaint(bgr, mask)

        if len(packable) <= 1:
            for idx, bgr, mask, _, _ in packable:
                results[idx] = self.inpaint(bgr, mask)
            return results

        # Sort tallest-first for compact 2D shelf packing
        packable.sort(key=lambda t: (-t[3], -t[4]))

        # Partition into bins of at most max_side x max_side
        bins = []
        for item in packable:
            _, _, _, th, tw = item
            placed = False
            for b in bins:
                # Try existing shelves first
                for sh in b["shelves"]:
                    if sh["x"] + tw <= max_side and th <= sh["h"]:
                        b["items"].append((item, sh["x"], sh["y"]))
                        sh["x"] += tw
                        b["max_w"] = max(b["max_w"], sh["x"])
                        placed = True
                        break
                if placed:
                    break
                # Open a new shelf in this bin if it fits vertically
                if b["y"] + th <= max_side:
                    sh = {"y": b["y"], "h": th, "x": tw}
                    b["shelves"].append(sh)
                    b["items"].append((item, 0, b["y"]))
                    b["y"] += th
                    b["max_w"] = max(b["max_w"], tw)
                    placed = True
                    break
            if not placed:
                bins.append({
                    "y": th,
                    "max_w": tw,
                    "shelves": [{"y": 0, "h": th, "x": tw}],
                    "items": [(item, 0, 0)],
                })

        for b in bins:
            if len(b["items"]) == 1:
                idx, bgr, mask, _, _ = b["items"][0][0]
                results[idx] = self.inpaint(bgr, mask)
                continue
            ch = ((b["y"] + ALIGN - 1) // ALIGN) * ALIGN
            cw = ((b["max_w"] + ALIGN - 1) // ALIGN) * ALIGN
            canvas_bgr = np.full((ch, cw, 3), 255, dtype=np.uint8)
            canvas_mask = np.zeros((ch, cw), dtype=np.float32)
            for (idx, bgr, mask, th, tw), x0, y0 in b["items"]:
                h, w = bgr.shape[:2]
                padded = cv2.copyMakeBorder(
                    bgr, gutter, gutter, gutter, gutter, cv2.BORDER_REPLICATE)
                canvas_bgr[y0:y0 + th, x0:x0 + tw] = padded
                canvas_mask[y0 + gutter:y0 + gutter + h,
                            x0 + gutter:x0 + gutter + w] = (np.asarray(mask) != 0).astype(np.float32)
            rgb = canvas_bgr[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
            out_rgb = self.run_rgb(rgb.transpose(2, 0, 1), canvas_mask[None])
            out_bgr = out_rgb.transpose(1, 2, 0)[:, :, ::-1] * 255.0
            for (idx, bgr, mask, _, _), x0, y0 in b["items"]:
                h, w = bgr.shape[:2]
                m_bool = np.asarray(mask) != 0
                patch = out_bgr[y0 + gutter:y0 + gutter + h, x0 + gutter:x0 + gutter + w]
                res = bgr.copy()
                res[m_bool] = np.clip(patch[m_bool] + 0.5, 0, 255).astype(np.uint8)
                results[idx] = res

        return results

