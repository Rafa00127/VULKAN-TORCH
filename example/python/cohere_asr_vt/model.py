"""Cohere Transcribe 2.0 (Cohere ASR v2) inference on vulkantorch.

FastConformer encoder (48 layers, 1280 wide, 8 heads x 160) with RMSNorm,
per-head QK RMSNorm, RoPE (split-half = ggml mode 2), SwiGLU FFNs, conformer
conv module; then a Lightweight Transformer decoder (8 layers, 1024 wide,
8 q heads / 4 kv heads x 128, QK RMSNorm, RoPE, GQA self-attention + 8-head
cross-attention over the projected encoder output; tied output head).

Word-level timestamps and forced alignment are provided by the CTC word
timestamp / word boundary heads (`alignment_logits`, `align.py`).
"""

from __future__ import annotations

import numpy as np

import vulkantorch as mt

# ------------------------------------------------------------------ constants
ENC_DIM = 1280
ENC_LAYERS = 48
ENC_HEADS = 8
ENC_HD = 160
ENC_INTER = 3840

DEC_DIM = 1024
DEC_LAYERS = 8
DEC_HEADS = 8
DEC_KV_HEADS = 4
DEC_HD = 128
DEC_INTER = 3072

VOCAB = 16384
RMS_EPS = 2.44140625e-10
ROPE_THETA = 10000.0
EOS_ID = 3
DECODER_START_ID = 13764
MAX_LEN = 512

# Fixed-graph decode buckets: the graph reads this many KV rows and masks the
# slots past the current position with -inf (exact same softmax weights as
# reading pos+1 rows, only the f32 reduction order differs).
DECODE_BUCKETS = (32, 64, 128, 256, 512)

N_MEL = 128
SUB_C = 256
SUB_K = 3
SUB_STRIDE = 2
SUB_PAD = 1

# Word timestamp (CTC) / word boundary alignment heads
ALIGN_TS_LAYER = 8            # encoder block whose output (before final norm) the CTC head reads
ALIGN_WB_LAYER = 24           # block read by the word boundary head
ALIGN_SUB = 8                 # subsampling factor: encoder frames <- spectrogram frames
ALIGN_HIDDEN = 256
ALIGN_VOCAB = 14965
ALIGN_CONV_K = 5
ALIGN_DILATIONS = (1, 2, 4, 8)
ALIGN_GROUP_EPS = 1e-5

ROPE_ARGS = (2, 0, ROPE_THETA, 1.0, 0.0, 1.0, 32.0, 1.0)  # mode=2 (split-half), n_ctx_orig, ...


def _rms_affine(x, weight, eps=RMS_EPS):
    return mt.mul(mt.rms_norm(x, eps), weight)


def _silu_swiglu(x, gate_w, gate_b, up_w, up_b, down_w, down_b):
    g = mt.add(mt.linear(x, gate_w), gate_b)
    u = mt.add(mt.linear(x, up_w), up_b)
    h = mt.mul(mt.silu(g), u)
    return mt.add(mt.linear(h, down_w), down_b)


def _swiglu_nobias(x, gate_w, up_w, down_w):
    g = mt.silu(mt.linear(x, gate_w))
    u = mt.linear(x, up_w)
    return mt.linear(mt.mul(g, u), down_w)


def _to_heads(x, T, n_heads, hd):
    """PT [T, n*HD] or [T, n, HD] -> PT [n, T, HD] (flash_attn layout)."""
    x = mt.reshape(x, [T, n_heads, hd, 1])
    x = mt.permute_pt(x, 1, 0, 2, 3)
    return mt.reshape(mt.contiguous(x), [n_heads, T, hd])


def _rope(x, pos, hd):
    return mt.rope(x, pos, hd, *ROPE_ARGS)


# =========================================================================
# Encoder
# =========================================================================

def subsample_geometry(t_mel, valid_frames):
    """Output heights and valid lengths after each of the 5 subsampler convs."""
    stages = []
    h = t_mel
    L = valid_frames
    for stride, pad, k in ((2, 1, 3), (2, 1, 3), (1, 0, 1), (2, 1, 3), (1, 0, 1)):
        h = (h + 2 * pad - k) // stride + 1
        if stride != 1:
            L = (L + 2 * pad - k) // stride + 1
        stages.append((h, L))
    return stages


def make_subsample_masks(t_mel, valid_frames):
    """Masks for the conv stages that need one: list of (stage_idx, mask [1,1,H,1] f32)."""
    out = []
    for i, (h, L) in enumerate(subsample_geometry(t_mel, valid_frames)):
        if L < h:
            m = np.zeros((1, 1, h, 1), dtype=np.float32)
            m[:, :, :L, :] = 1.0
            out.append((i, m))
    return out


def _conv2d_bias(x, w, b, oc):
    y = mt.conv2d(w, x, SUB_STRIDE, SUB_STRIDE, SUB_PAD, SUB_PAD, 1, 1)
    return mt.add(y, mt.reshape(b, [oc, 1, 1]))


def _conv2d_1x1_bias(x, w, b, oc):
    y = mt.conv2d(w, x, 1, 1, 0, 0, 1, 1)
    return mt.add(y, mt.reshape(b, [oc, 1, 1]))


def _conv2d_dw_bias(x, w, b, c):
    y = mt.conv2d_dw(w, x, SUB_STRIDE, SUB_STRIDE, SUB_PAD, SUB_PAD, 1, 1)
    return mt.add(y, mt.reshape(b, [c, 1, 1]))


def subsample(w, x, masks):
    """x: PT [1,1,T_mel,128] -> PT [T_enc, 1280]."""
    x = _conv2d_bias(x, w["pre.0.w"], w["pre.0.b"], SUB_C)
    if 0 in masks:
        x = mt.mul(x, masks[0])
    x = mt.silu(x)
    x = _conv2d_dw_bias(x, w["pre.2.w"], w["pre.2.b"], SUB_C)
    if 1 in masks:
        x = mt.mul(x, masks[1])
    x = _conv2d_1x1_bias(x, w["pre.3.w"], w["pre.3.b"], SUB_C)
    if 2 in masks:
        x = mt.mul(x, masks[2])
    x = mt.silu(x)
    x = _conv2d_dw_bias(x, w["pre.5.w"], w["pre.5.b"], SUB_C)
    if 3 in masks:
        x = mt.mul(x, masks[3])
    x = _conv2d_1x1_bias(x, w["pre.6.w"], w["pre.6.b"], SUB_C)
    if 4 in masks:
        x = mt.mul(x, masks[4])
    x = mt.silu(x)
    # x: PT [C=256, H=T_enc, W=16] -> PT [T_enc, C*16]
    c, t_enc, wd = x.shape  # [C, H, W]
    x = mt.permute_pt(x, 2, 1, 3, 0)  # PT [H, C, W, 1]
    x = mt.reshape(mt.contiguous(x), [t_enc, c * wd])
    return mt.add(mt.linear(x, w["pre.out.w"]), w["pre.out.b"])


def encoder_attention(w, p, x, T, pos, attn_mask=None):
    q = mt.linear(x, w[p + "attn.q.w"])
    k = mt.linear(x, w[p + "attn.k.w"])
    v = mt.linear(x, w[p + "attn.v.w"])
    q = mt.reshape(q, [T, ENC_HEADS, ENC_HD])
    k = mt.reshape(k, [T, ENC_HEADS, ENC_HD])
    v = mt.reshape(v, [T, ENC_HEADS, ENC_HD])
    q = mt.mul(mt.rms_norm(q, RMS_EPS), w[p + "attn.qn"])
    k = mt.mul(mt.rms_norm(k, RMS_EPS), w[p + "attn.kn"])
    q = _rope(q, pos, ENC_HD)
    k = _rope(k, pos, ENC_HD)
    qh = _to_heads(q, T, ENC_HEADS, ENC_HD)
    kh = _to_heads(k, T, ENC_HEADS, ENC_HD)
    vh = _to_heads(v, T, ENC_HEADS, ENC_HD)
    a = mt.flash_attn(qh, kh, vh, attn_mask, ENC_HD ** -0.5)
    a = mt.reshape(mt.contiguous(a), [T, ENC_HEADS * ENC_HD])
    return mt.add(mt.linear(a, w[p + "attn.o.w"]), w[p + "attn.o.b"])


def encoder_conv(w, p, x, valid_mask2=None):
    residual = x
    h = _rms_affine(x, w[p + "n.conv"])
    a = mt.add(mt.conv1d(h, w[p + "conv.pw1a.w"], 1, 0, 1), w[p + "conv.pw1a.b"])
    b = mt.add(mt.conv1d(h, w[p + "conv.pw1b.w"], 1, 0, 1), w[p + "conv.pw1b.b"])
    g = mt.mul(a, mt.sigmoid(b))
    if valid_mask2 is not None:
        # HF conv module zeroes fully-masked frames after the GLU, before depthwise conv
        g = mt.mul(g, valid_mask2)
    d = mt.add(mt.conv1d_dw(g, w[p + "conv.dw.w"], 1, 4, 1), w[p + "conv.dw.b"])
    d = mt.add(mt.mul(d, w[p + "conv.bn.scale"]), w[p + "conv.bn.shift"])
    d = mt.silu(d)
    d = mt.add(mt.conv1d(d, w[p + "conv.pw2.w"], 1, 0, 1), w[p + "conv.pw2.b"])
    return mt.add(residual, d)


def encoder_layer(w, L, x, T, pos, attn_mask=None, conv_mask=None):
    p = f"e{L}."
    residual = x
    h = _rms_affine(x, w[p + "n.ff1"])
    h = _silu_swiglu(h, w[p + "ff1.gate.w"], w[p + "ff1.gate.b"],
                     w[p + "ff1.up.w"], w[p + "ff1.up.b"],
                     w[p + "ff1.down.w"], w[p + "ff1.down.b"])
    x = mt.add(residual, mt.scale(h, 0.5))

    residual = x
    h = _rms_affine(x, w[p + "n.att"])
    h = encoder_attention(w, p, h, T, pos, attn_mask=attn_mask)
    x = mt.add(residual, h)

    x = encoder_conv(w, p, x, valid_mask2=conv_mask)

    residual = x
    h = _rms_affine(x, w[p + "n.ff2"])
    h = _silu_swiglu(h, w[p + "ff2.gate.w"], w[p + "ff2.gate.b"],
                     w[p + "ff2.up.w"], w[p + "ff2.up.b"],
                     w[p + "ff2.down.w"], w[p + "ff2.down.b"])
    x = mt.add(residual, mt.scale(h, 0.5))
    return x


def cross_kv(w, L, enc_proj, T_enc):
    p = f"d{L}.ca."
    k = mt.linear(enc_proj, w[p + "k.w"])
    k = mt.reshape(k, [T_enc, DEC_HEADS, DEC_HD])
    k = mt.mul(mt.rms_norm(k, RMS_EPS), w[p + "kn"])
    v = mt.linear(enc_proj, w[p + "v.w"])
    v = mt.reshape(v, [T_enc, DEC_HEADS, DEC_HD])
    kh = _to_heads(k, T_enc, DEC_HEADS, DEC_HD)
    vh = _to_heads(v, T_enc, DEC_HEADS, DEC_HD)
    return kh, vh


# =========================================================================
# Decoder (single-token step over a persistent KV cache)
# =========================================================================

class KVCache:
    """Self-attention KV cache: PT [DEC_LAYERS, DEC_KV_HEADS, MAX_LEN, DEC_HD] F32 each."""
    NB1 = DEC_HD * 4
    NB2 = NB1 * MAX_LEN
    NB3 = NB2 * DEC_KV_HEADS

    def __init__(self, device):
        n = DEC_LAYERS * DEC_KV_HEADS * MAX_LEN * DEC_HD
        self.mem = mt.Memory(device, 2 * n * 4)
        zeros = np.zeros(n, dtype=np.float32).tobytes()
        self.k = self.mem.tensor([DEC_LAYERS, DEC_KV_HEADS, MAX_LEN, DEC_HD], mt.F32, zeros)
        self.v = self.mem.tensor([DEC_LAYERS, DEC_KV_HEADS, MAX_LEN, DEC_HD], mt.F32, zeros)

    def layer_kv(self, L):
        return self.k, self.v


class CrossKV:
    """Projected encoder K/V (full attention over T_enc frames, invalid tail masked in decoder).

    Per-layer [8, T_enc, 128] F32; `valid_len` is the number of real encoder
    frames (when the conv subsampler emits one/two extra frames past the valid
    mel mask, the decoder cross-attention must mask those keys out).
    """

    def __init__(self, device, T_enc, valid_len=None):
        self.T_enc = T_enc
        self.valid_len = T_enc if valid_len is None else int(valid_len)
        n = 8 * T_enc * DEC_HD
        self.mem = mt.Memory(device, DEC_LAYERS * 2 * n * 4)
        self.leaves = []
        self.k = []
        self.v = []
        for L in range(DEC_LAYERS):
            kt = self.mem.tensor([DEC_HEADS, T_enc, DEC_HD])
            vt = self.mem.tensor([DEC_HEADS, T_enc, DEC_HD])
            self.k.append(kt)
            self.v.append(vt)
            self.leaves.append((kt, vt))


def pick_decode_bucket(needed):
    for b in DECODE_BUCKETS:
        if b >= needed:
            return b
    if needed <= MAX_LEN:
        return MAX_LEN
    raise ValueError(f"decode position {needed} exceeds MAX_LEN={MAX_LEN}")


def decoder_self_attention(w, p, h, T, pos_int, pos_tensor, cache, L,
                           mask=None, kv_len=None):
    q = mt.linear(h, w[p + "sa.q.w"])
    k = mt.linear(h, w[p + "sa.k.w"])
    v = mt.linear(h, w[p + "sa.v.w"])
    q = mt.reshape(q, [T, DEC_HEADS, DEC_HD])
    k = mt.reshape(k, [T, DEC_KV_HEADS, DEC_HD])
    v = mt.reshape(v, [T, DEC_KV_HEADS, DEC_HD])
    q = mt.mul(mt.rms_norm(q, RMS_EPS), w[p + "sa.qn"])
    k = mt.mul(mt.rms_norm(k, RMS_EPS), w[p + "sa.kn"])
    q = _rope(q, pos_tensor, DEC_HD)
    k = _rope(k, pos_tensor, DEC_HD)
    qh = _to_heads(q, T, DEC_HEADS, DEC_HD)
    kh = _to_heads(k, T, DEC_KV_HEADS, DEC_HD)
    vh = _to_heads(v, T, DEC_KV_HEADS, DEC_HD)

    # write new row(s) at `pos_tensor` (I32 input; T=1)
    kdst = mt.view_3d(cache.k, DEC_HD, MAX_LEN, DEC_KV_HEADS,
                      KVCache.NB1, KVCache.NB2, L * KVCache.NB3)
    vdst = mt.view_3d(cache.v, DEC_HD, MAX_LEN, DEC_KV_HEADS,
                      KVCache.NB1, KVCache.NB2, L * KVCache.NB3)
    mt.set_rows(kdst, kh, pos_tensor)
    mt.set_rows(vdst, vh, pos_tensor)

    Lk = kv_len if kv_len is not None else pos_int + T
    kf = mt.view_3d(cache.k, DEC_HD, Lk, DEC_KV_HEADS,
                    KVCache.NB1, KVCache.NB2, L * KVCache.NB3)
    vf = mt.view_3d(cache.v, DEC_HD, Lk, DEC_KV_HEADS,
                    KVCache.NB1, KVCache.NB2, L * KVCache.NB3)
    a = mt.flash_attn(qh, kf, vf, mask, DEC_HD ** -0.5)
    a = mt.reshape(mt.contiguous(a), [T, DEC_HEADS * DEC_HD])
    return mt.linear(a, w[p + "sa.o.w"])


def decoder_cross_attention(w, p, h, T, enc_kv, mask=None):
    ck, cv = enc_kv
    q = mt.linear(h, w[p + "ca.q.w"])
    q = mt.reshape(q, [T, DEC_HEADS, DEC_HD])
    q = mt.mul(mt.rms_norm(q, RMS_EPS), w[p + "ca.qn"])
    qh = _to_heads(q, T, DEC_HEADS, DEC_HD)
    a = mt.flash_attn(qh, ck, cv, mask, DEC_HD ** -0.5)
    a = mt.reshape(mt.contiguous(a), [T, DEC_HEADS * DEC_HD])
    return mt.linear(a, w[p + "ca.o.w"])


def decoder_layer(w, L, x, T, pos_int, pos_tensor, cache, enc_kv,
                  mask=None, kv_len=None, enc_mask=None):
    p = f"d{L}."
    residual = x
    h = _rms_affine(x, w[p + "n.self"])
    h = decoder_self_attention(w, p, h, T, pos_int, pos_tensor, cache, L,
                               mask=mask, kv_len=kv_len)
    x = mt.add(residual, h)

    residual = x
    h = _rms_affine(x, w[p + "n.cross"])
    h = decoder_cross_attention(w, p, h, T, enc_kv, mask=enc_mask)
    x = mt.add(residual, h)

    residual = x
    h = _rms_affine(x, w[p + "n.ff"])
    h = _swiglu_nobias(h, w[p + "ff.gate.w"], w[p + "ff.up.w"], w[p + "ff.down.w"])
    x = mt.add(residual, h)
    return x


class _DecoderStepGraph:
    """One captured, statically allocated single-token decoder graph for a KV bucket.

    Graph inputs per step: token id (i32 [1]), position (i32 [1], also the KV
    cache row for set_rows), and an F32 additive mask [1, bucket] cast to F16
    inside the graph (0 for rows <= pos, -inf past pos). The K/V views read the
    fixed prefix [0, bucket) of the persistent cache; the masked slots contribute
    exactly 0 to the softmax.
    """

    def __init__(self, model, bucket, cache):
        self.bucket = bucket
        w = model.w
        cross = model._cross
        g = model._new_graph()
        g.enter()
        ids = g.input_i32([1], np.zeros(1, np.int32).tobytes())
        pos_in = g.input_i32([1], np.zeros(1, np.int32).tobytes())
        mask_in = g.input([1, bucket], np.zeros(bucket, np.float32).tobytes())
        mask_t = mt.cast(mask_in, mt.F16)
        enc_mask_t = None
        self.enc_mask_in = None
        if cross.valid_len < cross.T_enc:
            em = np.zeros((1, cross.T_enc), dtype=np.float32)
            em[:, cross.valid_len:] = -np.inf
            self.enc_mask_in = g.input([1, cross.T_enc], em.tobytes())
            enc_mask_t = mt.cast(self.enc_mask_in, mt.F16)
        x = mt.get_rows(w["d.embed"], ids)
        x = mt.reshape(x, [1, DEC_DIM])
        for L in range(DEC_LAYERS):
            x = decoder_layer(w, L, x, 1, 0, pos_in, cache,
                              (cross.k[L], cross.v[L]), mask=mask_t, kv_len=bucket,
                              enc_mask=enc_mask_t)
        x = _rms_affine(x, w["d.norm"])
        logits = mt.linear(x, w["d.embed"])
        logits.mark_output()
        g.exit()
        g.alloc_static()
        self.g = g
        self.ids = ids
        self.pos = pos_in
        self.mask_in = mask_in
        self.logits = logits


def _masked_group_norm(x, mask2, T, count):
    """CohereAsrV2MaskedGroupNorm(1, 256, eps=1e-5) on PT [T, 256] with mask2 PT [T, 1]."""
    xm = mt.mul(x, mask2)
    s1 = mt.sum_rows(xm)                            # [T, 1]
    total = mt.sum_rows(mt.reshape(s1, [T]))        # scalar
    mean = mt.scale(total, 1.0 / count)
    d = mt.sub(x, mean)
    sq = mt.mul(d, d)
    sqm = mt.mul(sq, mask2)
    q1 = mt.sum_rows(sqm)
    qtotal = mt.sum_rows(mt.reshape(q1, [T]))
    var = mt.scale(qtotal, 1.0 / count)
    den = mt.sqrt(mt.scale_bias(var, 1.0, ALIGN_GROUP_EPS))
    return mt.div(d, den)


# =========================================================================
# Model driver
# =========================================================================

class CohereAsrModel:
    def __init__(self, runtime, device, weights, verbose=False, f32acc=False):
        self.rt = runtime
        self.dev = device
        self.w = weights.w
        self.verbose = verbose
        # Force f32 accumulation in F16-weight matmuls (GGML_PREC_F32 -> Vulkan
        # coopmat f32acc instead of the default f16acc). F16 weights + f32acc
        # matches the f32 reference output on real audio (see sharing_docs), at
        # ~the same speed as f16acc; the single-token decode matvecs already
        # accumulate in f32, so only encoder / alignment prefill change.
        self.f32acc = bool(f32acc)
        self._cross = None
        self._cross_feats_key = None
        self._align_hidden = None     # (h_ts, h_wb, Memory) when encoded with alignment=True
        self._dec_cache = {}          # bucket -> _DecoderStepGraph
        self._dec_cache_ref = None    # (CrossKV, KVCache) the cache belongs to

    def _new_graph(self):
        g = mt.Graph(self.rt, self.dev)
        if self.f32acc:
            g.set_matmul_f32acc(True)
        return g

    def encode(self, features: np.ndarray, mel_mask: np.ndarray, trace_layers=None,
               alignment=False):
        """Run the encoder (+ bridge + cross-attn K/V precompute) once.

        features: [T_mel, 128] fp32 (already normalized/masked)
        mel_mask: [T_mel] 0/1 int (valid mel frames)
        trace_layers: optional iterable of encoder layer indices to expose; also
                      accepts 'subsampler', 'enc_out', 'enc_proj'.
        alignment: also copy block 8 and block 24 outputs into persistent leaves
                   so `alignment_logits()` can compute word timestamps.
        Returns dict of traced numpy arrays (if trace_layers) else None.
        """
        t_mel, n_mel = features.shape
        assert n_mel == N_MEL, f"expected {N_MEL} mel bins, got {n_mel}"
        valid_frames = int(np.asarray(mel_mask).sum())
        stages = subsample_geometry(t_mel, valid_frames)
        t_enc = stages[-1][0]
        valid_enc = stages[-1][1]
        masks = dict(make_subsample_masks(t_mel, valid_frames))

        w = self.w
        rt = self.rt
        cross = CrossKV(self.dev, t_enc, valid_len=valid_enc)
        trace = set() if trace_layers is None else set(trace_layers)
        dbg_tensors = {}
        align_mem = None
        h_ts = h_wb = None
        if alignment:
            align_mem = mt.Memory(self.dev, 2 * t_enc * ENC_DIM * 4 + 64)
            h_ts = align_mem.tensor([t_enc, ENC_DIM])
            h_wb = align_mem.tensor([t_enc, ENC_DIM])

        g = self._new_graph()
        g.enter()
        x_in = g.input([1, 1, t_mel, n_mel], np.ascontiguousarray(features, dtype=np.float32).tobytes())
        mask_in = {}
        for idx, m in masks.items():
            mask_in[idx] = g.input(list(m.shape), m.tobytes())
        pos = g.input_i32([t_enc], np.arange(t_enc, dtype=np.int32).tobytes())

        # Encoder padding masks: only needed when the conv subsampler emits more
        # frames than the valid mel mask maps to (e.g. 1001 mel frames -> 126
        # conv frames but only 125 valid ones). The last invalid frames must be
        # masked out of bidirectional attention, the conv module input, and the
        # decoder's cross-attention keys (exactly as transformers does).
        attn_mask_t = None
        conv_mask_t = None
        if valid_enc < t_enc:
            am = np.zeros((t_enc, t_enc), dtype=np.float32)
            am[:, valid_enc:] = -np.inf
            am_in = g.input([t_enc, t_enc], am.tobytes())
            attn_mask_t = mt.cast(am_in, mt.F16)
            cm = np.zeros((t_enc, 1), dtype=np.float32)
            cm[:valid_enc, 0] = 1.0
            conv_mask_t = g.input([t_enc, 1], cm.tobytes())

        h = subsample(w, x_in, mask_in)
        if "subsampler" in trace:
            dbg_tensors["subsampler"] = h
            h.mark_output()
        for L in range(ENC_LAYERS):
            h = encoder_layer(w, L, h, t_enc, pos,
                              attn_mask=attn_mask_t, conv_mask=conv_mask_t)
            if alignment:
                if L == ALIGN_TS_LAYER:
                    mt.cpy(h, h_ts)
                elif L == ALIGN_WB_LAYER:
                    mt.cpy(h, h_wb)
            if L in trace:
                dbg_tensors[f"enc_layer_{L:02d}"] = h
                h.mark_output()
        h = _rms_affine(h, w["enc.norm"])
        if "enc_out" in trace:
            dbg_tensors["enc_out"] = h
            h.mark_output()
        enc_proj = mt.linear(h, w["d.bridge"])
        if "enc_proj" in trace:
            dbg_tensors["enc_proj"] = enc_proj
            enc_proj.mark_output()
        for L in range(DEC_LAYERS):
            kh, vh = cross_kv(w, L, enc_proj, t_enc)
            kh = mt.contiguous(kh)
            vh = mt.contiguous(vh)
            mt.cpy(kh, cross.k[L])
            mt.cpy(vh, cross.v[L])
        g.exit()
        g.compute()

        self._cross = cross
        self._cross_t_enc = t_enc
        self._align_hidden = (h_ts, h_wb, align_mem) if alignment else None
        self._dec_cache = {}          # cross K/V changed: old captured graphs are stale
        self._dec_cache_ref = None
        out = None
        if trace is not None:
            out = {k: v.numpy().copy() for k, v in dbg_tensors.items()}
        return out

    def alignment_logits(self, features: np.ndarray, mel_mask: np.ndarray, trace_layers=None):
        """Word timestamp (CTC) logits [T_enc, 14965] and word boundary logits [T_mel, 2].

        Requires a prior `encode(features, mel_mask, alignment=True)` on the same
        clip. `trace_layers` may contain 'ts', 'proj', 'block0'..'block3', 'wb'
        to also return those intermediate tensors (pt [T, C] layout).
        """
        if self._align_hidden is None:
            raise RuntimeError("encode(..., alignment=True) must be called before alignment_logits()")
        h_ts, h_wb, _ = self._align_hidden
        w = self.w
        rt = self.rt
        feats = np.ascontiguousarray(features, dtype=np.float32)
        t_mel = feats.shape[0]
        mask = np.asarray(mel_mask, dtype=np.float32).reshape(-1)
        if mask.shape[0] != t_mel:
            raise ValueError(f"mel_mask length {mask.shape[0]} != features frames {t_mel}")
        valid = int(mask.sum())
        t_enc = h_ts.shape[0]
        trace = set() if trace_layers is None else set(trace_layers)
        dbg = {}

        g = self._new_graph()
        g.enter()
        feats_in = g.input([t_mel, N_MEL], feats.tobytes())
        mask_in = g.input([t_mel], mask.tobytes())
        mask2 = mt.reshape(mask_in, [t_mel, 1])

        # ---- word timestamp (CTC) head: Conv1d(1280, 14965, k=1) on block 8
        ts = mt.add(mt.linear(h_ts, w["align.ts.w"]), w["align.ts.b"])
        if "ts" in trace:
            dbg["word_timestamp_logits"] = ts
            ts.mark_output()

        # ---- word boundary head projector: block 24 -> 256 + subframes, + mel conv
        enc_p = mt.add(mt.linear(h_wb, w["align.enc_proj.w"]), w["align.enc_proj.b"])
        p3 = mt.repeat(mt.reshape(enc_p, [t_enc, 1, ALIGN_HIDDEN]),
                       [t_enc, ALIGN_SUB, ALIGN_HIDDEN])
        s3 = mt.repeat(mt.reshape(w["align.sub"], [1, ALIGN_SUB, ALIGN_HIDDEN]),
                       [t_enc, ALIGN_SUB, ALIGN_HIDDEN])
        flat = mt.reshape(mt.contiguous(mt.add(p3, s3)), [t_enc * ALIGN_SUB, ALIGN_HIDDEN])
        rows = t_enc * ALIGN_SUB
        if rows > t_mel:
            flat = mt.contiguous(mt.view_2d(flat, ALIGN_HIDDEN, t_mel, ALIGN_HIDDEN * 4, 0))
        elif rows < t_mel:
            flat = mt.pad(flat, 0, t_mel - rows, 0, 0)
        mel_p = mt.add(mt.conv1d(feats_in, w["align.mel_proj.w"], 1, 2, 1), w["align.mel_proj.b"])
        proj = mt.add(flat, mel_p)
        if "proj" in trace:
            dbg["projector"] = proj
            proj.mark_output()

        # ---- word boundary head blocks (masked GroupNorm + dilated conv + gelu + pw)
        x = proj
        count = float(valid * ALIGN_HIDDEN)
        for i, dil in enumerate(ALIGN_DILATIONS):
            p = f"align.blk{i}."
            xn = _masked_group_norm(x, mask2, t_mel, count)
            h = mt.add(mt.mul(xn, w[p + "norm.w"]), w[p + "norm.b"])
            h = mt.mul(h, mask2)
            h = mt.add(mt.conv1d(h, w[p + "conv.w"], 1, 2 * dil, dil), w[p + "conv.b"])
            h = mt.gelu_erf(h)
            h = mt.add(mt.conv1d(h, w[p + "pw.w"], 1, 0, 1), w[p + "pw.b"])
            x = mt.add(x, h)
            if f"block{i}" in trace:
                dbg[f"block{i}"] = x
                x.mark_output()

        wb = mt.add(mt.conv1d(x, w["align.out.w"], 1, 0, 1), w["align.out.b"])
        wb = mt.mul(wb, mask2)
        if "wb" in trace:
            dbg["word_boundary_logits"] = wb
            wb.mark_output()
        g.exit()
        g.compute()

        out = {
            "word_timestamp_logits": ts.numpy().copy(),
            "word_boundary_logits": wb.numpy().copy(),
        }
        if trace_layers is not None:
            for k, v in dbg.items():
                out[k] = v.numpy().copy()
        return out

    def decoder_step_cached(self, token_id, pos, cache):
        """Fixed-graph single-token decoder step (bucket + -inf mask).

        Returns (next_token_id, logits float32 array [16384]).
        The graph for a bucket is captured + statically allocated once, then
        replayed with set_input + compute_static.
        """
        if self._cross is None:
            raise RuntimeError("encode() must be called before decoder_step_cached()")
        if self._dec_cache_ref is not None and \
                (self._dec_cache_ref[0] is not self._cross or self._dec_cache_ref[1] is not cache):
            self._dec_cache = {}
        self._dec_cache_ref = (self._cross, cache)

        bucket = pick_decode_bucket(pos + 1)
        ent = self._dec_cache.get(bucket)
        if ent is None:
            ent = _DecoderStepGraph(self, bucket, cache)
            self._dec_cache[bucket] = ent
        ent.g.set_input(ent.ids, np.array([token_id], dtype=np.int32).tobytes())
        ent.g.set_input(ent.pos, np.array([pos], dtype=np.int32).tobytes())
        m = np.full(bucket, -np.inf, dtype=np.float32)
        m[:pos + 1] = 0.0
        ent.g.set_input(ent.mask_in, m.tobytes())
        ent.g.compute_static()
        logits = np.frombuffer(ent.logits.to_bytes(), dtype=np.float32).copy()
        nid = int(logits.reshape(-1).argmax())
        return nid, logits

    def decoder_step(self, token_id, pos, cache, trace_layers=None):
        """One decoder token at absolute position `pos` (0-based).

        Writes K/V at cache row `pos`, attends over rows [0, pos] (no mask needed).
        Returns (next_token_id, traced_dict_or_None).
        """
        if self._cross is None:
            raise RuntimeError("encode() must be called before decoder_step()")
        w = self.w
        rt = self.rt
        cross = self._cross
        dbg = {}
        trace = set()
        want_norm = False
        want_logits = False
        for t in (trace_layers or () if trace_layers is not None else ()):
            if isinstance(t, int):
                trace.add(t)
            elif isinstance(t, str) and t.startswith("dec_layer_"):
                trace.add(int(t.split("_")[-1]))
            elif t == "dec_norm":
                want_norm = True
            elif t == "logits":
                want_logits = True

        g = self._new_graph()
        g.enter()
        ids = g.input_i32([1], np.array([token_id], dtype=np.int32).tobytes())
        pos_in = g.input_i32([1], np.array([pos], dtype=np.int32).tobytes())
        enc_mask_t = None
        if cross.valid_len < cross.T_enc:
            em = np.zeros((1, cross.T_enc), dtype=np.float32)
            em[:, cross.valid_len:] = -np.inf
            em_in = g.input([1, cross.T_enc], em.tobytes())
            enc_mask_t = mt.cast(em_in, mt.F16)

        x = mt.get_rows(w["d.embed"], ids)
        x = mt.reshape(x, [1, DEC_DIM])
        for L in range(DEC_LAYERS):
            x = decoder_layer(w, L, x, 1, pos, pos_in, cache,
                              (cross.k[L], cross.v[L]), enc_mask=enc_mask_t)
            if L in trace:
                dbg[f"dec_layer_{L:02d}"] = x
                x.mark_output()
        x = _rms_affine(x, w["d.norm"])
        if want_norm:
            dbg["dec_norm"] = x
            x.mark_output()
        logits = mt.linear(x, w["d.embed"])  # tied output head: [1, 16384]
        if trace_layers is not None:
            # Debug/trace path: keep argmax out of the graph. With ARGMAX (which
            # the scheduler splits onto another subgraph) the allocator does not
            # keep the other marked intermediates alive, and every traced tensor
            # reads back the last buffer. We just argmax the host logits instead.
            logits.mark_output()
            nxt = None
        else:
            nxt = mt.argmax(logits)
        g.exit()
        g.compute()

        if trace_layers is not None:
            traced = {k: v.numpy().copy() for k, v in dbg.items()}
            logits_np = logits.numpy().copy()
            if want_logits:
                traced["logits"] = logits_np
            nid = int(logits_np.reshape(-1).argmax())
            return nid, traced

        nid = int(nxt.numpy().reshape(-1)[-1])
        return nid, None
