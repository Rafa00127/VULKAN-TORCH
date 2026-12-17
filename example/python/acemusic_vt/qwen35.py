"""Qwen3.5 layers in vulkantorch, shared by the language model, the DiT text encoders
and the DiT backbone.

Everything here follows ``transformers``' ``modeling_qwen3_5.py`` (the code the released
PyTorch reference runs):

* zero-centred RMSNorm (the stored weight has 1 added on load),
* gated full attention (``q_proj`` writes ``[query | gate]`` per head, ``attn * sigmoid(gate)``),
* GDN (GatedDeltaNet) linear-attention layers: depthwise causal conv -> gated delta rule ->
  RMSNormGated.  Full sequences use the chunked WY form with a Newton triangular inverse
  (validated to 4e-7 against ``torch_chunk_gated_delta_rule``); a single decode token uses
  the plain recurrence against a persistent float32 state.
* partial half-split RoPE over the first 64 of 256 head dims (ggml rope mode 2).

Tensor shapes are PyTorch order.  Per-head batched linear algebra uses the convention
``[H, rows, cols]``; helpers document each result's index order.
"""
import os
from dataclasses import dataclass, field

import numpy as np

import vulkantorch as vt

# F16 weights accumulate in F32 by default (GGML_PREC_F32 on MUL_MAT / FLASH_ATTN_EXT).
# ACEMUSIC_F32_ACC=0 selects the Vulkan default f16 accumulation instead.
F32_ACC = os.environ.get("ACEMUSIC_F32_ACC", "1").strip().lower() not in ("0", "false", "no", "off")


def set_acc(g):
    """Apply the accumulation-precision choice to a graph."""
    if F32_ACC:
        g.set_matmul_f32acc(True)


@dataclass
class Cfg:
    hidden: int = 2048
    intermediate: int = 6144
    heads: int = 8
    kv_heads: int = 2
    head_dim: int = 256
    layer_types: tuple = ()
    eps: float = 1e-6
    rope_theta: float = 1e7
    partial_rotary: float = 0.25
    lin_k_heads: int = 16
    lin_v_heads: int = 16
    lin_k_dim: int = 128
    lin_v_dim: int = 128
    conv_k: int = 4
    chunk: int = 64

    @property
    def rotary_dim(self):
        return max(int(self.head_dim * self.partial_rotary) // 2 * 2, 2)

    @property
    def key_dim(self):
        return self.lin_k_heads * self.lin_k_dim

    @property
    def value_dim(self):
        return self.lin_v_heads * self.lin_v_dim

    @property
    def conv_dim(self):
        return 2 * self.key_dim + self.value_dim


@dataclass
class Consts:
    """Small constant matrices shared by every graph (created once, device resident)."""
    chunk: int
    eye: object = None
    lcum: object = None
    mask_le: object = None
    mask_lt: object = None
    block_masks: list = field(default_factory=list)
    mem: object = None
    device: object = None


def make_consts(device, chunk=64):
    c = Consts(chunk=chunk, device=device)
    eye = np.eye(chunk, dtype=np.float32)
    lcum = np.tril(np.ones((chunk, chunk), dtype=np.float32))          # rows t, cols j: 1 if j<=t
    mask_le = lcum.copy()
    mask_lt = np.tril(np.ones((chunk, chunk), dtype=np.float32), -1)
    # lower-left sub-block selectors for the hierarchical (block-doubling) triangular inverse
    idx = np.arange(chunk)
    blocks = []
    b = 1
    while b < chunk:
        grp = idx // (2 * b)
        sel_r = ((idx // b) % 2 == 1)
        sel_c = ((idx // b) % 2 == 0)
        m = ((grp[:, None] == grp[None, :]) & sel_r[:, None] & sel_c[None, :]).astype(np.float32)
        blocks.append((b, m))
        b *= 2
    arrays = [eye, lcum, mask_le, mask_lt] + [m for _, m in blocks]
    total = sum(a.nbytes for a in arrays) + 4096
    c.mem = vt.Memory(device, total)
    c.eye = c.mem.tensor([chunk, chunk], eye.tobytes())
    c.lcum = c.mem.tensor([chunk, chunk], lcum.tobytes())
    c.mask_le = c.mem.tensor([chunk, chunk], mask_le.tobytes())
    c.mask_lt = c.mem.tensor([chunk, chunk], mask_lt.tobytes())
    c.block_masks = [(b, c.mem.tensor([chunk, chunk], m.tobytes())) for b, m in blocks]
    return c


# ---------------------------------------------------------------------------
# elementwise / norms
# ---------------------------------------------------------------------------

def softplus_t(x):
    """F.softplus(x) with the reference threshold 20 (beta=1)."""
    clamped = vt.clamp(x, -80.0, 20.0)
    base = vt.softplus(clamped)
    tail = vt.relu(vt.scale_bias(x, 1.0, -20.0))   # x - 20 where x > 20
    return vt.add(base, tail)


def rmsnorm(x, weight, eps):
    """weight is the zero-centred checkpoint weight plus one (folded on load)."""
    return vt.mul(vt.rms_norm(x, eps), weight)


def silu_mul(gate, up):
    return vt.mul(vt.silu(gate), up)


# ---------------------------------------------------------------------------
# per-head batched matrix helpers (PT [H, ...])
# ---------------------------------------------------------------------------

def mm_nt(A, B):
    """A [H,M,K], B [H,N,K] -> R [H,M,N] = A @ B^T."""
    r = vt.mul_mat(A, B)                  # PT [H, N, M]
    return vt.contiguous(r.transpose(1, 2))


def mm_nn(A, B):
    """A [H,M,K], B [H,K,N] -> R [H,M,N] = A @ B."""
    Bt = vt.contiguous(B.transpose(1, 2))  # [H,N,K]
    return mm_nt(A, Bt)


def outer_h(a_col, b_col):
    """a_col [H,M,1], b_col [H,N,1] -> R [H,N,M] with R[h,n,m] = a[h,m]*b[h,n].

    Note the result dims are (N, M) — the natural layout for the GDN state [H,V,K]
    fed with a = key [H,K,1] and b = delta [H,V,1].
    """
    return vt.mul_mat(a_col, b_col)


# ---------------------------------------------------------------------------
# full attention (Qwen3.5 gated attention)
# ---------------------------------------------------------------------------

def _qk_rope(xg, w, p, cfg, pos, T, heads):
    """q_proj output -> (query, gate) with zero-centred q_norm and partial RoPE.

    ``xg`` PT [T, heads*2*head_dim].  Returns query PT [T, heads, head_dim]
    (ne=[hd, heads, T], the layout ggml rope addresses by position) and gate
    PT [T, heads, head_dim].
    """
    hd = cfg.head_dim
    rd = cfg.rotary_dim
    q_stride = heads * 2 * hd
    # query: first hd of every 2*hd head block; gate: second hd
    q = vt.contiguous(vt.view_3d(xg, hd, heads, T, 2 * hd * 4, q_stride * 4, 0))  # PT [T, heads, hd]
    gate = vt.contiguous(vt.view_3d(xg, hd, heads, T, 2 * hd * 4, q_stride * 4, hd * 4))
    q = rmsnorm(q, w[p + "self_attn.q_norm.weight"], cfg.eps)
    q = vt.rope(q, pos, rd, 2, 0, cfg.rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
    return q, gate


def _kv_rope(xk, w, p, cfg, pos, T, kv_heads):
    hd = cfg.head_dim
    rd = cfg.rotary_dim
    k = vt.contiguous(vt.view_3d(xk, hd, kv_heads, T, hd * 4, kv_heads * hd * 4, 0))  # PT [T, kv, hd]
    k = rmsnorm(k, w[p + "self_attn.k_norm.weight"], cfg.eps)
    k = vt.rope(k, pos, rd, 2, 0, cfg.rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
    return k


def attn_seq(w, p, x, cfg, pos, mask, T, return_query=False):
    """Full attention over a whole sequence. x: PT [T, hidden].

    mask: F16 causal mask PT [T, T] (0 allowed / -inf) or None (non-causal).
    With ``return_query`` also returns the post-RoPE query PT [T, heads, hd] (the DiT
    refiner reads it).
    """
    hd = cfg.head_dim
    heads, kvh = cfg.heads, cfg.kv_heads
    qg = vt.linear(x, w[p + "self_attn.q_proj.weight"])       # [T, heads*2*hd]
    kp = vt.linear(x, w[p + "self_attn.k_proj.weight"])       # [T, kv*hd]
    vp = vt.linear(x, w[p + "self_attn.v_proj.weight"])
    q, gate = _qk_rope(qg, w, p, cfg, pos, T, heads)         # q PT [T, heads, hd]
    k = _kv_rope(kp, w, p, cfg, pos, T, kvh)
    v = vt.contiguous(vt.view_3d(vp, hd, T, kvh, kvh * hd * 4, hd * 4, 0))   # ne=[hd, T, kvh]
    # flash_attn wants q/k/v as ne=[hd, T, heads]: transpose the rope layout
    qf = vt.contiguous(q.transpose(0, 1))                    # PT [heads, T, hd]
    kf = vt.contiguous(k.transpose(0, 1))                    # PT [kvh, T, hd]
    attn = vt.flash_attn(qf, kf, v, mask, float(hd) ** -0.5, 0.0, 0.0)   # PT [T, heads, hd]
    y = vt.mul(attn, vt.sigmoid(gate))
    y = vt.reshape(vt.contiguous(y), [T, heads * hd])
    y = vt.linear(y, w[p + "self_attn.o_proj.weight"])
    return (y, q) if return_query else y


# ---------------------------------------------------------------------------
# GDN recurrence
# ---------------------------------------------------------------------------

def _slice_rows2(x, start, count, total_rows):
    """PT [rows, cols] -> rows [start, start+count) as a contiguous [count, cols]."""
    v = vt.view_2d(x, x.shape[1], count, x.shape[1] * 4, start * x.shape[1] * 4)
    return vt.contiguous(v)


def _l2norm_heads(x, K, scale):
    """x: PT [H, T, K] -> l2-normalised (eps 1e-6) and scaled by ``scale``."""
    # x ne=[K, T, H]; sum over ne0=K
    s = vt.sum_rows(vt.sqr(x))                       # ne=[1, T, H]
    s = vt.sqrt(vt.scale_bias(s, 1.0, 1e-6))
    y = vt.div(x, s)
    return y if scale == 1.0 else vt.scale(y, scale)


def gdn_seq(w, p, x, cfg, consts, T, return_query=False):
    """GDN layer over a full sequence (chunked WY form). x: PT [T, hidden] -> [T, hidden]."""
    C = consts.chunk
    H = cfg.lin_v_heads
    K = cfg.lin_k_dim
    V = cfg.lin_v_dim
    kd, vd = cfg.key_dim, cfg.value_dim
    conv_dim = cfg.conv_dim
    eps = cfg.eps

    mixed = vt.linear(x, w[p + "linear_attn.in_proj_qkv.weight"])   # [T, conv_dim]
    z = vt.linear(x, w[p + "linear_attn.in_proj_z.weight"])         # [T, value_dim]
    bproj = vt.linear(x, w[p + "linear_attn.in_proj_b.weight"])     # [T, H]
    aproj = vt.linear(x, w[p + "linear_attn.in_proj_a.weight"])     # [T, H]

    cw = w[p + "linear_attn.conv1d.weight"]                          # F32 [conv_dim, 1, K]
    conv = vt.conv1d_dw(mixed, cw, 1, 3, 1)                          # PT [T+3, conv_dim]
    conv = vt.contiguous(vt.view_2d(conv, conv_dim, T, conv_dim * 4, 0))  # first T rows
    mixed = vt.silu(conv)

    # per-head views: ne=[D, T, H] = PT [H, T, D]
    def heads_view(offset, dim):
        v = vt.view_3d(mixed, dim, T, H, conv_dim * 4, dim * 4, offset * 4)
        return vt.contiguous(v)

    q = heads_view(0, K)
    k = heads_view(kd, K)
    v = heads_view(2 * kd, V)
    q_raw = q
    q = _l2norm_heads(q, K, float(K) ** -0.5)
    k = _l2norm_heads(k, K, 1.0)

    # beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias)  (float32)
    beta_t = vt.sigmoid(bproj)                                       # [T, H]
    a_arg = vt.add(aproj, w[p + "linear_attn.dt_bias"])
    g_neg = vt.mul(softplus_t(a_arg), vt.exp(w[p + "linear_attn.A_log"]))   # [T,H] > 0
    g_t = vt.scale(g_neg, -1.0)
    beta = vt.contiguous(beta_t.transpose(0, 1))                     # [H, T]
    g = vt.contiguous(g_t.transpose(0, 1))                           # [H, T]

    # pad T to a whole number of chunks along the time axis
    Nc = (T + C - 1) // C
    pad = Nc * C - T
    if pad:
        q = vt.pad(q, 0, pad, 0, 0)      # ne=[K, T, H] -> pad ne1
        k = vt.pad(k, 0, pad, 0, 0)
        v = vt.pad(v, 0, pad, 0, 0)
        g = vt.pad(g, pad, 0)            # ne=[T, H] -> pad ne0
        beta = vt.pad(beta, pad, 0)
    Tpad = Nc * C

    def chunk3(t, ci, d):
        vv = vt.view_3d(t, d, C, H, d * 4, Tpad * d * 4, ci * C * d * 4)
        return vt.contiguous(vv)

    def chunk2(t, ci):
        vv = vt.view_2d(t, C, H, Tpad * 4, ci * C * 4)
        return vt.contiguous(vv)

    one = consts.eye  # PT [C, C]
    n_iter = int(np.ceil(np.log2(C))) if C > 1 else 0
    chunks = []
    for ci in range(Nc):
        qc = chunk3(q, ci, K)
        kc = chunk3(k, ci, K)
        vc = chunk3(v, ci, V)
        gch = chunk2(g, ci)              # [H, C]
        bch = chunk2(beta, ci)           # [H, C]

        gc = vt.mul_mat(consts.lcum, gch)     # cumsum over t: PT [H, C]
        # decay[t, j] = exp(gc[t] - gc[j]) for t >= j else 0
        g_col = vt.repeat(vt.reshape(gc, [H, 1, C]), [H, C, C])   # [h,t,j] = gc[j]
        g_row = vt.repeat(vt.reshape(gc, [H, C, 1]), [H, C, C])   # [h,t,j] = gc[t]
        diff = vt.clamp(vt.sub(g_row, g_col), -80.0, 0.0)
        decay = vt.mul(vt.exp(diff), consts.mask_le)

        bcol = vt.reshape(bch, [H, C, 1])
        kbeta = vt.mul(kc, bcol)                     # [H,C,K]
        vb = vt.mul(vc, bcol)                        # [H,C,V]
        kmat = mm_nt(kbeta, kc)                      # [H,C_t,C_j]
        lower = vt.mul(vt.mul(kmat, decay), consts.mask_lt)
        # (I + lower)^{-1} by hierarchical block doubling: at each level fill the
        # lower-left blocks of every 2b block with -X22 B21 X11.  Numerically stable
        # where a Newton series overflows once ||B|| > 1.
        Z = vt.repeat(one, [H, C, C])
        for _, bmask in consts.block_masks:
            b21 = vt.mul(lower, bmask)
            Z = vt.sub(Z, mm_nn(mm_nn(Z, b21), Z))
        value = mm_nn(Z, vb)                         # [H,C,V]
        expgc = vt.reshape(vt.exp(gc), [H, C, 1])
        kdec = mm_nn(Z, vt.mul(kbeta, expgc))        # [H,C,K]
        chunks.append((qc, kc, vc, value, kdec, decay, expgc, gc))

    # chunk-by-chunk recurrence with the running state S [H, V, K] (starts at zero)
    S = None
    outs = []
    for ci, (qc, kc, vc, value, kdec, decay, expgc, gc) in enumerate(chunks):
        attn2 = vt.mul(mm_nt(qc, kc), decay)                 # [H,C,C]
        if S is None:
            v_new = value
            attn_inter = None
        else:
            v_prime = mm_nt(kdec, S)                          # [H,C,V]
            v_new = vt.sub(value, v_prime)
            attn_inter = mm_nt(vt.mul(qc, expgc), S)          # [H,C,V]
        out_c = mm_nn(attn2, v_new)
        if attn_inter is not None:
            out_c = vt.add(out_c, attn_inter)
        outs.append(out_c)
        # state update
        g_last = vt.contiguous(vt.view_2d(gc, 1, H, C * 4, (C - 1) * 4))   # [H,1]
        decay_last = vt.reshape(vt.exp(g_last), [H, 1, 1])
        gl_exp = vt.repeat(g_last, [H, C])
        diff2 = vt.exp(vt.sub(gl_exp, gc))                     # [H,C] = exp(g_last-gc)
        kw = vt.mul(kc, vt.reshape(diff2, [H, C, 1]))          # [H,C,K]
        delta = mm_nn(vt.contiguous(kw.transpose(1, 2)), v_new)   # [H,K,V]
        delta = vt.contiguous(delta.transpose(1, 2))           # [H,V,K]
        term = delta if S is None else vt.add(vt.mul(S, decay_last), delta)
        S = term

    out = outs[0]
    for oc in outs[1:]:
        out = vt.concat(out, oc, 1)      # [H, Tpad, V]
    if pad:
        out = vt.view_3d(out, V, T, H, V * 4, Tpad * V * 4, 0)
    out = vt.contiguous(out)             # [H, T, V]
    out = vt.contiguous(out.transpose(0, 1))   # [T, H, V]

    # RMSNormGated: weight * rms(x) * silu(z)   (weight plain, gate in f32)
    out = rmsnorm(out, w[p + "linear_attn.norm.weight"], eps)
    z3 = vt.reshape(z, [T, H, V])
    out = vt.mul(out, vt.silu(z3))
    out = vt.reshape(vt.contiguous(out), [T, vd])
    y = vt.linear(out, w[p + "linear_attn.out_proj.weight"])
    if return_query:
        return y, q_raw
    return y


def gdn_chunk(w, p, x, cfg, consts, conv_state_view, rec_state_view):
    """One chunk (``consts.chunk`` tokens) of a GDN visit against a persistent state.

    ``x``: PT [C, hidden] with C == ``consts.chunk``.  ``conv_state_view`` PT
    [K-1, conv_dim] and ``rec_state_view`` PT [H, V, K] float32 hold the state entering
    the chunk and are updated in place (cpy) to the state leaving it.  Same chunked WY
    math as ``gdn_seq`` (one chunk), seeded with the incoming recurrent state; returns
    y PT [C, hidden].  This is what a batched causal prefill step runs instead of C
    calls to ``gdn_step``.
    """
    C = consts.chunk
    H = cfg.lin_v_heads
    K = cfg.lin_k_dim
    V = cfg.lin_v_dim
    kd, vd = cfg.key_dim, cfg.value_dim
    conv_dim = cfg.conv_dim
    kk = cfg.conv_k
    eps = cfg.eps

    mixed = vt.linear(x, w[p + "linear_attn.in_proj_qkv.weight"])   # [C, conv_dim]
    z = vt.linear(x, w[p + "linear_attn.in_proj_z.weight"])         # [C, value_dim]
    bproj = vt.linear(x, w[p + "linear_attn.in_proj_b.weight"])     # [C, H]
    aproj = vt.linear(x, w[p + "linear_attn.in_proj_a.weight"])     # [C, H]

    # depthwise causal conv over the cached K-1 columns plus the C new ones
    cw = w[p + "linear_attn.conv1d.weight"]
    joined = vt.concat(conv_state_view, mixed, 0)                   # [C + K-1, conv_dim]
    conv = vt.conv1d_dw(joined, cw, 1, 0, 1)                        # [C, conv_dim]
    mixed = vt.silu(conv)
    # keep the last K-1 rows of `joined` as the next conv window
    lastk = vt.contiguous(vt.view_2d(joined, conv_dim, kk - 1, conv_dim * 4, C * conv_dim * 4))
    vt.cpy(lastk, conv_state_view)

    # per-head views: ne=[D, C, H] = PT [H, C, D]
    def heads_view(offset, dim):
        v = vt.view_3d(mixed, dim, C, H, conv_dim * 4, dim * 4, offset * 4)
        return vt.contiguous(v)

    q = heads_view(0, K)
    k = heads_view(kd, K)
    v = heads_view(2 * kd, V)
    q = _l2norm_heads(q, K, float(K) ** -0.5)
    k = _l2norm_heads(k, K, 1.0)

    # beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias)  (float32)
    beta_t = vt.sigmoid(bproj)
    a_arg = vt.add(aproj, w[p + "linear_attn.dt_bias"])
    g_neg = vt.mul(softplus_t(a_arg), vt.exp(w[p + "linear_attn.A_log"]))
    g_t = vt.scale(g_neg, -1.0)
    beta = vt.contiguous(beta_t.transpose(0, 1))                     # [H, C]
    g = vt.contiguous(g_t.transpose(0, 1))                           # [H, C]

    # --- the single chunk, as in gdn_seq's chunk body ---
    gc = vt.mul_mat(consts.lcum, g)                                  # [H, C] cumsum
    g_col = vt.repeat(vt.reshape(gc, [H, 1, C]), [H, C, C])
    g_row = vt.repeat(vt.reshape(gc, [H, C, 1]), [H, C, C])
    diff = vt.clamp(vt.sub(g_row, g_col), -80.0, 0.0)
    decay = vt.mul(vt.exp(diff), consts.mask_le)                     # [H, C_t, C_j]

    bcol = vt.reshape(beta, [H, C, 1])
    kbeta = vt.mul(k, bcol)                                          # [H, C, K]
    vb = vt.mul(v, bcol)                                             # [H, C, V]
    kmat = mm_nt(kbeta, k)                                           # [H, C, C]
    lower = vt.mul(vt.mul(kmat, decay), consts.mask_lt)
    Z = vt.repeat(consts.eye, [H, C, C])
    for _, bmask in consts.block_masks:
        b21 = vt.mul(lower, bmask)
        Z = vt.sub(Z, mm_nn(mm_nn(Z, b21), Z))
    value = mm_nn(Z, vb)                                             # [H, C, V]
    expgc = vt.reshape(vt.exp(gc), [H, C, 1])
    kdec = mm_nn(Z, vt.mul(kbeta, expgc))                            # [H, C, K]
    attn2 = vt.mul(mm_nt(q, k), decay)                               # [H, C_t, C_j]

    # --- recurrence seeded with the incoming state S0 = rec_state_view [H, V, K] ---
    S0 = rec_state_view
    v_new = vt.sub(value, mm_nt(kdec, S0))                           # [H, C, V]
    out_c = vt.add(mm_nn(attn2, v_new), mm_nt(vt.mul(q, expgc), S0))

    g_last = vt.contiguous(vt.view_2d(gc, 1, H, C * 4, (C - 1) * 4))   # [H, 1]
    decay_last = vt.reshape(vt.exp(g_last), [H, 1, 1])
    diff2 = vt.exp(vt.sub(vt.repeat(g_last, [H, C]), gc))            # exp(g_last - gc)
    kw = vt.mul(k, vt.reshape(diff2, [H, C, 1]))                     # [H, C, K]
    delta = mm_nn(vt.contiguous(kw.transpose(1, 2)), v_new)          # [H, K, V]
    delta = vt.contiguous(delta.transpose(1, 2))                     # [H, V, K]
    vt.cpy(vt.add(vt.mul(S0, decay_last), delta), rec_state_view)

    out = vt.contiguous(out_c.transpose(0, 1))                       # [C, H, V]
    # RMSNormGated: weight * rms(x) * silu(z)
    out = rmsnorm(out, w[p + "linear_attn.norm.weight"], eps)
    z3 = vt.reshape(z, [C, H, V])
    out = vt.mul(out, vt.silu(z3))
    out = vt.reshape(vt.contiguous(out), [C, vd])
    return vt.linear(out, w[p + "linear_attn.out_proj.weight"])


def gdn_step(w, p, x, cfg, conv_state_view, rec_state_view):
    """One decode token of a GDN visit.

    ``x``: PT [1, hidden].  ``conv_state_view``: PT [K-1, conv_dim] (rows are the last K-1
    convolution columns, updated in place by cpy).  ``rec_state_view``: PT [H, V, K]
    float32, updated in place by cpy.
    Returns y PT [1, hidden].
    """
    H = cfg.lin_v_heads
    K = cfg.lin_k_dim
    V = cfg.lin_v_dim
    kd = cfg.key_dim
    conv_dim = cfg.conv_dim
    kk = cfg.conv_k
    eps = cfg.eps

    mixed = vt.linear(x, w[p + "linear_attn.in_proj_qkv.weight"])   # [1, conv_dim]
    z = vt.linear(x, w[p + "linear_attn.in_proj_z.weight"])         # [1, value_dim]
    bproj = vt.linear(x, w[p + "linear_attn.in_proj_b.weight"])     # [1, H]
    aproj = vt.linear(x, w[p + "linear_attn.in_proj_a.weight"])

    # depthwise causal conv over the K-1 cached columns plus the new one
    cw = w[p + "linear_attn.conv1d.weight"]
    joined = vt.concat(conv_state_view, mixed, 0)                   # [K, conv_dim]
    conv = vt.conv1d_dw(joined, cw, 1, 0, 1)                        # [1, conv_dim]
    mixed_out = vt.silu(conv)
    # shift the conv window: keep the last K-1 rows of `joined`
    lastk = vt.contiguous(vt.view_2d(joined, conv_dim, kk - 1, conv_dim * 4, conv_dim * 4))
    vt.cpy(lastk, conv_state_view)

    # per-head 2-D views [H, D] (T = 1)
    q = vt.contiguous(vt.view_3d(mixed_out, K, 1, H, conv_dim * 4, K * 4, 0))
    k = vt.contiguous(vt.view_3d(mixed_out, K, 1, H, conv_dim * 4, K * 4, kd * 4))
    v = vt.contiguous(vt.view_3d(mixed_out, V, 1, H, conv_dim * 4, V * 4, 2 * kd * 4))
    # drop the size-1 middle dim: PT [H, D]
    q = vt.reshape(q, [H, K])
    k = vt.reshape(k, [H, K])
    v = vt.reshape(v, [H, V])
    q = _l2norm_heads(vt.reshape(q, [H, 1, K]), K, float(K) ** -0.5)   # PT [H,1,K]
    k = _l2norm_heads(vt.reshape(k, [H, 1, K]), K, 1.0)
    q_vec = vt.contiguous(q)                                        # [H,1,K] ne=[K,1,H]
    k_vec = vt.contiguous(k)                                        # [H,1,K]
    k_col = vt.reshape(k_vec, [H, K, 1])                            # [H,K,1] ne=[1,K,H]
    v_vec = vt.reshape(v, [H, 1, V])                                # [H,1,V] ne=[V,1,H]

    beta = vt.sigmoid(vt.reshape(bproj, [H, 1, 1]))                 # [H,1,1]  (op node, not a view)
    a_arg = vt.add(aproj, w[p + "linear_attn.dt_bias"])
    g_neg = vt.mul(softplus_t(a_arg), vt.exp(w[p + "linear_attn.A_log"]))   # [1,H]
    decay = vt.exp(vt.scale(vt.reshape(g_neg, [H, 1, 1]), -1.0))

    S = rec_state_view                                              # [H, V, K]
    S_dec = vt.mul(S, decay)                                        # decay first (reference order)
    kv_mem = vt.mul_mat(S_dec, k_vec)                               # [H, 1, V]
    delta = vt.mul(vt.sub(v_vec, kv_mem), beta)                     # [H,1,V]
    dcol = vt.reshape(delta, [H, V, 1])
    outer = outer_h(k_col, dcol)                                    # [H, V, K]
    S_new = vt.add(S_dec, outer)
    vt.cpy(S_new, S)
    o = vt.mul_mat(S_new, q_vec)                                    # [H, 1, V]
    o3 = rmsnorm(o, w[p + "linear_attn.norm.weight"], eps)
    z3 = vt.reshape(z, [H, 1, V])
    o3 = vt.mul(o3, vt.silu(z3))
    o2 = vt.reshape(vt.contiguous(o3), [1, cfg.value_dim])
    return vt.linear(o2, w[p + "linear_attn.out_proj.weight"])


# ---------------------------------------------------------------------------
# layer / block
# ---------------------------------------------------------------------------

def layer_seq(w, p, li, x, cfg, pos, mask, T, gdn_consts, reverse_gdn=False, P=None):
    """One physical Qwen3.5 decoder layer over a full sequence.

    ``reverse_gdn``: DiT backbone runs odd GDN layers in reverse scan order
    (``layer(hidden[:, reverse])[:, reverse]``), which ``P`` (row-reversal [T,T]) does.
    """
    ltype = cfg.layer_types[li]
    lp = f"{p}layers.{li}."
    residual = x
    h = rmsnorm(x, w[lp + "input_layernorm.weight"], cfg.eps)
    if ltype == "linear_attention":
        if reverse_gdn:
            h_rev = vt.matmul(P, h)
            h = gdn_seq(w, lp, h_rev, cfg, gdn_consts, T)
            h = vt.matmul(P, h)
        else:
            h = gdn_seq(w, lp, h, cfg, gdn_consts, T)
    else:
        h = attn_seq(w, lp, h, cfg, pos, mask, T)
    x = vt.add(residual, h)
    residual = x
    h = rmsnorm(x, w[lp + "post_attention_layernorm.weight"], cfg.eps)
    h = vt.linear(silu_mul(vt.linear(h, w[lp + "mlp.gate_proj.weight"]),
                           vt.linear(h, w[lp + "mlp.up_proj.weight"])),
                  w[lp + "mlp.down_proj.weight"])
    return vt.add(residual, h)
