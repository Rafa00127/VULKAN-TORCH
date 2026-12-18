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
    return vt.swiglu_split(gate, up)


def mlp_block(w, lp, h):
    """SwiGLU MLP, using fused gate_up weight when present."""
    gu_w = w.get(lp + "mlp.gate_up.weight")
    if gu_w is not None:
        gu = vt.linear(h, gu_w)
        inter = gu.shape[-1] // 2
        T = 1 if len(gu.shape) == 1 else gu.shape[0]
        gate = vt.view_2d(gu, inter, T, 2 * inter * 4, 0)
        up = vt.view_2d(gu, inter, T, 2 * inter * 4, inter * 4)
        if T > 1:
            gate = vt.contiguous(gate)
            up = vt.contiguous(up)
        return vt.linear(vt.swiglu_split(gate, up), w[lp + "mlp.down_proj.weight"])
    return vt.linear(vt.swiglu_split(vt.linear(h, w[lp + "mlp.gate_proj.weight"]),
                                     vt.linear(h, w[lp + "mlp.up_proj.weight"])),
                     w[lp + "mlp.down_proj.weight"])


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
    """x: PT [..., K] -> l2-normalised (eps 1e-6) and scaled by ``scale``."""
    y = vt.l2_norm(x, 1e-6)
    return y if scale == 1.0 else vt.scale(y, scale)


def make_zero_gdn_state(device, cfg):
    """Device-resident zero state [H, V, K] F32 for full-sequence GDN."""
    shape = [cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim]
    nbytes = cfg.lin_v_heads * cfg.lin_v_dim * cfg.lin_k_dim * 4
    mem = vt.Memory(device, nbytes + 64)
    t = mem.tensor(shape, bytes(nbytes))
    return mem, t


def _gdn_projections(w, p, x, cfg, T):
    """Project x [T, hidden] -> (mixed [T, conv_dim], z [T, vd], bproj [T, H], aproj [T, H])."""
    all_w = w.get(p + "linear_attn.in_proj_all.weight")
    if all_w is not None:
        cd = cfg.conv_dim
        vd = cfg.value_dim
        H = cfg.lin_v_heads
        tot = cd + vd + 2 * H
        proj = vt.linear(x, all_w)
        mixed = vt.view_2d(proj, cd, T, tot * 4, 0)
        z = vt.view_2d(proj, vd, T, tot * 4, cd * 4)
        bproj = vt.view_2d(proj, H, T, tot * 4, (cd + vd) * 4)
        aproj = vt.view_2d(proj, H, T, tot * 4, (cd + vd + H) * 4)
        if T > 1:
            mixed = vt.contiguous(mixed)
            z = vt.contiguous(z)
            bproj = vt.contiguous(bproj)
            aproj = vt.contiguous(aproj)
        return mixed, z, bproj, aproj
    mixed = vt.linear(x, w[p + "linear_attn.in_proj_qkv.weight"])
    z = vt.linear(x, w[p + "linear_attn.in_proj_z.weight"])
    bproj = vt.linear(x, w[p + "linear_attn.in_proj_b.weight"])
    aproj = vt.linear(x, w[p + "linear_attn.in_proj_a.weight"])
    return mixed, z, bproj, aproj


def _gdn_core(w, p, mixed_in, z, bproj, aproj, cfg, T, state_in, *, write_state_dst=None, return_query=False):
    """Native ggml_gated_delta_net + l2_norm + rms_norm_gated core for any T >= 1."""
    H = cfg.lin_v_heads
    K = cfg.lin_k_dim
    V = cfg.lin_v_dim
    kd, vd = cfg.key_dim, cfg.value_dim
    conv_dim = cfg.conv_dim
    eps = cfg.eps

    # Slice q/k/v directly in PT [T, H, D] (ggml ne=[D, H, T]) — zero transpose.
    q_raw = vt.view_3d(mixed_in, K, H, T, K * 4, conv_dim * 4, 0)
    k_raw = vt.view_3d(mixed_in, K, H, T, K * 4, conv_dim * 4, kd * 4)
    v_raw = vt.view_3d(mixed_in, V, H, T, V * 4, conv_dim * 4, 2 * kd * 4)
    if T > 1:
        q_raw = vt.contiguous(q_raw)
        k_raw = vt.contiguous(k_raw)
        v_raw = vt.contiguous(v_raw)

    # gated_delta_net multiplies output by 1/sqrt(K) internally, so feed unit L2-normalized q and k.
    q = vt.reshape(vt.l2_norm(q_raw, 1e-6), [1, T, H, K])
    k = vt.reshape(vt.l2_norm(k_raw, 1e-6), [1, T, H, K])
    v = vt.reshape(v_raw, [1, T, H, V])

    beta = vt.reshape(vt.sigmoid(bproj), [1, T, H, 1])
    a_arg = vt.add(aproj, w[p + "linear_attn.dt_bias"])
    g_neg = vt.mul(softplus_t(a_arg), vt.exp(w[p + "linear_attn.A_log"]))
    g_val = vt.reshape(vt.scale(g_neg, -1.0), [1, T, H, 1])

    gdn = vt.gated_delta_net(q, k, v, g_val, beta, state_in)
    # gdn ne=[V*H, T + V]: first T rows are output [T, H, V], next V rows are state [H, V, K].
    out = vt.view_3d(gdn, V, H, T, V * 4, H * V * 4, 0)
    if write_state_dst is not None:
        new_state = vt.view_3d(gdn, K, V, H, K * 4, K * V * 4, T * H * V * 4)
        vt.cpy(new_state, write_state_dst)

    z3 = vt.reshape(z, [T, H, V])
    out = vt.rms_norm_gated(out, w[p + "linear_attn.norm.weight"], z3, eps)
    out = vt.reshape(out, [T, vd])
    y = vt.linear(out, w[p + "linear_attn.out_proj.weight"])
    if return_query:
        return y, q_raw
    return y


def gdn_seq(w, p, x, cfg, zero_state, T, return_query=False):
    """GDN layer over a full sequence via native Vulkan gated_delta_net. x: PT [T, hidden] -> [T, hidden].

    With ``return_query=True`` also returns the pre-L2-norm query PT [T, H, K] (for DiT refiners).
    """
    conv_dim = cfg.conv_dim
    mixed, z, bproj, aproj = _gdn_projections(w, p, x, cfg, T)

    cw = w[p + "linear_attn.conv1d.weight"]                          # F32 [conv_dim, 1, K]
    conv = vt.conv1d_dw(mixed, cw, 1, 3, 1)                          # PT [T+3, conv_dim]
    conv = vt.contiguous(vt.view_2d(conv, conv_dim, T, conv_dim * 4, 0))
    mixed = vt.silu(conv)

    return _gdn_core(w, p, mixed, z, bproj, aproj, cfg, T, zero_state, return_query=return_query)


def gdn_chunk(w, p, x, cfg, consts, conv_state_view, rec_state_view):
    """One chunk (C tokens) of a GDN visit against persistent conv & recurrent states."""
    C = consts.chunk if hasattr(consts, "chunk") else int(consts)
    conv_dim = cfg.conv_dim
    kk = cfg.conv_k

    mixed, z, bproj, aproj = _gdn_projections(w, p, x, cfg, C)

    cw = w[p + "linear_attn.conv1d.weight"]
    joined = vt.concat(conv_state_view, mixed, 0)                   # [C + K-1, conv_dim]
    conv = vt.conv1d_dw(joined, cw, 1, 0, 1)                        # [C, conv_dim]
    mixed = vt.silu(conv)
    lastk = vt.contiguous(vt.view_2d(joined, conv_dim, kk - 1, conv_dim * 4, C * conv_dim * 4))
    vt.cpy(lastk, conv_state_view)

    return _gdn_core(w, p, mixed, z, bproj, aproj, cfg, C, rec_state_view, write_state_dst=rec_state_view)


def gdn_step(w, p, x, cfg, conv_state_view, rec_state_view):
    """One decode token of a GDN visit via native Vulkan gated_delta_net."""
    conv_dim = cfg.conv_dim
    kk = cfg.conv_k

    mixed, z, bproj, aproj = _gdn_projections(w, p, x, cfg, 1)

    cw = w[p + "linear_attn.conv1d.weight"]
    joined = vt.concat(conv_state_view, mixed, 0)                   # [K, conv_dim]
    conv = vt.conv1d_dw(joined, cw, 1, 0, 1)                        # [1, conv_dim]
    mixed_out = vt.silu(conv)
    lastk = vt.contiguous(vt.view_2d(joined, conv_dim, kk - 1, conv_dim * 4, conv_dim * 4))
    vt.cpy(lastk, conv_state_view)

    return _gdn_core(w, p, mixed_out, z, bproj, aproj, cfg, 1, rec_state_view, write_state_dst=rec_state_view)


# ---------------------------------------------------------------------------
# layer / block
# ---------------------------------------------------------------------------

def layer_seq(w, p, li, x, cfg, pos, mask, T, gdn_state, reverse_gdn=False, rev_ids=None):
    """One physical Qwen3.5 decoder layer over a full sequence.

    ``reverse_gdn``: DiT backbone runs odd GDN layers in reverse scan order via
    ``vt.get_rows(h, rev_ids)`` (O(T*H) gather instead of an O(T^2*H) matmul).
    """
    ltype = cfg.layer_types[li]
    lp = f"{p}layers.{li}."
    residual = x
    h = rmsnorm(x, w[lp + "input_layernorm.weight"], cfg.eps)
    if ltype == "linear_attention":
        if reverse_gdn:
            h_rev = vt.get_rows(h, rev_ids)
            h = gdn_seq(w, lp, h_rev, cfg, gdn_state, T)
            h = vt.get_rows(h, rev_ids)
        else:
            h = gdn_seq(w, lp, h, cfg, gdn_state, T)
    else:
        h = attn_seq(w, lp, h, cfg, pos, mask, T)
    x = vt.add(residual, h)
    residual = x
    h = rmsnorm(x, w[lp + "post_attention_layernorm.weight"], cfg.eps)
    h = mlp_block(w, lp, h)
    return vt.add(residual, h)
