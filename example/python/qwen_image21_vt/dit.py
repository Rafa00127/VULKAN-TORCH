"""Qwen-Image 2.1 32-layer single-stream DiT on VulkanTorch with F16 Prefix KV Cache.

Matches ComfyUI comfy/ldm/qwen_image21/model.py:
  - 32 Transformer blocks: dim=4096, 32 heads x 128, SwiGLU MLP (hidden=12288, fused gate_up)
  - 192 Q8_0 linear weights (~59 TFLOPS on RX 7900 XTX), 73 BF16 weights converted at load time
    (1D norms -> F32, 2D linear projections -> F16 for 4.3x faster coopmat1 GEMM)
  - Fused Vulkan kernels throughout: `adaln_mod`, `rms_norm_rope_pe`, `FA_COOPMAT1_FA2`,
    `swiglu`, `gated_residual`, and `F16` Prefix KV Cache + static graph replay across all denoising steps!
"""

import gc
import json
import math
import struct
from typing import Dict, List, Optional, Tuple
import numpy as np
import vulkantorch as vt


def _bf16_bytes_to_f32(raw: bytes, shape: List[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(shape)


def timestep_embedding_np(t_values: np.ndarray, dim: int = 256,
                          max_period: float = 10000.0, time_factor: float = 1000.0) -> np.ndarray:
    """Exact match to comfy/ldm/flux/layers.py::timestep_embedding."""
    t = np.asarray(t_values, dtype=np.float32) * time_factor
    half = dim // 2
    freqs = np.exp(-math.log(max_period) * np.arange(half, dtype=np.float32) / half)
    args = t[:, None] * freqs[None, :]
    emb = np.concatenate([np.cos(args), np.sin(args)], axis=-1)
    if dim % 2:
        emb = np.concatenate([emb, np.zeros((emb.shape[0], 1), dtype=np.float32)], axis=-1)
    return np.ascontiguousarray(emb, dtype=np.float32)


def embed_nd_cos_sin(ids: np.ndarray, axes_dim: Tuple[int, int, int] = (16, 56, 56),
                     theta: float = 10000.0) -> np.ndarray:
    """Compute [N, D/2, 2] (cos, sin) table matching Flux EmbedND + apply_rope1 (NORMAL interleaved pairs)."""
    parts = []
    for k, d in enumerate(axes_dim):
        assert d % 2 == 0
        scale = np.linspace(0.0, (d - 2) / d, d // 2, dtype=np.float64)
        omega = 1.0 / (theta ** scale)
        ang = ids[:, k:k + 1].astype(np.float64) * omega[None, :]
        parts.append(ang)
    ang_all = np.concatenate(parts, axis=-1)  # [N, 64]
    pe = np.stack([np.cos(ang_all), np.sin(ang_all)], axis=-1).astype(np.float32)
    return np.ascontiguousarray(pe)  # [N, 64, 2]


def build_sequence_layout(txt_len: int, ref_shapes: List[Tuple[int, int]],
                          image_slots: List[int], target_h: int, target_w: int):
    """Build exact 3D RoPE coordinates and prefix block-causal mask matching QwenImage21.build_sequence.

    Returns:
      prefix_pe:   [prefix_len, 64, 2] float32
      target_pe:   [target_h*target_w, 64, 2] float32
      prefix_mask: [prefix_len, prefix_len] float16 (0.0 allowed, -inf masked)
      prefix_ops:  list of ('txt', start, end) or ('ref', ref_idx) describing prefix token order
    """
    slots = (list(image_slots) + [txt_len] * len(ref_shapes))[:len(ref_shapes)]
    bounds = [0] + slots + [txt_len]

    prefix_ids: List[np.ndarray] = []
    prefix_segments: List[Tuple[int, int, bool]] = []  # (start, end, is_causal_txt)
    prefix_ops: List[Tuple] = []

    pos = 0
    length = 0
    all_imgs = list(enumerate(ref_shapes)) + [(-1, (target_h, target_w))]
    target_ids = None

    for (start, end), (img_idx, (h, w)) in zip(zip(bounds[:-1], bounds[1:]), all_imgs):
        n = end - start
        if n > 0:
            t_ids = np.broadcast_to(np.arange(pos, pos + n, dtype=np.float32)[:, None], (n, 3)).copy()
            prefix_ids.append(t_ids)
            prefix_segments.append((length, length + n, True))
            prefix_ops.append(("txt", start, end))
            pos += n
            length += n

        hh = np.arange(h, dtype=np.float32) - (h - h // 2) + 0.5 * (h % 2 - target_h % 2)
        ww = np.arange(w, dtype=np.float32) - (w - w // 2) + 0.5 * (w % 2 - target_w % 2)
        tt = np.full((h, w), float(pos), dtype=np.float32)
        h_grid = np.broadcast_to(hh[:, None], (h, w))
        w_grid = np.broadcast_to(ww[None, :], (h, w))
        img_ids = np.stack([tt, h_grid, w_grid], axis=-1).reshape(h * w, 3)

        if img_idx >= 0:
            prefix_ids.append(img_ids)
            prefix_segments.append((length, length + h * w, False))
            prefix_ops.append(("ref", img_idx))
            pos += max(h, w)
            length += h * w
        else:
            target_ids = img_ids

    prefix_len = length
    if prefix_len > 0:
        prefix_pe = embed_nd_cos_sin(np.concatenate(prefix_ids, axis=0))
        mask = np.full((prefix_len, prefix_len), -np.inf, dtype=np.float16)
        for s_start, s_end, is_causal in prefix_segments:
            if is_causal:
                for r in range(s_start, s_end):
                    mask[r, :r + 1] = 0.0
            else:
                mask[s_start:s_end, :s_end] = 0.0
    else:
        prefix_pe = np.zeros((0, 64, 2), dtype=np.float32)
        mask = np.zeros((0, 0), dtype=np.float16)

    target_pe = embed_nd_cos_sin(target_ids)
    return prefix_pe, target_pe, mask, prefix_ops


class PrefixKVCache:
    """Device-resident F16 KV Cache across all 32 DiT layers for one sampling run.

    Allocates full `[H, prefix_len + target_len, D]` F16 buffers when `zero_copy=True`,
    so prefix K/V live in `[:, :prefix_len, :]` and each denoising step writes target K/V
    directly into `[:, prefix_len:, :]` via `vt.cpy` with zero per-step `concat`!
    """

    def __init__(self, prefix_len: int, target_len: int, num_layers: int, num_heads: int,
                 head_dim: int, dev: vt.Device, zero_copy: bool = True):
        self.prefix_len = prefix_len
        self.target_len = target_len
        self.zero_copy = zero_copy
        self.alloc_len = (prefix_len + target_len) if zero_copy else prefix_len
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.k: List[vt.Tensor] = []
        self.v: List[vt.Tensor] = []
        self._mems: List[vt.Memory] = []

        if self.alloc_len <= 0:
            return

        # Allocate in chunks <= 1 GiB to stay well under Vulkan maxStorageBufferRange
        per_tensor = num_heads * self.alloc_len * head_dim * 2  # F16
        per_layer = ((per_tensor + 15) & ~15) * 2 + 32
        chunk_cap = 1 << 30
        layers_per_chunk = max(1, chunk_cap // per_layer)
        for start in range(0, num_layers, layers_per_chunk):
            cnt = min(layers_per_chunk, num_layers - start)
            mem = vt.Memory(dev, cnt * per_layer)
            self._mems.append(mem)
            for _ in range(cnt):
                self.k.append(mem.tensor([num_heads, self.alloc_len, head_dim], vt.F16, b""))
                self.v.append(mem.tensor([num_heads, self.alloc_len, head_dim], vt.F16, b""))


class QwenImage21DiT:
    """Qwen-Image 2.1 DiT with exact F16 Prefix KV Cache and static graph replay."""

    NUM_LAYERS = 32
    INNER_DIM = 4096
    NUM_HEADS = 32
    HEAD_DIM = 128
    IN_CHANNELS = 64
    OUT_CHANNELS = 64
    EPS = 1e-6

    def __init__(self, model_path: str, rt: vt.Runtime, f32acc: bool = True,
                 fa_f16acc: bool = False):
        self.rt = rt
        self.dev = rt.gpu()
        self.f32acc = f32acc
        self.fa_f16acc = fa_f16acc
        self.gf = None
        self.w: Dict[str, vt.Tensor] = {}
        self.w_scales: Dict[str, vt.Tensor] = {}
        self.w_rot: Dict[str, int] = {}
        self._extra_mems: List[vt.Memory] = []
        if model_path.lower().endswith(".safetensors"):
            self._load_safetensors(model_path)
        else:
            self.gf = vt.GgufFile(model_path, self.dev, 1 << 30)
            self._load_weights()

        # Cached static target-step graph for the active sampling session
        self._step_graph: Optional[vt.Graph] = None
        self._step_key = None
        self._step_inputs = None
        self._step_out = None
        self._prefix_cache: Optional[PrefixKVCache] = None

    def _load_safetensors(self, sf_path: str):
        """Load INT8 ConvRot (or BF16) Qwen-Image 2.1 DiT directly from .safetensors into chunked GPU arenas."""
        with open(sf_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_off = 8 + hlen
            hdr.pop("__metadata__", None)

            # Parse comfy_quant metadata (e.g. {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})
            quant_meta: Dict[str, dict] = {}
            for k, info in hdr.items():
                if k.endswith(".comfy_quant"):
                    lo, hi = info["data_offsets"]
                    f.seek(data_off + lo)
                    prefix = k[:-len(".comfy_quant")]
                    try:
                        quant_meta[prefix] = json.loads(f.read(hi - lo).decode("utf-8"))
                    except Exception:
                        quant_meta[prefix] = {}

            # Plan tensor items in file order for sequential reads, grouped into <= 1 GiB GPU arenas
            items = []
            for k, info in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                if k.endswith(".comfy_quant") or k.endswith(".comfy_attention.config"):
                    continue
                dt = info["dtype"]
                shape = list(info["shape"])
                lo, hi = info["data_offsets"]
                if dt == "I8":
                    dst_dt = vt.I8
                    dst_shape = shape
                    nbytes = hi - lo
                elif dt == "F32":
                    dst_dt = vt.F32
                    dst_shape = [int(np.prod(shape))] if k.endswith(".weight_scale") else shape
                    nbytes = hi - lo
                elif dt == "BF16":
                    if len(shape) == 1:
                        dst_dt = vt.F32
                        dst_shape = shape
                        nbytes = int(np.prod(shape)) * 4
                    else:
                        dst_dt = vt.F16
                        dst_shape = shape
                        nbytes = int(np.prod(shape)) * 2
                else:
                    raise ValueError(f"Unsupported safetensors dtype {dt} for {k}")
                items.append((k, dt, shape, lo, hi, dst_dt, dst_shape, nbytes))

            chunk_cap = 1 << 30
            chunks = []
            cur, cur_bytes = [], 0
            for it in items:
                aligned = (it[7] + 255) & ~255
                if cur and cur_bytes + aligned > chunk_cap:
                    chunks.append((cur, cur_bytes))
                    cur, cur_bytes = [], 0
                cur.append(it)
                cur_bytes += aligned
            if cur:
                chunks.append((cur, cur_bytes))

            for chunk_items, chunk_bytes in chunks:
                mem = vt.Memory(self.dev, chunk_bytes + 4096)
                self._extra_mems.append(mem)
                for k, dt, shape, lo, hi, dst_dt, dst_shape, _ in chunk_items:
                    f.seek(data_off + lo)
                    raw = f.read(hi - lo)
                    if dt == "I8":
                        t = mem.tensor(dst_shape, vt.I8, raw)
                        k_clean = k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k
                        self.w[k_clean] = t
                        prefix = k_clean[:-len(".weight")] if k_clean.endswith(".weight") else k_clean
                        qm = quant_meta.get(prefix, quant_meta.get("model.diffusion_model." + prefix, {}))
                        self.w_rot[k_clean] = int(qm.get("convrot_groupsize", 256)) if qm.get("convrot", False) else 0
                    elif dt == "F32":
                        t = mem.tensor(dst_shape, vt.F32, raw)
                        k_clean = k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k
                        if k_clean.endswith(".weight_scale"):
                            w_key = k_clean[:-len(".weight_scale")] + ".weight"
                            self.w_scales[w_key] = t
                        else:
                            if k_clean == "txt_in.text_norm.weight":
                                arr = np.frombuffer(raw, dtype=np.float32).copy()
                                if float(np.mean(arr)) < 0.5:
                                    arr = arr + 1.0
                                t = mem.tensor(dst_shape, vt.F32, arr.tobytes())
                            self.w[k_clean] = t
                    elif dt == "BF16":
                        k_clean = k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k
                        arr = _bf16_bytes_to_f32(raw, shape)
                        if len(shape) == 1:
                            if k_clean == "txt_in.text_norm.weight" and float(np.mean(arr)) < 0.5:
                                arr = arr + 1.0
                            self.w[k_clean] = mem.tensor(dst_shape, vt.F32, np.ascontiguousarray(arr, dtype=np.float32).tobytes())
                        else:
                            self.w[k_clean] = mem.tensor(dst_shape, vt.F16, np.ascontiguousarray(arr, dtype=np.float16).tobytes())

    def _linear(self, x: vt.Tensor, weight_key: str) -> vt.Tensor:
        if weight_key in self.w_scales:
            return vt.int8_linear(x, self.w[weight_key], self.w_scales[weight_key], None, self.w_rot[weight_key], False)
        return vt.linear(x, self.w[weight_key])

    def _load_weights(self):
        for raw_name in self.gf.names():
            name = raw_name[len("model.diffusion_model."):] if raw_name.startswith("model.diffusion_model.") else raw_name
            tname = self.gf.type_name(raw_name)
            shape = self.gf.shape(raw_name)
            if name == "txt_in.text_norm.weight":
                # ZeroCenteredRMSNorm: official/ComfyUI weights store (scale - 1.0) with mean ~ 0;
                # add 1.0 safely regardless of whether the GGUF stores it as bf16, f16, or f32.
                arr = self.gf.tensor(raw_name, dtype=vt.F32).numpy()
                if float(np.mean(arr)) < 0.5:
                    arr = arr + 1.0
                mem = vt.Memory(self.dev, arr.nbytes)
                self._extra_mems.append(mem)
                self.w[name] = mem.tensor(list(arr.shape), vt.F32, np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            elif len(shape) == 1 and tname in ("bf16", "f16"):
                # 1D norm/bias weight -> F32 (Vulkan elementwise MUL/ADD expects F32)
                self.w[name] = self.gf.tensor(raw_name, dtype=vt.F32)
            elif tname == "bf16":
                # 2D BF16 linear weight -> F16 (fast CoopMat GEMM vs scalar BF16)
                self.w[name] = self.gf.tensor(raw_name, dtype=vt.F16)
            else:
                # Keep native quantized tensors (Q4_K_M / Q5_K_M / Q4_0 / Q6_K / Q8_0 / F16 / F32)
                self.w[name] = self.gf.tensor(raw_name)

    def _build_modulation(self, t_emb: vt.Tensor) -> Tuple[vt.Tensor, vt.Tensor, vt.Tensor, vt.Tensor, vt.Tensor]:
        """Compute (temb, scale1, gate1, scale2, gate2) for a single timestep [1, 256]."""
        temb = vt.linear(
            vt.silu(vt.linear(t_emb, self.w["time_text_embed.timestep_embedder.linear_1.weight"])),
            self.w["time_text_embed.timestep_embedder.linear_2.weight"],
        )  # [1, 4096]
        mod = vt.linear(vt.silu(temb), self.w["modulation.1.weight"])  # [1, 16384]
        d = self.INNER_DIM
        s1 = vt.contiguous(vt.view_1d(mod, d, 0 * d * 4))
        g1 = vt.tanh(vt.contiguous(vt.view_1d(mod, d, 1 * d * 4)))
        s2 = vt.contiguous(vt.view_1d(mod, d, 2 * d * 4))
        g2 = vt.tanh(vt.contiguous(vt.view_1d(mod, d, 3 * d * 4)))
        return temb, s1, g1, s2, g2

    def _project_prefix_tokens(self, context: np.ndarray, ref_latents: List[np.ndarray],
                               prefix_ops: List[Tuple]) -> np.ndarray:
        """Compute initial prefix hidden states [prefix_len, 4096] via txt_in and img_in."""
        # Project context [T_txt, 4096] through TextProjection
        ctx_2d = np.ascontiguousarray(context[0] if context.ndim == 3 else context, dtype=np.float32)
        g = vt.Graph(self.rt)
        g.set_matmul_f32acc(self.f32acc)
        with g:
            c_in = g.input(list(ctx_2d.shape), ctx_2d)
            c_n = vt.mul(vt.rms_norm(c_in, self.EPS), self.w["txt_in.text_norm.weight"])
            txt_proj = vt.linear(
                vt.gelu(vt.linear(c_n, self.w["txt_in.in_layer.weight"])),
                self.w["txt_in.out_layer.weight"],
            )
            ref_projs = []
            for r in ref_latents:
                # r: [1, 64, rh, rw] -> [rh*rw, 64]
                r4 = r[0] if r.ndim == 4 else r
                r_tok = np.ascontiguousarray(r4.reshape(self.IN_CHANNELS, -1).T, dtype=np.float32)
                ri = g.input(list(r_tok.shape), r_tok)
                ref_projs.append(vt.linear(ri, self.w["img_in.weight"]))
            g.output(txt_proj, *ref_projs)
        g.compute()

        txt_np = txt_proj.numpy()
        ref_nps = [rp.numpy() for rp in ref_projs]

        parts = []
        for op in prefix_ops:
            if op[0] == "txt":
                parts.append(txt_np[op[1]:op[2]])
            else:
                parts.append(ref_nps[op[1]])
        return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    def prepare_session(self, context: np.ndarray, ref_latents: List[np.ndarray],
                        image_slots: List[int], target_h: int, target_w: int,
                        enable_fbcache: bool = False) -> dict:
        """Precompute F16 Prefix KV Cache once and build reusable static target-step graph.

        Call once per condition (for CFG=1, once per image; for CFG>1, once for pos & once for neg).
        Returns a session dict that can be passed to `predict_step(session, x_latent, sigma)`.
        """
        txt_len = context.shape[1] if context.ndim == 3 else context.shape[0]
        ref_shapes = [(r.shape[-2], r.shape[-1]) for r in ref_latents]
        prefix_pe, target_pe, prefix_mask, prefix_ops = build_sequence_layout(
            txt_len, ref_shapes, image_slots, target_h, target_w
        )
        prefix_len = prefix_pe.shape[0]
        target_len = target_h * target_w
        total_len = prefix_len + target_len
        # Use zero-copy in-place KV cache up to 16384 total tokens (~8.5 GB F16 across 32L);
        # above that (e.g. 2K multi-ref), fall back to prefix-only KV + concat to keep peak VRAM bounded.
        zero_copy = (total_len <= 16384)
        kv_cache = PrefixKVCache(prefix_len, target_len, self.NUM_LAYERS, self.NUM_HEADS,
                                 self.HEAD_DIM, self.dev, zero_copy=zero_copy)

        d_row_bytes = self.HEAD_DIM * 2  # F16 stride along seq dim

        def qkv_proj_from_h(h_in: vt.Tensor, s_mod: vt.Tensor, bp: str, seq_len: int):
            qk = f"{bp}.attn.to_q.weight"
            kk = f"{bp}.attn.to_k.weight"
            vk = f"{bp}.attn.to_v.weight"
            if qk in self.w_scales:
                # Fused AdaLN-Mod + ConvRot H256 + dynamic INT8 row-quantize shared across Q, K, V!
                # Emit V directly in F16 (halves DRAM traffic before F16 KV-cache copy).
                xn_q = vt.adaln_mod_quantize_row_i8(h_in, s_mod, s_mod, 0, self.EPS, self.w_rot[qk])
                q = vt.int8_gemm(xn_q, self.w[qk], self.w_scales[qk], None, None, False).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
                k = vt.int8_gemm(xn_q, self.w[kk], self.w_scales[kk], None, None, False).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
                v = vt.int8_gemm(xn_q, self.w[vk], self.w_scales[vk], None, None, True).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
                return q, k, v
            xn = vt.adaln_mod(h_in, s_mod, s_mod, 0, self.EPS)
            q = vt.linear(xn, self.w[qk]).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
            k = vt.linear(xn, self.w[kk]).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
            v = vt.linear(xn, self.w[vk]).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
            return q, k, v

        def mlp_from_h(h_in: vt.Tensor, s_mod: vt.Tensor, bp: str) -> vt.Tensor:
            guk = f"{bp}.img_mlp.gate_up.weight"
            ok  = f"{bp}.img_mlp.out.weight"
            if guk in self.w_scales and ok in self.w_scales:
                # Fused AdaLN+ConvRot -> F16 gate_up (halves 402MB->201MB!) -> Fused SwiGLU+ConvRot -> out!
                xn2_q = vt.adaln_mod_quantize_row_i8(h_in, s_mod, s_mod, 0, self.EPS, self.w_rot[guk])
                gate_up = vt.int8_gemm(xn2_q, self.w[guk], self.w_scales[guk], None, None, True)
                mid_q = vt.swiglu_quantize_row_i8(gate_up, self.w_rot[ok])
                return vt.int8_gemm(mid_q, self.w[ok], self.w_scales[ok], None, None, False)
            xn2 = vt.adaln_mod(h_in, s_mod, s_mod, 0, self.EPS)
            return self._linear(vt.swiglu(self._linear(xn2, guk)), ok)

        # 1. Run one-shot Prefix Pass (with t = 0 modulation) to populate F16 Prefix KV Cache!
        if prefix_len > 0:
            prefix_hidden_np = self._project_prefix_tokens(context, ref_latents, prefix_ops)
            t0_emb_np = timestep_embedding_np(np.array([0.0], dtype=np.float32))
            scale = self.HEAD_DIM ** -0.5

            g_pre = vt.Graph(self.rt, max_nodes=8192)
            g_pre.set_matmul_f32acc(self.f32acc and not self.fa_f16acc)
            with g_pre:
                h_pre = g_pre.input([prefix_len, self.INNER_DIM], prefix_hidden_np)
                pe_pre = g_pre.input([prefix_len, self.HEAD_DIM // 2, 2], prefix_pe)
                mask_pre = g_pre.input_f16([prefix_len, prefix_len], prefix_mask)
                t0_in = g_pre.input([1, 256], t0_emb_np)
                _, s1, g1, s2, g2 = self._build_modulation(t0_in)

                copies = []
                for i in range(self.NUM_LAYERS):
                    bp = f"transformer_blocks.{i}"
                    q, k, v = qkv_proj_from_h(h_pre, s1, bp, prefix_len)

                    q = vt.rms_norm_rope_pe(q, self.w[f"{bp}.attn.norm_q.weight"], pe_pre, self.EPS, True, False)
                    k_f16 = vt.rms_norm_rope_pe(k, self.w[f"{bp}.attn.norm_k.weight"], pe_pre, self.EPS, True, True)
                    v_perm = vt.permute_pt(v, 0, 2, 1, 3)

                    # Persist F16 K & V directly into prefix slice [:prefix_len] of kv_cache
                    if zero_copy:
                        k_pre_dst = vt.view_3d(kv_cache.k[i], self.HEAD_DIM, prefix_len, self.NUM_HEADS,
                                               d_row_bytes, kv_cache.alloc_len * d_row_bytes, 0)
                        v_pre_dst = vt.view_3d(kv_cache.v[i], self.HEAD_DIM, prefix_len, self.NUM_HEADS,
                                               d_row_bytes, kv_cache.alloc_len * d_row_bytes, 0)
                    else:
                        k_pre_dst = kv_cache.k[i]
                        v_pre_dst = kv_cache.v[i]

                    ck = vt.cpy(k_f16, k_pre_dst)
                    cv = vt.cpy(v_perm, v_pre_dst)
                    copies.append(ck)
                    copies.append(cv)

                    # Last layer doesn't need attention/MLP for prefix tokens (only K/V are used by target!)
                    if i < self.NUM_LAYERS - 1:
                        # For flash_attn in prefix pass, read contiguous v_f16 (when zero_copy, v_pre_dst is strided)
                        if zero_copy:
                            v_c = vt.contiguous(v_perm)
                            v_f16 = v_c if v_c.dtype == vt.F16 else vt.cast(v_c, vt.F16)
                        else:
                            v_f16 = cv
                        attn = vt.flash_attn(q, k_f16, v_f16, mask_pre, scale).reshape(prefix_len, self.INNER_DIM)
                        attn_out = self._linear(attn, f"{bp}.attn.to_out.0.weight")
                        h_pre = vt.gated_residual(h_pre, attn_out, g1, g1, 0)

                        mlp = mlp_from_h(h_pre, s2, bp)
                        h_pre = vt.gated_residual(h_pre, mlp, g2, g2, 0)

                g_pre.output(*copies)
            g_pre.compute()
            # Release prefix graph VRAM before allocating the static target-step graph
            del g_pre, copies, h_pre, pe_pre, mask_pre, t0_in, prefix_hidden_np, s1, g1, s2, g2
            del q, k, v, k_f16, v_perm, ck, cv
            gc.collect()

        # 2. Build reusable static Vulkan graph(s) for ALL denoising steps (target tokens ONLY!)
        pe_tgt_mem = vt.Memory(self.dev, target_pe.nbytes)
        pe_tgt_t = pe_tgt_mem.tensor(list(target_pe.shape), vt.F32, target_pe.tobytes())

        scale = self.HEAD_DIM ** -0.5

        def run_target_block(g_cur: vt.Graph, h: vt.Tensor, i: int,
                             s1: vt.Tensor, g1: vt.Tensor, s2: vt.Tensor, g2: vt.Tensor) -> vt.Tensor:
            bp = f"transformer_blocks.{i}"
            q, k, v = qkv_proj_from_h(h, s1, bp, target_len)

            q = vt.rms_norm_rope_pe(q, self.w[f"{bp}.attn.norm_q.weight"], pe_tgt_t, self.EPS, True, False)
            k_f16 = vt.rms_norm_rope_pe(k, self.w[f"{bp}.attn.norm_k.weight"], pe_tgt_t, self.EPS, True, True)
            v_perm = vt.permute_pt(v, 0, 2, 1, 3)

            if zero_copy:
                k_tgt_dst = vt.view_3d(kv_cache.k[i], self.HEAD_DIM, target_len, self.NUM_HEADS,
                                       d_row_bytes, kv_cache.alloc_len * d_row_bytes, prefix_len * d_row_bytes)
                v_tgt_dst = vt.view_3d(kv_cache.v[i], self.HEAD_DIM, target_len, self.NUM_HEADS,
                                       d_row_bytes, kv_cache.alloc_len * d_row_bytes, prefix_len * d_row_bytes)
                ck = vt.cpy(k_f16, k_tgt_dst)
                cv = vt.cpy(v_perm, v_tgt_dst)
                g_cur.output(ck, cv)
                k_all = kv_cache.k[i]
                v_all = kv_cache.v[i]
            else:
                v_f16 = vt.cast(vt.contiguous(v_perm), vt.F16)
                if prefix_len > 0:
                    k_all = vt.concat(kv_cache.k[i], k_f16, 1)
                    v_all = vt.concat(kv_cache.v[i], v_f16, 1)
                else:
                    k_all = k_f16
                    v_all = v_f16

            attn = vt.flash_attn(q, k_all, v_all, None, scale).reshape(target_len, self.INNER_DIM)
            attn_out = self._linear(attn, f"{bp}.attn.to_out.0.weight")
            h = vt.gated_residual(h, attn_out, g1, g1, 0)

            mlp = mlp_from_h(h, s2, bp)
            return vt.gated_residual(h, mlp, g2, g2, 0)

        if not enable_fbcache:
            g_step = vt.Graph(self.rt, max_nodes=8192)
            g_step.set_matmul_f32acc(self.f32acc and not self.fa_f16acc)
            with g_step:
                x_in = g_step.input([target_len, self.IN_CHANNELS])
                t_in = g_step.input([1, 256])

                temb, s1, g1, s2, g2 = self._build_modulation(t_in)
                h = vt.linear(x_in, self.w["img_in.weight"])
                for i in range(self.NUM_LAYERS):
                    h = run_target_block(g_step, h, i, s1, g1, s2, g2)

                last_scale = vt.linear(vt.silu(temb), self.w["norm_out.linear.weight"]).reshape(self.INNER_DIM)
                h = vt.adaln_mod(h, last_scale, last_scale, 0, self.EPS)
                out = vt.linear(h, self.w["proj_out.weight"])
                g_step.output(out)

            g_step.alloc_static()
            return {
                "graph": g_step,
                "x_in": x_in,
                "t_in": t_in,
                "out": out,
                "kv_cache": kv_cache,
                "pe_tgt_mem": pe_tgt_mem,
                "pe_tgt_t": pe_tgt_t,
                "target_h": target_h,
                "target_w": target_w,
                "prefix_len": prefix_len,
            }

        # FBCache split-graph session:
        #   g_first: img_in + Block 0 -> (h0, r0 = h0 - h_in) [~45 ms]
        #   g_rest:  Blocks 1..31 + LastLayer -> (out, tail_resid = h31 - h0)
        #   g_head:  LastLayer(h0 + tail_resid, t) -> out [~1 ms on cache hits]
        g_first = vt.Graph(self.rt, max_nodes=1024)
        g_first.set_matmul_f32acc(self.f32acc and not self.fa_f16acc)
        with g_first:
            f_x_in = g_first.input([target_len, self.IN_CHANNELS])
            f_t_in = g_first.input([1, 256])
            _, f_s1, f_g1, f_s2, f_g2 = self._build_modulation(f_t_in)
            h_in = vt.linear(f_x_in, self.w["img_in.weight"])
            h0 = run_target_block(g_first, h_in, 0, f_s1, f_g1, f_s2, f_g2)
            r0 = vt.sub(h0, h_in)
            g_first.output(h0, r0)
        g_first.alloc_static()

        g_rest = vt.Graph(self.rt, max_nodes=8192)
        g_rest.set_matmul_f32acc(self.f32acc and not self.fa_f16acc)
        with g_rest:
            r_h0_in = g_rest.input([target_len, self.INNER_DIM])
            r_t_in = g_rest.input([1, 256])
            r_temb, r_s1, r_g1, r_s2, r_g2 = self._build_modulation(r_t_in)
            h = r_h0_in
            for i in range(1, self.NUM_LAYERS):
                h = run_target_block(g_rest, h, i, r_s1, r_g1, r_s2, r_g2)
            tail_resid = vt.sub(h, r_h0_in)
            last_scale = vt.linear(vt.silu(r_temb), self.w["norm_out.linear.weight"]).reshape(self.INNER_DIM)
            h_out = vt.adaln_mod(h, last_scale, last_scale, 0, self.EPS)
            r_out = vt.linear(h_out, self.w["proj_out.weight"])
            g_rest.output(r_out, tail_resid)
        g_rest.alloc_static()

        g_head = vt.Graph(self.rt, max_nodes=512)
        g_head.set_matmul_f32acc(self.f32acc and not self.fa_f16acc)
        with g_head:
            hd_h_in = g_head.input([target_len, self.INNER_DIM])
            hd_t_in = g_head.input([1, 256])
            hd_temb, _, _, _, _ = self._build_modulation(hd_t_in)
            hd_scale = vt.linear(vt.silu(hd_temb), self.w["norm_out.linear.weight"]).reshape(self.INNER_DIM)
            hd_out = vt.linear(vt.adaln_mod(hd_h_in, hd_scale, hd_scale, 0, self.EPS), self.w["proj_out.weight"])
            g_head.output(hd_out)
        g_head.alloc_static()

        return {
            "fbcache": True,
            "g_first": g_first, "f_x_in": f_x_in, "f_t_in": f_t_in, "f_h0": h0, "f_r0": r0,
            "g_rest": g_rest, "r_h0_in": r_h0_in, "r_t_in": r_t_in, "r_out": r_out, "r_tail": tail_resid,
            "g_head": g_head, "hd_h_in": hd_h_in, "hd_t_in": hd_t_in, "hd_out": hd_out,
            "kv_cache": kv_cache,
            "pe_tgt_mem": pe_tgt_mem,
            "pe_tgt_t": pe_tgt_t,
            "target_h": target_h,
            "target_w": target_w,
            "prefix_len": prefix_len,
        }

    def predict_step(self, session: dict, x_latent: np.ndarray, sigma: float) -> np.ndarray:
        """Run one DiT denoising velocity prediction on `x_latent [1, 64, H, W]` at timestep `sigma`."""
        H, W = session["target_h"], session["target_w"]
        x4 = x_latent[0] if x_latent.ndim == 4 else x_latent
        x_tok = np.ascontiguousarray(x4.reshape(self.IN_CHANNELS, H * W).T, dtype=np.float32)

        t_f32 = np.array([sigma], dtype=np.float32)
        t_emb = timestep_embedding_np(t_f32, 256)

        g = session["graph"]
        g.upload_input(session["x_in"], x_tok)
        g.upload_input(session["t_in"], t_emb)
        g.compute_static()
        out_tok = session["out"].numpy()  # [H*W, 64]
        return np.ascontiguousarray(out_tok.T.reshape(1, self.OUT_CHANNELS, H, W), dtype=np.float32)

    def predict_step_fbcache(self, session: dict, x_latent: np.ndarray, sigma: float,
                             state: dict, allow_skip: bool = True,
                             thresh: float = 0.12, max_skip: int = 2,
                             use_taylor: bool = False) -> Tuple[np.ndarray, bool]:
        """Adaptive First-Block Cache (optionally combined with 1st-order TaylorSeer residual
        forecasting when `use_taylor=True`). Returns (velocity, skipped)."""
        H, W = session["target_h"], session["target_w"]
        x4 = x_latent[0] if x_latent.ndim == 4 else x_latent
        x_tok = np.ascontiguousarray(x4.reshape(self.IN_CHANNELS, H * W).T, dtype=np.float32)
        t_emb = timestep_embedding_np(np.array([sigma], dtype=np.float32), 256)

        # 1. Always run Block 0 (~45 ms)
        gf = session["g_first"]
        gf.upload_input(session["f_x_in"], x_tok)
        gf.upload_input(session["f_t_in"], t_emb)
        gf.compute_static()
        h0_np = session["f_h0"].numpy()
        r0_np = session["f_r0"].numpy()

        can_skip = False
        if allow_skip and state["prev_r0"] is not None and state["tail_resid"] is not None:
            rel = float(np.mean(np.abs(r0_np - state["prev_r0"])) / (np.mean(np.abs(state["prev_r0"])) + 1e-6))
            state["accum"] += rel
            if state["accum"] < thresh and state["skips"] < max_skip:
                can_skip = True

        if can_skip:
            state["skips"] += 1
            tail_pred = state["tail_resid"]
            if use_taylor and state.get("prev_tail_resid") is not None:
                ds_prev = state["tail_sigma"] - state["prev_tail_sigma"]
                if abs(ds_prev) > 1e-6:
                    # 1st-order Taylor forecast of Blocks 1..31 residual along sigma
                    alpha = (sigma - state["tail_sigma"]) / ds_prev
                    # Clamp extrapolation factor to avoid overshoot on long gaps
                    alpha = max(-2.0, min(2.0, alpha))
                    tail_pred = tail_pred + alpha * (tail_pred - state["prev_tail_resid"])
            h_approx = np.ascontiguousarray(h0_np + tail_pred, dtype=np.float32)
            gh = session["g_head"]
            gh.upload_input(session["hd_h_in"], h_approx)
            gh.upload_input(session["hd_t_in"], t_emb)
            gh.compute_static()
            out_tok = session["hd_out"].numpy()
            return np.ascontiguousarray(out_tok.T.reshape(1, self.OUT_CHANNELS, H, W), dtype=np.float32), True

        # 2. Full compute Blocks 1..31 + LastLayer
        gr = session["g_rest"]
        gr.upload_input(session["r_h0_in"], np.ascontiguousarray(h0_np, dtype=np.float32))
        gr.upload_input(session["r_t_in"], t_emb)
        gr.compute_static()
        out_tok = session["r_out"].numpy()
        if state["tail_resid"] is not None:
            state["prev_tail_resid"] = state["tail_resid"]
            state["prev_tail_sigma"] = state["tail_sigma"]
        state["tail_resid"] = session["r_tail"].numpy().copy()
        state["tail_sigma"] = sigma
        state["prev_r0"] = r0_np.copy()
        state["accum"] = 0.0
        state["skips"] = 0
        return np.ascontiguousarray(out_tok.T.reshape(1, self.OUT_CHANNELS, H, W), dtype=np.float32), False
