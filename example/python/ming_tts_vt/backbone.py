"""Ming-3.0-tts-tiny 24-layer BailingMoeV3 backbone (18x KDA + 6x MLA + 23x MoE) on VulkanTorch.

Architecture (from config.json):
  - hidden_size = 1536, num_hidden_layers = 24, layer_group_size = 4, rms_norm_eps = 1e-6
  - Attention:
      * 18 KDA layers (layer_idx % 4 != 3): H=16, D=128, ShortConvolution(k=4, silu),
        safe_gate lower_bound=-5.0 (g = -5 * sigmoid(exp(A_log) * (f_proj(x) + dt_bias))),
        native Vulkan gated_delta_net (KDA=1, d=128), o_norm = RMSNorm(128) * w * sigmoid(g_proj(x))
      * 6 MLA layers (layer_idx in {3, 7, 11, 15, 19, 23}): q_lora=256, kv_lora=512,
        qk_nope=128, qk_rope=64 (interleaved RoPE mode=0, theta=10000), v_head=128,
        FlashAttention (HSK=192, HSV=128), head-wise sigmoid gate g_proj(1536->16)
  - MLP:
      * Layer 0: Dense SwiGLU (intermediate=4608)
      * Layers 1..23: 128 routed experts (intermediate=512, group-limited top-8: 8 groups -> top-4
        by top-2 sum, sigmoid + expert_bias, routed_scaling_factor=2.5) + 1 shared expert (512)
  - Heads:
      * stop_head (1536 -> 2), spk_head (192 -> 1536)

Decode (T=1) runs as ONE single statically allocated graph (alloc_static + compute_static)
with zero CPU round-trips across all 24 layers, hitting Vulkan Command Buffer Graph Cache.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import vulkantorch as vt


class BackboneState:
    """Mutable per-stream recurrent / conv / KV state for one BailingMoeV3 execution stream."""

    def __init__(self, gpu: vt.Device, cfg: dict, max_ctx: int = 1024):
        self.gpu = gpu
        self.num_layers = int(cfg["num_hidden_layers"])
        self.group_size = int(cfg["layer_group_size"])
        self.num_heads = int(cfg["num_attention_heads"])      # 16
        self.head_dim = int(cfg["head_dim"])                  # 128
        self.qk_head_dim = int(cfg["qk_nope_head_dim"]) + int(cfg["qk_rope_head_dim"])  # 192
        self.v_head_dim = int(cfg["v_head_dim"])              # 128
        self.conv_k = int(cfg.get("short_conv_kernel_size", 4))  # 4 -> state len 3
        self.conv_hist = self.conv_k - 1                      # 3
        self.proj_dim = self.num_heads * self.head_dim        # 2048
        self.max_ctx = int(max_ctx)

        self.kda_layers = [l for l in range(self.num_layers) if (l + 1) % self.group_size != 0]
        self.mla_layers = [l for l in range(self.num_layers) if (l + 1) % self.group_size == 0]
        self.kda_slot = {l: i for i, l in enumerate(self.kda_layers)}
        self.mla_slot = {l: i for i, l in enumerate(self.mla_layers)}

        n_kda = len(self.kda_layers)  # 18
        n_mla = len(self.mla_layers)  # 6

        # 18 KDA recurrent states: [18, 16, 128, 128] F32 (~18.9 MB)
        kda_bytes = n_kda * self.num_heads * self.head_dim * self.head_dim * 4
        # 18x3 KDA conv states: [18, 3, 2048] F32 each (~1.33 MB total)
        conv_bytes = n_kda * self.conv_hist * self.proj_dim * 4
        # 6 MLA KV caches: K [6, 16, max_ctx, 192] F16, V [6, 16, max_ctx, 128] F16 (~62.9 MB @ 1024)
        mla_k_bytes = n_mla * self.num_heads * self.max_ctx * self.qk_head_dim * 2
        mla_v_bytes = n_mla * self.num_heads * self.max_ctx * self.v_head_dim * 2

        total_bytes = kda_bytes + 3 * conv_bytes + mla_k_bytes + mla_v_bytes + 4096
        self.mem = vt.Memory(gpu, total_bytes)

        self._zero_kda = b"\x00" * kda_bytes
        self._zero_conv = b"\x00" * conv_bytes
        z_mk = b"\x00" * mla_k_bytes
        z_mv = b"\x00" * mla_v_bytes

        self.kda_state = self.mem.tensor([n_kda, self.num_heads, self.head_dim, self.head_dim], vt.F32, self._zero_kda)
        self.conv_q = self.mem.tensor([n_kda, self.conv_hist, self.proj_dim], vt.F32, self._zero_conv)
        self.conv_k = self.mem.tensor([n_kda, self.conv_hist, self.proj_dim], vt.F32, self._zero_conv)
        self.conv_v = self.mem.tensor([n_kda, self.conv_hist, self.proj_dim], vt.F32, self._zero_conv)
        self.mla_k = self.mem.tensor([n_mla, self.num_heads, self.max_ctx, self.qk_head_dim], vt.F16, z_mk)
        self.mla_v = self.mem.tensor([n_mla, self.num_heads, self.max_ctx, self.v_head_dim], vt.F16, z_mv)

        # Keep a GPU zero template for fast ~0.1 ms GPU-to-GPU reset between utterances
        self._zero_mem = vt.Memory(gpu, kda_bytes + conv_bytes + 256)
        self._zero_kda_gpu = self._zero_mem.tensor([n_kda, self.num_heads, self.head_dim, self.head_dim], vt.F32, self._zero_kda)
        self._zero_conv_gpu = self._zero_mem.tensor([n_kda, self.conv_hist, self.proj_dim], vt.F32, self._zero_conv)

    def reset(self, exec_ctx) -> None:
        """Async GPU-to-GPU zero of KDA recurrent & conv states (MLA KV is causally masked)."""
        exec_ctx.copy_tensor(self._zero_kda_gpu, self.kda_state)
        exec_ctx.copy_tensor(self._zero_conv_gpu, self.conv_q)
        exec_ctx.copy_tensor(self._zero_conv_gpu, self.conv_k)
        exec_ctx.copy_tensor(self._zero_conv_gpu, self.conv_v)

    def kda_state_view(self, layer_idx: int) -> vt.Tensor:
        s = self.kda_slot[layer_idx]
        stride_layer = self.num_heads * self.head_dim * self.head_dim * 4
        return vt.view_3d(
            self.kda_state,
            self.head_dim, self.head_dim, self.num_heads,
            self.head_dim * 4, self.head_dim * self.head_dim * 4,
            s * stride_layer,
        )

    def conv_views(self, layer_idx: int) -> Tuple[vt.Tensor, vt.Tensor, vt.Tensor]:
        s = self.kda_slot[layer_idx]
        stride_layer = self.conv_hist * self.proj_dim * 4
        off = s * stride_layer
        nb1 = self.proj_dim * 4
        return (
            vt.view_2d(self.conv_q, self.proj_dim, self.conv_hist, nb1, off),
            vt.view_2d(self.conv_k, self.proj_dim, self.conv_hist, nb1, off),
            vt.view_2d(self.conv_v, self.proj_dim, self.conv_hist, nb1, off),
        )

    def mla_kv_views(self, layer_idx: int) -> Tuple[vt.Tensor, vt.Tensor]:
        s = self.mla_slot[layer_idx]
        nb1_k = self.qk_head_dim * 2
        nb2_k = self.max_ctx * nb1_k
        nb3_k = self.num_heads * nb2_k
        nb1_v = self.v_head_dim * 2
        nb2_v = self.max_ctx * nb1_v
        nb3_v = self.num_heads * nb2_v
        kw = vt.view_3d(self.mla_k, self.qk_head_dim, self.max_ctx, self.num_heads, nb1_k, nb2_k, s * nb3_k)
        vw = vt.view_3d(self.mla_v, self.v_head_dim, self.max_ctx, self.num_heads, nb1_v, nb2_v, s * nb3_v)
        return kw, vw


class BailingMoeV3Runner:
    """24-layer BailingMoeV3 backbone + stop_head + spk_head + word_embeddings on VulkanTorch."""

    def __init__(
        self,
        exec_ctx,
        weights: Dict[str, vt.Tensor],
        llm_cfg: dict,
        *,
        max_ctx: int = 1024,
        mask_table: Optional[vt.CausalMaskTable] = None,
        exp_a_tensors: Optional[Dict[int, vt.Tensor]] = None,
    ):
        self.exec_ctx = exec_ctx
        self.gpu = exec_ctx.gpu()
        self.w = weights
        self.cfg = llm_cfg
        self.max_ctx = int(max_ctx)

        self.hidden_size = int(llm_cfg["hidden_size"])                  # 1536
        self.num_layers = int(llm_cfg["num_hidden_layers"])             # 24
        self.group_size = int(llm_cfg["layer_group_size"])              # 4
        self.num_heads = int(llm_cfg["num_attention_heads"])            # 16
        self.head_dim = int(llm_cfg["head_dim"])                        # 128
        self.proj_dim = self.num_heads * self.head_dim                  # 2048
        self.q_lora_rank = int(llm_cfg["q_lora_rank"])                  # 256
        self.kv_lora_rank = int(llm_cfg["kv_lora_rank"])                # 512
        self.qk_nope_dim = int(llm_cfg["qk_nope_head_dim"])             # 128
        self.qk_rope_dim = int(llm_cfg["qk_rope_head_dim"])             # 64
        self.qk_head_dim = self.qk_nope_dim + self.qk_rope_dim          # 192
        self.v_head_dim = int(llm_cfg["v_head_dim"])                    # 128
        self.rope_theta = float(llm_cfg.get("rope_theta", 10000.0))
        self.eps = float(llm_cfg.get("rms_norm_eps", 1e-6))
        self.kda_lower_bound = float(llm_cfg.get("kda_lower_bound", -5.0))
        self.first_k_dense = int(llm_cfg.get("first_k_dense_replace", 1))
        self.num_experts = int(llm_cfg["num_experts"])                  # 128
        self.top_k = int(llm_cfg["num_experts_per_tok"])                # 8
        self.n_group = int(llm_cfg["n_group"])                          # 8
        self.topk_group = int(llm_cfg["topk_group"])                    # 4
        self.routed_scale = float(llm_cfg.get("routed_scaling_factor", 2.5))
        self.mla_scale = float(1.0 / math.sqrt(self.qk_head_dim))

        # Shared read-only causal mask table
        self.mask_table = mask_table if mask_table is not None else vt.CausalMaskTable(self.gpu, self.max_ctx)

        # Precompute exp(A_log) [1, 1, 16, 1] F32 constants for all 18 KDA layers (shareable across streams)
        if exp_a_tensors is not None:
            self._exp_a = exp_a_tensors
            self._exp_a_mem = None
        else:
            kda_layers = [l for l in range(self.num_layers) if (l + 1) % self.group_size != 0]
            self._exp_a_mem = vt.Memory(self.gpu, len(kda_layers) * self.num_heads * 4 + 256)
            self._exp_a = {}
            for l in kda_layers:
                a_log = np.frombuffer(
                    self.w[f"model.model.layers.{l}.attention.A_log"].to_bytes(),
                    dtype=np.float32,
                )
                exp_a = np.exp(a_log).astype(np.float32)
                self._exp_a[l] = self._exp_a_mem.tensor([1, 1, self.num_heads, 1], vt.F32, exp_a.tobytes())

        # Per-stream mutable states
        self.state = BackboneState(self.gpu, llm_cfg, max_ctx=self.max_ctx)

        # Pre-build and statically allocate the single-token decode graph (hits Vulkan Graph Cache!)
        self._g_dec, self._dec_x_in, self._dec_pos_in, self._dec_h_out, self._dec_stop_out = self._build_graph(
            seq_len=1, is_decode=True
        )
        self._g_dec.alloc_static()
        self._dec_h_buf = np.empty((1, self.hidden_size), dtype=np.float32)
        self._dec_stop_buf = np.empty((1, 2), dtype=np.float32)

    def fork(self, stream: vt.Stream) -> "BailingMoeV3Runner":
        """Spawn a sibling runner on ``stream`` sharing all read-only weights, mask table, and exp(A_log)."""
        return BailingMoeV3Runner(
            stream,
            self.w,
            self.cfg,
            max_ctx=self.max_ctx,
            mask_table=self.mask_table,
            exp_a_tensors=self._exp_a,
        )

    def _short_conv_silu(self, x: vt.Tensor, conv_state: vt.Tensor, conv_w: vt.Tensor, t_len: int) -> vt.Tensor:
        """Causal depthwise conv1d (k=4) + SiLU + in-place conv_state update. Works for both prefill and decode."""
        # conv_state: [3, 2048], x: [T, 2048] -> padded: [T + 3, 2048]
        padded = vt.concat(conv_state, x, dim=0)
        y = vt.silu(vt.conv1d_dw(padded, conv_w, stride=1, pad=0, dilation=1))  # [T, 2048]
        # Update conv_state <- last 3 rows of padded (rows T .. T+2)
        new_st = vt.contiguous(vt.view_2d(padded, self.proj_dim, 3, self.proj_dim * 4, t_len * self.proj_dim * 4))
        vt.cpy(new_st, conv_state)
        return y

    def _kda_layer(self, h: vt.Tensor, layer_idx: int, t_len: int) -> vt.Tensor:
        ap = f"model.model.layers.{layer_idx}.attention"
        cq_st, ck_st, cv_st = self.state.conv_views(layer_idx)

        q = self._short_conv_silu(vt.linear(h, self.w[f"{ap}.q_proj.weight"]), cq_st, self.w[f"{ap}.q_conv1d.weight"], t_len)
        k = self._short_conv_silu(vt.linear(h, self.w[f"{ap}.k_proj.weight"]), ck_st, self.w[f"{ap}.k_conv1d.weight"], t_len)
        v = self._short_conv_silu(vt.linear(h, self.w[f"{ap}.v_proj.weight"]), cv_st, self.w[f"{ap}.v_conv1d.weight"], t_len)

        # Reshape to PT [B=1, T, H=16, D=128] -> ggml [D, H, T, B]
        q4 = vt.l2_norm(vt.reshape(q, [1, t_len, self.num_heads, self.head_dim]), 1e-6)
        k4 = vt.l2_norm(vt.reshape(k, [1, t_len, self.num_heads, self.head_dim]), 1e-6)
        v4 = vt.reshape(v, [1, t_len, self.num_heads, self.head_dim])

        # KDA bounded gate: g = lower_bound * sigmoid(exp(A_log) * (f_proj(h) + dt_bias))
        f_raw = vt.add(vt.linear(h, self.w[f"{ap}.f_proj.weight"]), self.w[f"{ap}.dt_bias"])
        f4 = vt.reshape(f_raw, [1, t_len, self.num_heads, self.head_dim])
        g4 = vt.scale(vt.sigmoid(vt.mul(f4, self._exp_a[layer_idx])), self.kda_lower_bound)

        # Beta: [1, T, 16, 1]
        beta4 = vt.reshape(vt.sigmoid(vt.linear(h, self.w[f"{ap}.b_proj.weight"])), [1, t_len, self.num_heads, 1])

        # Native Vulkan KDA (d=128, KDA=1)
        st_view = self.state.kda_state_view(layer_idx)
        gdn = vt.gated_delta_net(q4, k4, v4, g4, beta4, st_view)
        # gdn has PT shape [T + 128, 2048]: first T rows = output, remaining 128 rows = new_state
        o_flat = vt.contiguous(vt.view_2d(gdn, self.proj_dim, t_len, self.proj_dim * 4, 0))
        new_st = vt.view_3d(
            gdn,
            self.head_dim, self.head_dim, self.num_heads,
            self.head_dim * 4, self.head_dim * self.head_dim * 4,
            t_len * self.proj_dim * 4,
        )
        vt.cpy(new_st, st_view)

        # o_norm = RMSNorm(128, eps=1e-6) * weight * sigmoid(g_proj(h))
        o3 = vt.reshape(o_flat, [t_len, self.num_heads, self.head_dim])
        g_out = vt.reshape(vt.linear(h, self.w[f"{ap}.g_proj.weight"]), [t_len, self.num_heads, self.head_dim])
        o_normed = vt.mul(vt.mul(vt.rms_norm(o3, self.eps), self.w[f"{ap}.o_norm.weight"]), vt.sigmoid(g_out))
        return vt.linear(vt.reshape(o_normed, [t_len, self.proj_dim]), self.w[f"{ap}.o_proj.weight"])

    def _mla_layer(self, h: vt.Tensor, pos: vt.Tensor, mask_f16: vt.Tensor, layer_idx: int, t_len: int, is_decode: bool) -> vt.Tensor:
        ap = f"model.model.layers.{layer_idx}.attention"

        # Q path: h -> q_a -> RMSNorm -> q_b -> [T, 16, 192]
        qa = vt.mul(vt.rms_norm(vt.linear(h, self.w[f"{ap}.q_a_proj.weight"]), self.eps), self.w[f"{ap}.q_a_layernorm.weight"])
        q_all = vt.reshape(vt.linear(qa, self.w[f"{ap}.q_b_proj.weight"]), [t_len, self.num_heads, self.qk_head_dim])
        nb1_q = self.qk_head_dim * 4
        nb2_q = self.num_heads * nb1_q
        q_nope = vt.contiguous(vt.view_3d(q_all, self.qk_nope_dim, self.num_heads, t_len, nb1_q, nb2_q, 0))
        q_rope_raw = vt.contiguous(vt.view_3d(q_all, self.qk_rope_dim, self.num_heads, t_len, nb1_q, nb2_q, self.qk_nope_dim * 4))
        # Interleaved RoPE (mode=0, theta=10000) on PT [T, H, 64] -> ggml [64, H, T]
        q_rope = vt.rope(q_rope_raw, pos, self.qk_rope_dim, 0, 0, self.rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
        q_full = vt.reshape(
            vt.concat(
                vt.reshape(q_nope, [t_len * self.num_heads, self.qk_nope_dim]),
                vt.reshape(q_rope, [t_len * self.num_heads, self.qk_rope_dim]),
                dim=1,
            ),
            [t_len, self.num_heads, self.qk_head_dim],
        )

        # KV path: h -> kv_a_proj_with_mqa -> [T, 512 + 64]
        ckv = vt.linear(h, self.w[f"{ap}.kv_a_proj_with_mqa.weight"])
        nb1_c = (self.kv_lora_rank + self.qk_rope_dim) * 4
        k_comp = vt.contiguous(vt.view_2d(ckv, self.kv_lora_rank, t_len, nb1_c, 0))
        k_rope_raw = vt.contiguous(vt.view_2d(ckv, self.qk_rope_dim, t_len, nb1_c, self.kv_lora_rank * 4))

        kv_normed = vt.mul(vt.rms_norm(k_comp, self.eps), self.w[f"{ap}.kv_a_layernorm.weight"])
        kv_exp = vt.reshape(vt.linear(kv_normed, self.w[f"{ap}.kv_b_proj.weight"]), [t_len, self.num_heads, self.qk_nope_dim + self.v_head_dim])
        nb1_kv = (self.qk_nope_dim + self.v_head_dim) * 4
        nb2_kv = self.num_heads * nb1_kv
        k_nope = vt.contiguous(vt.view_3d(kv_exp, self.qk_nope_dim, self.num_heads, t_len, nb1_kv, nb2_kv, 0))
        v_cur = vt.contiguous(vt.view_3d(kv_exp, self.v_head_dim, self.num_heads, t_len, nb1_kv, nb2_kv, self.qk_nope_dim * 4))

        # Apply interleaved RoPE to k_rope [T, 1, 64], repeat to [T, 16, 64]
        k_rope_1 = vt.rope(vt.reshape(k_rope_raw, [t_len, 1, self.qk_rope_dim]), pos, self.qk_rope_dim, 0, 0, self.rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
        k_rope = vt.repeat(k_rope_1, [t_len, self.num_heads, self.qk_rope_dim])
        k_full = vt.reshape(
            vt.concat(
                vt.reshape(k_nope, [t_len * self.num_heads, self.qk_nope_dim]),
                vt.reshape(k_rope, [t_len * self.num_heads, self.qk_rope_dim]),
                dim=1,
            ),
            [t_len, self.num_heads, self.qk_head_dim],
        )

        # Permute [1, T, H, D] -> [H, T, D] for KV cache write & FlashAttention
        q_fa = vt.contiguous(vt.permute_pt(vt.reshape(q_full, [1, t_len, self.num_heads, self.qk_head_dim]), 0, 2, 1, 3))
        k_fa = vt.contiguous(vt.permute_pt(vt.reshape(k_full, [1, t_len, self.num_heads, self.qk_head_dim]), 0, 2, 1, 3))
        v_fa = vt.contiguous(vt.permute_pt(vt.reshape(v_cur, [1, t_len, self.num_heads, self.v_head_dim]), 0, 2, 1, 3))

        # Write new K/V into persistent MLA KV cache (returns updated cache tensor -> explicit SSA edge!)
        kw, vw = self.state.mla_kv_views(layer_idx)
        k_written = vt.set_rows(kw, k_fa, pos)
        v_written = vt.set_rows(vw, v_fa, pos)

        if is_decode:
            # Static decode attends over all max_ctx slots with CausalMaskTable.row(pos, max_ctx)
            k_read, v_read = k_written, v_written
        else:
            # Prefill attends over [0..t_len)
            nb1_k = self.qk_head_dim * 2
            nb2_k = self.max_ctx * nb1_k
            nb1_v = self.v_head_dim * 2
            nb2_v = self.max_ctx * nb1_v
            k_read = vt.contiguous(vt.view_3d(k_written, self.qk_head_dim, t_len, self.num_heads, nb1_k, nb2_k, 0))
            v_read = vt.contiguous(vt.view_3d(v_written, self.v_head_dim, t_len, self.num_heads, nb1_v, nb2_v, 0))

        # FlashAttention (HSK=192, HSV=128) -> PT [T, H=16, D=128]
        attn = vt.flash_attn(q_fa, k_read, v_read, mask_f16, self.mla_scale)

        # Head-wise sigmoid gate: g_proj(h) [T, 16] -> [T, 16, 1]
        gate = vt.reshape(vt.sigmoid(vt.linear(h, self.w[f"{ap}.g_proj.weight"])), [t_len, self.num_heads, 1])
        attn = vt.mul(attn, gate)
        return vt.linear(vt.reshape(vt.contiguous(attn), [t_len, self.proj_dim]), self.w[f"{ap}.dense.weight"])

    def _mlp_layer(self, h: vt.Tensor, layer_idx: int, t_len: int) -> vt.Tensor:
        mp = f"model.model.layers.{layer_idx}.mlp"
        if layer_idx < self.first_k_dense:
            gate = vt.silu(vt.linear(h, self.w[f"{mp}.gate_proj.weight"]))
            up = vt.linear(h, self.w[f"{mp}.up_proj.weight"])
            return vt.linear(vt.mul(gate, up), self.w[f"{mp}.down_proj.weight"])

        # Sparse MoE (128 routed experts, top-8 via group-limited topk + 1 shared expert)
        scores = vt.sigmoid(vt.linear(h, self.w[f"{mp}.gate.weight"]))  # [T, 128] F32
        s_route = vt.add(scores, self.w[f"{mp}.gate.expert_bias"])
        ids = vt.moe_group_topk(s_route, self.top_k, self.n_group, self.topk_group, 2)  # I32 [T, 8]

        # Gather routing weights scores[t, ids[t, k]] -> normalize -> * 2.5
        w_raw = vt.reshape(vt.get_rows(vt.reshape(scores, [t_len, self.num_experts, 1]), ids), [t_len, self.top_k])
        w_sum = vt.scale_bias(vt.sum_rows(w_raw), 1.0, 1e-20)
        w_norm = vt.reshape(vt.scale(vt.div(w_raw, w_sum), self.routed_scale), [t_len, self.top_k, 1])

        h_exp = vt.reshape(h, [t_len, 1, self.hidden_size])
        e_gate = vt.mul_mat_id(self.w[f"{mp}.experts.gate_proj.weight"], h_exp, ids)  # [T, 8, 512]
        e_up = vt.mul_mat_id(self.w[f"{mp}.experts.up_proj.weight"], h_exp, ids)      # [T, 8, 512]
        e_act = vt.mul(vt.silu(e_gate), e_up)
        e_down = vt.mul_mat_id(self.w[f"{mp}.experts.down_proj.weight"], e_act, ids)  # [T, 8, 1536]
        e_weighted = vt.mul(e_down, w_norm)                                           # [T, 8, 1536]

        # Sum across top_k (dim 1): permute [1, T, 8, 1536] -> [1, T, 1536, 8] -> sum_rows -> [T, 1536]
        e_perm = vt.contiguous(vt.permute_pt(vt.reshape(e_weighted, [1, t_len, self.top_k, self.hidden_size]), 0, 1, 3, 2))
        routed_out = vt.reshape(vt.sum_rows(e_perm), [t_len, self.hidden_size])

        # Shared expert
        sh_gate = vt.silu(vt.linear(h, self.w[f"{mp}.shared_experts.gate_proj.weight"]))
        sh_up = vt.linear(h, self.w[f"{mp}.shared_experts.up_proj.weight"])
        shared_out = vt.linear(vt.mul(sh_gate, sh_up), self.w[f"{mp}.shared_experts.down_proj.weight"])
        return vt.add(routed_out, shared_out)

    def _build_graph(
        self, seq_len: int, *, is_decode: bool
    ) -> Tuple[vt.Graph, vt.Tensor, vt.Tensor, vt.Tensor, vt.Tensor]:
        g = vt.Graph(self.exec_ctx, self.gpu, max_nodes=16384)
        g.enter()
        x_in = g.input([seq_len, self.hidden_size])
        if is_decode:
            pos = g.input_i32([1], np.zeros((1,), dtype=np.int32))
            mask_f16 = self.mask_table.row(pos, self.max_ctx)
        else:
            pos = g.input_i32([seq_len], np.arange(seq_len, dtype=np.int32))
            mask_f16 = self.mask_table.prefill(seq_len)

        x = x_in
        for l in range(self.num_layers):
            lp = f"model.model.layers.{l}"
            h = vt.mul(vt.rms_norm(x, self.eps), self.w[f"{lp}.input_layernorm.weight"])
            if (l + 1) % self.group_size == 0:
                attn_out = self._mla_layer(h, pos, mask_f16, l, seq_len, is_decode)
            else:
                attn_out = self._kda_layer(h, l, seq_len)
            x = vt.add(x, attn_out)

            h2 = vt.mul(vt.rms_norm(x, self.eps), self.w[f"{lp}.post_attention_layernorm.weight"])
            mlp_out = self._mlp_layer(h2, l, seq_len)
            x = vt.add(x, mlp_out)

        x = vt.mul(vt.rms_norm(x, self.eps), self.w["model.model.norm.weight"])
        # Extract last token hidden state [1, 1536]
        if seq_len == 1:
            last_h = x
        else:
            last_h = vt.contiguous(vt.view_2d(x, self.hidden_size, 1, self.hidden_size * 4, (seq_len - 1) * self.hidden_size * 4))

        stop_logits = vt.add(vt.linear(last_h, self.w["stop_head.weight"]), self.w["stop_head.bias"])
        last_h.mark_output()
        stop_logits.mark_output()
        g.exit()
        g.set_matmul_f32acc(True)
        return g, x_in, pos, last_h, stop_logits

    def embed_tokens(self, token_ids: np.ndarray) -> np.ndarray:
        """Look up token embeddings ``[T] -> [T, 1536]`` F32 on GPU."""
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        g = vt.Graph(self.exec_ctx, self.gpu)
        g.enter()
        ids_t = g.input_i32([len(ids)], ids)
        emb = vt.get_rows(self.w["model.model.word_embeddings.weight"], ids_t)
        emb.mark_output()
        g.exit()
        g.alloc_static()
        g.compute_static()
        return np.frombuffer(emb.to_bytes(), dtype=np.float32).reshape(len(ids), self.hidden_size).copy()

    def project_speaker(self, spk_emb: np.ndarray) -> np.ndarray:
        """Project speaker embedding ``[N, 192] -> [N, 1536]`` F32 on GPU."""
        s = np.ascontiguousarray(spk_emb, dtype=np.float32)
        if s.ndim == 1:
            s = s[None, :]
        g = vt.Graph(self.exec_ctx, self.gpu)
        g.enter()
        s_in = g.input(list(s.shape), s)
        out = vt.add(vt.linear(s_in, self.w["spk_head.weight"]), self.w["spk_head.bias"])
        out.mark_output()
        g.exit()
        g.set_matmul_f32acc(True)
        g.alloc_static()
        g.compute_static()
        return np.frombuffer(out.to_bytes(), dtype=np.float32).reshape(s.shape[0], self.hidden_size).copy()

    def prefill(self, inputs_embeds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Reset states, prefill prompt embeddings ``[T, 1536]``, return ``(last_hidden [1,1536], stop_logits [1,2])``."""
        x = np.ascontiguousarray(inputs_embeds, dtype=np.float32)
        if x.ndim == 3:
            assert x.shape[0] == 1
            x = x[0]
        t_len = x.shape[0]
        if t_len > self.max_ctx:
            raise ValueError(f"Prompt length {t_len} exceeds max_ctx={self.max_ctx}")

        self.state.reset(self.exec_ctx)
        g, x_in, _pos, h_out, stop_out = self._build_graph(seq_len=t_len, is_decode=False)
        g.alloc_static()
        g.upload_input(x_in, x)
        g.compute_static()
        h = np.frombuffer(h_out.to_bytes(), dtype=np.float32).reshape(1, self.hidden_size).copy()
        st = np.frombuffer(stop_out.to_bytes(), dtype=np.float32).reshape(1, 2).copy()
        return h, st

    def decode_step(self, embed_1x1536: np.ndarray, position: int) -> Tuple[np.ndarray, np.ndarray]:
        """Run one static-graph AR decode step at ``position`` -> ``(hidden [1,1536], stop_logits [1,2])``."""
        x = np.ascontiguousarray(embed_1x1536, dtype=np.float32).reshape(1, self.hidden_size)
        pos_arr = np.array([position], dtype=np.int32)
        self._g_dec.upload_input(self._dec_x_in, x)
        self._g_dec.set_input(self._dec_pos_in, pos_arr)
        self._g_dec.compute_static()
        self._dec_h_out.read_into(self._dec_h_buf)
        self._dec_stop_out.read_into(self._dec_stop_buf)
        return self._dec_h_buf.copy(), self._dec_stop_buf.copy()
