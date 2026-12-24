"""Ming-3.0-tts-tiny Flow-Matching DiT (16L), Aggregator (8L), and CFM Sampler on VulkanTorch.

Both DiT (seq_len=3, B=2 for CFG or B=1 without CFG) and Aggregator (seq_len=2, B=1 for
decode) run as pre-allocated static graphs (``alloc_static`` + ``compute_static``) so all
10 Euler-CFG steps per AR token hit the Vulkan Command Buffer Graph Cache.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import vulkantorch as vt


def _linear_bias(x: vt.Tensor, w: vt.Tensor, b: vt.Tensor) -> vt.Tensor:
    return vt.add(vt.linear(x, w), b)


def _dit_block(
    x: vt.Tensor,
    pos: vt.Tensor,
    w: Dict[str, vt.Tensor],
    prefix: str,
    *,
    bsz: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> vt.Tensor:
    """One DiTBlock: RMSNorm -> RoPE(mode=0) Attention -> Residual -> RMSNorm -> GELU(tanh) MLP -> Residual.

    Expects ``x`` as flat 2D ``[bsz * seq_len, hidden]`` so all Linear/RMSNorm ops hit the
    fast 2D matmul/matvec kernels instead of batched-3D kernels.
    """
    n_tok = bsz * seq_len
    hidden = num_heads * head_dim
    h = vt.mul(vt.rms_norm(x, eps), w[f"{prefix}.norm1.weight"])
    q = _linear_bias(h, w[f"{prefix}.attn.to_q.weight"], w[f"{prefix}.attn.to_q.bias"])
    k = _linear_bias(h, w[f"{prefix}.attn.to_k.weight"], w[f"{prefix}.attn.to_k.bias"])
    v = _linear_bias(h, w[f"{prefix}.attn.to_v.weight"], w[f"{prefix}.attn.to_v.bias"])

    # PT [B, S, H, D] -> ggml [D, H, S, B] for ggml_rope_ext (mode=0 interleaved, theta=10000)
    q = vt.reshape(q, [bsz, seq_len, num_heads, head_dim])
    k = vt.reshape(k, [bsz, seq_len, num_heads, head_dim])
    v = vt.reshape(v, [bsz, seq_len, num_heads, head_dim])

    q = vt.rope(q, pos, head_dim, 0, 0, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0)
    k = vt.rope(k, pos, head_dim, 0, 0, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0)

    # Permute to PT [B, H, S, D] for exact F32 bmm attention (S is only 2 or 3!)
    qh = vt.contiguous(vt.permute_pt(q, 0, 2, 1, 3))
    kh = vt.contiguous(vt.permute_pt(k, 0, 2, 1, 3))
    vh = vt.contiguous(vt.permute_pt(v, 0, 2, 1, 3))

    # scores = qh @ kh^T / sqrt(D) -> [B, H, S, S]
    kt = vt.contiguous(vt.transpose(kh))  # transpose swaps last two dims: [B, H, D, S]
    scores = vt.scale(vt.bmm(qh, kt), float(1.0 / math.sqrt(head_dim)))
    probs = vt.soft_max(scores)
    attn_out = vt.bmm(probs, vh)  # [B, H, S, D]

    # Back to flat 2D [B*S, H*D]
    attn_out = vt.reshape(vt.contiguous(vt.permute_pt(attn_out, 0, 2, 1, 3)), [n_tok, hidden])
    attn_out = _linear_bias(attn_out, w[f"{prefix}.attn.to_out.0.weight"], w[f"{prefix}.attn.to_out.0.bias"])
    x = vt.add(x, attn_out)

    # FeedForward with GELU(approximate='tanh')
    h2 = vt.mul(vt.rms_norm(x, eps), w[f"{prefix}.norm2.weight"])
    ff = _linear_bias(h2, w[f"{prefix}.mlp.ff.0.0.weight"], w[f"{prefix}.mlp.ff.0.0.bias"])
    ff = vt.gelu(ff)
    ff = _linear_bias(ff, w[f"{prefix}.mlp.ff.2.weight"], w[f"{prefix}.mlp.ff.2.bias"])
    return vt.add(x, ff)


def _sinus_time_embedding(t_vals: np.ndarray, dim: int = 256, scale: float = 1000.0) -> np.ndarray:
    """Exact match to dit.py SinusPositionEmbedding(256)."""
    half = dim // 2
    step = math.log(10000.0) / (half - 1)
    freqs = np.exp(np.arange(half, dtype=np.float32) * (-step))
    ang = (scale * t_vals.astype(np.float32)[:, None]) * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


def get_epss_timesteps(n: int, sway_sampling_coef: float = -1.0) -> np.ndarray:
    """Exact match to CFM.py get_epss_timesteps + sway warp."""
    predefined = {
        5: [0, 2, 4, 8, 16, 32],
        6: [0, 2, 4, 6, 8, 16, 32],
        7: [0, 2, 4, 6, 8, 16, 24, 32],
        10: [0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
        12: [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        16: [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
    }
    if n in predefined:
        t = (1.0 / 32.0) * np.array(predefined[n], dtype=np.float32)
    else:
        t = np.linspace(0.0, 1.0, n + 1, dtype=np.float32)
    if sway_sampling_coef is not None:
        t = t + sway_sampling_coef * (np.cos(np.pi / 2.0 * t) - 1.0 + t)
    return t.astype(np.float32)


class AggregatorRunner:
    """8-layer DiT Aggregator (``linear_proj_audio``): ``[N, 1, 64] -> [N, 1, 1536]``."""

    def __init__(self, exec_ctx, weights: Dict[str, vt.Tensor], cfg: dict):
        self.exec_ctx = exec_ctx
        self.gpu = exec_ctx.gpu()
        self.w = weights
        self.in_channels = int(cfg.get("in_channels", 64))
        self.hidden_size = int(cfg.get("hidden_size", 1024))
        self.depth = int(cfg.get("depth", 8))
        self.num_heads = int(cfg.get("num_heads", 16))
        self.head_dim = self.hidden_size // self.num_heads

        # Pre-built static decode graph for N=1, patch_size=1 (hits Vulkan Graph Cache every AR step)
        self._g1, self._x1_in, self._y1_out = self._build_graph(bsz=1, patch_size=1)
        self._g1.alloc_static()
        self._out1_buf = np.empty((1, 1, 1536), dtype=np.float32)

    def _build_graph(self, bsz: int, patch_size: int = 1) -> Tuple[vt.Graph, vt.Tensor, vt.Tensor]:
        seq_len = 1 + patch_size
        g = vt.Graph(self.exec_ctx, self.gpu)
        g.enter()
        x_in = g.input([bsz, patch_size, self.in_channels])
        pos = g.input_i32([seq_len], np.arange(seq_len, dtype=np.int32))

        x = _linear_bias(x_in, self.w["linear_proj_audio.x_embedder.weight"], self.w["linear_proj_audio.x_embedder.bias"])
        cls_w = vt.reshape(self.w["linear_proj_audio.word_embedder.weight"], [1, 1, self.hidden_size])
        if bsz == 1:
            # ggml_n_dims([1, 1, D]) == 1, so concat along innermost dim then reshape to [1, 1+P, D]
            x = vt.reshape(
                vt.concat(vt.reshape(cls_w, [self.hidden_size]), vt.reshape(x, [patch_size * self.hidden_size]), dim=0),
                [1, seq_len, self.hidden_size],
            )
        else:
            cls_b = vt.repeat(cls_w, [bsz, 1, self.hidden_size])
            x = vt.concat(cls_b, x, dim=1)  # [B, 1+P, 1024]
        x = vt.reshape(x, [bsz * seq_len, self.hidden_size])

        for i in range(self.depth):
            x = _dit_block(
                x, pos, self.w, f"linear_proj_audio.blocks.{i}",
                bsz=bsz, seq_len=seq_len, num_heads=self.num_heads, head_dim=self.head_dim,
            )

        x = vt.mul(vt.rms_norm(x, 1e-6), self.w["linear_proj_audio.final_layer.norm_final.weight"])
        x = _linear_bias(x, self.w["linear_proj_audio.final_layer.linear.weight"], self.w["linear_proj_audio.final_layer.linear.bias"])
        out_dim = x.shape[-1]
        x = vt.reshape(x, [bsz, seq_len, out_dim])
        # Extract token 0 (CLS): PT [B, 1+P, 1536] -> [B, 1, 1536]
        y = vt.contiguous(vt.view_3d(x, out_dim, 1, bsz, out_dim * 4, seq_len * out_dim * 4, 0))
        y.mark_output()
        g.exit()
        g.set_matmul_f32acc(True)
        return g, x_in, y

    def run_single(self, latent_1x1x64: np.ndarray) -> np.ndarray:
        """Fast static decode path for a single latent patch ``[1, 1, 64] -> [1, 1, 1536]``."""
        x = np.ascontiguousarray(latent_1x1x64, dtype=np.float32).reshape(1, 1, self.in_channels)
        self._g1.upload_input(self._x1_in, x)
        self._g1.compute_static()
        self._y1_out.read_into(self._out1_buf)
        return self._out1_buf.copy()

    def run_batch(self, latents_nx1x64: np.ndarray) -> np.ndarray:
        """Batch path for prompt audio latents ``[N, 1, 64] -> [N, 1, 1536]``."""
        x = np.ascontiguousarray(latents_nx1x64, dtype=np.float32)
        if x.ndim == 2:
            x = x[:, None, :]
        n, p, c = x.shape
        assert c == self.in_channels
        if n == 1 and p == 1:
            return self.run_single(x)
        g, x_in, y_out = self._build_graph(bsz=n, patch_size=p)
        g.alloc_static()
        g.upload_input(x_in, x)
        g.compute_static()
        out = np.empty((n, 1, 1536), dtype=np.float32)
        y_out.read_into(out)
        return out


class FlowDiTRunner:
    """16-layer Flow-Matching DiT + EPSS Euler-Maruyama CFG sampler."""

    def __init__(self, exec_ctx, weights: Dict[str, vt.Tensor], cfg: dict, llm_hidden_size: int = 1536):
        self.exec_ctx = exec_ctx
        self.gpu = exec_ctx.gpu()
        self.w = weights
        self.z_channels = int(cfg.get("z_channels", 64))
        self.hidden_size = int(cfg.get("hidden_size", 1024))
        self.depth = int(cfg.get("depth", 16))
        self.num_heads = int(cfg.get("num_heads", 16))
        self.head_dim = self.hidden_size // self.num_heads
        self.llm_cond_dim = int(llm_hidden_size)

        # Build reusable static graphs for B=2 (CFG) and B=1 (no-CFG)
        self._g_cfg, self._in_cfg, self._out_cfg = self._build_graph(bsz=2)
        self._g_cfg.alloc_static()
        self._g_single, self._in_single, self._out_single = self._build_graph(bsz=1)
        self._g_single.alloc_static()

        self._buf_cfg = np.empty((2, 1, self.z_channels), dtype=np.float32)
        self._buf_single = np.empty((1, 1, self.z_channels), dtype=np.float32)

    def _build_graph(self, bsz: int) -> Tuple[vt.Graph, Dict[str, vt.Tensor], vt.Tensor]:
        seq_len = 3  # [y (t+c), x_history (1), x_now (1)]
        g = vt.Graph(self.exec_ctx, self.gpu)
        g.enter()
        x_in = g.input([bsz, 1, self.z_channels])
        hist_in = g.input([bsz, 1, self.z_channels])
        c_in = g.input([bsz, 1, self.llm_cond_dim])
        tsin_in = g.input([bsz, 1, 256])
        pos = g.input_i32([seq_len], np.arange(seq_len, dtype=np.int32))

        p = "flowloss.cfm.model"
        # Timestep MLP
        t_emb = _linear_bias(tsin_in, self.w[f"{p}.t_embedder.time_mlp.0.weight"], self.w[f"{p}.t_embedder.time_mlp.0.bias"])
        t_emb = vt.silu(t_emb)
        t_emb = _linear_bias(t_emb, self.w[f"{p}.t_embedder.time_mlp.2.weight"], self.w[f"{p}.t_embedder.time_mlp.2.bias"])

        # Cond embedder + x embedder
        c_emb = _linear_bias(c_in, self.w[f"{p}.c_embedder.cond_embedder.weight"], self.w[f"{p}.c_embedder.cond_embedder.bias"])
        y_tok = vt.add(t_emb, c_emb)

        x_hist = _linear_bias(hist_in, self.w[f"{p}.x_embedder.weight"], self.w[f"{p}.x_embedder.bias"])
        x_now = _linear_bias(x_in, self.w[f"{p}.x_embedder.weight"], self.w[f"{p}.x_embedder.bias"])

        if bsz == 1:
            seq = vt.reshape(
                vt.concat(
                    vt.concat(vt.reshape(y_tok, [self.hidden_size]), vt.reshape(x_hist, [self.hidden_size]), dim=0),
                    vt.reshape(x_now, [self.hidden_size]),
                    dim=0,
                ),
                [1, 3, self.hidden_size],
            )
        else:
            seq = vt.concat(vt.concat(y_tok, x_hist, dim=1), x_now, dim=1)  # [B, 3, 1024]
        seq = vt.reshape(seq, [bsz * seq_len, self.hidden_size])

        for i in range(self.depth):
            seq = _dit_block(
                seq, pos, self.w, f"{p}.blocks.{i}",
                bsz=bsz, seq_len=seq_len, num_heads=self.num_heads, head_dim=self.head_dim,
            )

        seq = vt.mul(vt.rms_norm(seq, 1e-6), self.w[f"{p}.final_layer.norm_final.weight"])
        seq = _linear_bias(seq, self.w[f"{p}.final_layer.linear.weight"], self.w[f"{p}.final_layer.linear.bias"])
        seq = vt.reshape(seq, [bsz, seq_len, self.z_channels])

        # Last token [:, 2:3, :] -> [B, 1, 64]
        out_dim = self.z_channels
        v_out = vt.contiguous(vt.view_3d(seq, out_dim, 1, bsz, out_dim * 4, seq_len * out_dim * 4, 2 * out_dim * 4))
        v_out.mark_output()
        g.exit()
        g.set_matmul_f32acc(True)
        return g, {"x": x_in, "hist": hist_in, "c": c_in, "tsin": tsin_in}, v_out

    def predict_velocity(
        self,
        x_1x1x64: np.ndarray,
        t_scalar: float,
        c_1x1x1536: np.ndarray,
        hist_1x1x64: np.ndarray,
        cfg_scale: float = 2.0,
    ) -> np.ndarray:
        """Run one DiT forward step (batched CFG when cfg_scale not in {0, 1})."""
        x = np.ascontiguousarray(x_1x1x64, dtype=np.float32).reshape(1, 1, self.z_channels)
        h = np.ascontiguousarray(hist_1x1x64, dtype=np.float32).reshape(1, 1, self.z_channels)
        c = np.ascontiguousarray(c_1x1x1536, dtype=np.float32).reshape(1, 1, self.llm_cond_dim)

        if cfg_scale < 1e-5:
            tsin = _sinus_time_embedding(np.array([t_scalar], dtype=np.float32)).reshape(1, 1, 256)
            self._g_single.upload_input(self._in_single["x"], x)
            self._g_single.upload_input(self._in_single["hist"], h)
            self._g_single.upload_input(self._in_single["c"], np.zeros_like(c))
            self._g_single.upload_input(self._in_single["tsin"], tsin)
            self._g_single.compute_static()
            self._out_single.read_into(self._buf_single)
            return self._buf_single.copy()

        if cfg_scale == 1.0:
            tsin = _sinus_time_embedding(np.array([t_scalar], dtype=np.float32)).reshape(1, 1, 256)
            self._g_single.upload_input(self._in_single["x"], x)
            self._g_single.upload_input(self._in_single["hist"], h)
            self._g_single.upload_input(self._in_single["c"], c)
            self._g_single.upload_input(self._in_single["tsin"], tsin)
            self._g_single.compute_static()
            self._out_single.read_into(self._buf_single)
            return self._buf_single.copy()

        # CFG batch=2: [cond, uncond]
        x2 = np.concatenate([x, x], axis=0)
        h2 = np.concatenate([h, h], axis=0)
        c2 = np.concatenate([c, np.zeros_like(c)], axis=0)
        tsin2 = _sinus_time_embedding(np.array([t_scalar, t_scalar], dtype=np.float32)).reshape(2, 1, 256)
        self._g_cfg.upload_input(self._in_cfg["x"], x2)
        self._g_cfg.upload_input(self._in_cfg["hist"], h2)
        self._g_cfg.upload_input(self._in_cfg["c"], c2)
        self._g_cfg.upload_input(self._in_cfg["tsin"], tsin2)
        self._g_cfg.compute_static()
        self._out_cfg.read_into(self._buf_cfg)
        cond_v, null_v = self._buf_cfg[0:1], self._buf_cfg[1:2]
        return cond_v + (cond_v - null_v) * float(cfg_scale)

    def sample(
        self,
        c_1x1x1536: np.ndarray,
        hist_1x1x64: np.ndarray,
        *,
        steps: int = 10,
        cfg_scale: float = 2.0,
        sigma: float = 0.25,
        temperature: float = 0.0,
        sway_sampling_coef: float = -1.0,
        rng: Optional[np.random.Generator] = None,
        init_noise: Optional[np.ndarray] = None,
        step_noises: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Sample one latent patch ``[1, 1, 64]`` via EPSS Euler-Maruyama ODE/SDE."""
        if init_noise is not None:
            y = np.ascontiguousarray(init_noise, dtype=np.float32).reshape(1, 1, self.z_channels)
        else:
            r = rng if rng is not None else np.random.default_rng()
            y = r.standard_normal((1, 1, self.z_channels)).astype(np.float32)

        ts = get_epss_timesteps(steps, sway_sampling_coef=sway_sampling_coef)

        h = np.ascontiguousarray(hist_1x1x64, dtype=np.float32).reshape(1, 1, self.z_channels)
        c = np.ascontiguousarray(c_1x1x1536, dtype=np.float32).reshape(1, 1, self.llm_cond_dim)
        use_cfg = not (cfg_scale < 1e-5 or cfg_scale == 1.0)
        h_in = np.concatenate([h, h], axis=0) if use_cfg else h
        c_in = np.concatenate([c, np.zeros_like(c)], axis=0) if use_cfg else (np.zeros_like(c) if cfg_scale < 1e-5 else c)

        sol_last = y
        for step_idx in range(len(ts) - 1):
            t0 = float(ts[step_idx])
            t1 = float(ts[step_idx + 1])
            dt = t1 - t0
            if use_cfg:
                tsin2 = _sinus_time_embedding(np.array([t0, t0], dtype=np.float32)).reshape(2, 1, 256)
                self._g_cfg.upload_input(self._in_cfg["x"], np.concatenate([y, y], axis=0))
                self._g_cfg.upload_input(self._in_cfg["hist"], h_in)
                self._g_cfg.upload_input(self._in_cfg["c"], c_in)
                self._g_cfg.upload_input(self._in_cfg["tsin"], tsin2)
                self._g_cfg.compute_static()
                self._out_cfg.read_into(self._buf_cfg)
                v = self._buf_cfg[0:1] + (self._buf_cfg[0:1] - self._buf_cfg[1:2]) * float(cfg_scale)
            else:
                tsin1 = _sinus_time_embedding(np.array([t0], dtype=np.float32)).reshape(1, 1, 256)
                self._g_single.upload_input(self._in_single["x"], y)
                self._g_single.upload_input(self._in_single["hist"], h_in)
                self._g_single.upload_input(self._in_single["c"], c_in)
                self._g_single.upload_input(self._in_single["tsin"], tsin1)
                self._g_single.compute_static()
                self._out_single.read_into(self._buf_single)
                v = self._buf_single.copy()

            y1 = y + dt * v
            sol_last = y1  # Solver records y1 before adding SDE shift!
            if temperature > 0.0 and sigma > 0.0:
                if step_noises is not None:
                    nz = step_noises[step_idx]
                else:
                    r = rng if rng is not None else np.random.default_rng()
                    nz = r.standard_normal(y.shape).astype(np.float32)
                y = y1 + float(sigma * math.sqrt(temperature) * math.sqrt(abs(dt))) * nz
            else:
                y = y1

        return sol_last.copy()
