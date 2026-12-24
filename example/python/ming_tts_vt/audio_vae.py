"""Ming-3.0-tts-tiny 44.1 kHz AudioVAE (Decoder + Encoder + ISTFT) on VulkanTorch.

Architecture:
  - Decoder: fc1(64->896) -> LinearUpsample(4x, align_corners=False)
             -> 24L Qwen2 (hidden=896, H=14, KV=2, D=64, FFN=4864, sliding_window=64, theta=1e6)
             -> ISTFTHead(896->3530, n_fft=3528, hop=882, padding='same')
  - Encoder: framing(882, hop=882) -> fc1(882->896) -> fc2(896->896)
             -> 24L Qwen2 (sliding_window=64) -> pad_patch_insert_cls(4)
             -> 4L Qwen2 aggregator (sliding_window=64) -> take CLS -> fc3(896->128)
             -> DiagonalGaussianDistribution (mean + (softplus(scale)+1e-4)*noise)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import vulkantorch as vt


def linear_upsample_1d(x_t_c: np.ndarray, scale_factor: int = 4) -> np.ndarray:
    """Exact match to ``torch.nn.Upsample(scale_factor=4, mode='linear', align_corners=False)``.

    Input: ``[T, C]`` float32 -> Output: ``[T * scale_factor, C]`` float32.
    """
    t_in, _c = x_t_c.shape
    t_out = t_in * scale_factor
    coord = (np.arange(t_out, dtype=np.float32) + 0.5) / float(scale_factor) - 0.5
    coord = np.clip(coord, 0.0, float(t_in - 1))
    i0 = np.floor(coord).astype(np.int64)
    i1 = np.minimum(i0 + 1, t_in - 1)
    w1 = (coord - i0.astype(np.float32))[:, None]
    w0 = 1.0 - w1
    return (w0 * x_t_c[i0] + w1 * x_t_c[i1]).astype(np.float32)


def make_sliding_window_causal_mask_f16(seq_len: int, window: int = 64) -> np.ndarray:
    """F16 causal + sliding-window mask ``[seq_len, seq_len]``: 0 for ``r - window < c <= r``, else -inf."""
    r = np.arange(seq_len, dtype=np.int32)[:, None]
    c = np.arange(seq_len, dtype=np.int32)[None, :]
    # Qwen2 HF sliding_window=64: allows keys j where i - 64 < j <= i (i.e. i - j < 64, window of 64 tokens)
    ok = (c <= r) & ((r - c) < window)
    return np.where(ok, 0.0, -np.inf).astype(np.float16)


def _qwen2_stack(
    x: vt.Tensor,
    pos: vt.Tensor,
    mask_f16: vt.Tensor,
    w: Dict[str, vt.Tensor],
    prefix: str,
    *,
    num_layers: int,
    hidden_size: int = 896,
    num_heads: int = 14,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    rope_theta: float = 1_000_000.0,
    eps: float = 1e-6,
) -> vt.Tensor:
    """Run a stack of Qwen2 layers with NeoX RoPE (mode=2) and sliding-window FlashAttention."""
    t_len = x.shape[0]
    scale = float(1.0 / math.sqrt(head_dim))

    for i in range(num_layers):
        lp = f"{prefix}.layers.{i}"
        h = vt.mul(vt.rms_norm(x, eps), w[f"{lp}.input_layernorm.weight"])

        q = vt.add(vt.linear(h, w[f"{lp}.self_attn.q_proj.weight"]), w[f"{lp}.self_attn.q_proj.bias"])
        k = vt.add(vt.linear(h, w[f"{lp}.self_attn.k_proj.weight"]), w[f"{lp}.self_attn.k_proj.bias"])
        v = vt.add(vt.linear(h, w[f"{lp}.self_attn.v_proj.weight"]), w[f"{lp}.self_attn.v_proj.bias"])

        # PT [1, T, H, D] -> ggml [D, H, T, 1] for NeoX RoPE (mode=2)
        q = vt.rope(vt.reshape(q, [1, t_len, num_heads, head_dim]), pos, head_dim, 2, 0, rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
        k = vt.rope(vt.reshape(k, [1, t_len, num_kv_heads, head_dim]), pos, head_dim, 2, 0, rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
        v = vt.reshape(v, [1, t_len, num_kv_heads, head_dim])

        # FlashAttention expects Q: PT [H, T, D] F32; K, V: PT [H_kv, T, D] F16; mask: PT [T, T] F16
        qf = vt.contiguous(vt.permute_pt(q, 0, 2, 1, 3))
        kf = vt.cast(vt.contiguous(vt.permute_pt(k, 0, 2, 1, 3)), vt.F16)
        vf = vt.cast(vt.contiguous(vt.permute_pt(v, 0, 2, 1, 3)), vt.F16)

        # flash_attn returns PT [T, H, D] F32
        attn = vt.flash_attn(qf, kf, vf, mask_f16, scale)
        attn = vt.reshape(vt.contiguous(attn), [t_len, hidden_size])
        attn = vt.linear(attn, w[f"{lp}.self_attn.o_proj.weight"])
        x = vt.add(x, attn)

        # SwiGLU MLP
        h2 = vt.mul(vt.rms_norm(x, eps), w[f"{lp}.post_attention_layernorm.weight"])
        gate = vt.silu(vt.linear(h2, w[f"{lp}.mlp.gate_proj.weight"]))
        up = vt.linear(h2, w[f"{lp}.mlp.up_proj.weight"])
        mlp_out = vt.linear(vt.mul(gate, up), w[f"{lp}.mlp.down_proj.weight"])
        x = vt.add(x, mlp_out)

    return vt.mul(vt.rms_norm(x, eps), w[f"{prefix}.norm.weight"])


def istft_same_np(spec_pred_t_3530: np.ndarray, window: np.ndarray, n_fft: int = 3528, hop_length: int = 882) -> np.ndarray:
    """Exact NumPy equivalent of ``istft.py`` ``ISTFTHead`` (padding='same', non-streaming).

    Input: ``spec_pred_t_3530`` shape ``[T, n_fft + 2]`` float32.
    Output: 1D float32 waveform of length ``T * hop_length``.
    """
    t_len, feat = spec_pred_t_3530.shape
    half = feat // 2  # 1765 = n_fft // 2 + 1
    mag = spec_pred_t_3530[:, :half].astype(np.float64)
    phase = spec_pred_t_3530[:, half:].astype(np.float64)

    mag = np.minimum(np.exp(mag), 100.0)
    spec = mag * (np.cos(phase) + 1j * np.sin(phase))  # [T, n_fft//2 + 1]

    win = window.astype(np.float64)
    ifft = np.fft.irfft(spec, n=n_fft, axis=-1, norm="backward") * win[None, :]  # [T, n_fft]

    out_size = (t_len - 1) * hop_length + n_fft
    y = np.zeros(out_size, dtype=np.float64)
    win_env = np.zeros(out_size, dtype=np.float64)
    win_sq = win * win

    # Vectorized overlap-add via strided accumulation (T is typically 100..1000 -> <1ms)
    for t in range(t_len):
        s = t * hop_length
        y[s : s + n_fft] += ifft[t]
        win_env[s : s + n_fft] += win_sq

    pad = (n_fft - hop_length) // 2  # 1323
    y = y[pad:-pad]
    win_env = win_env[pad:-pad]
    return (y / win_env).astype(np.float32)


class AudioVAEDecoderRunner:
    """44.1 kHz AudioVAE Decoder on VulkanTorch."""

    def __init__(self, exec_ctx, weights: Dict[str, vt.Tensor], audio_cfg: dict, istft_window: np.ndarray):
        self.exec_ctx = exec_ctx
        self.gpu = exec_ctx.gpu()
        self.w = weights
        self.patch_size = int(audio_cfg.get("patch_size", 4))
        dec_cfg = audio_cfg["dec_kwargs"]
        bb = dec_cfg["backbone"]
        self.latent_dim = int(dec_cfg["latent_dim"])
        self.hop_length = int(dec_cfg["output_dim"])  # 882
        self.n_fft = self.hop_length * 4              # 3528
        self.hidden_size = int(bb["hidden_size"])
        self.num_layers = int(bb["num_hidden_layers"])
        self.num_heads = int(bb["num_attention_heads"])
        self.num_kv_heads = int(bb["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.rope_theta = float(bb["rope_theta"])
        self.sliding_window = int(bb.get("sliding_window", 64))
        self.eps = float(bb.get("rms_norm_eps", 1e-6))
        self.window = istft_window.astype(np.float32)

    def decode(self, latents: np.ndarray) -> np.ndarray:
        """Decode ``[T, 64]`` or ``[1, T, 64]`` latents into 1D 44.1 kHz float32 waveform."""
        z = np.ascontiguousarray(latents, dtype=np.float32)
        if z.ndim == 3:
            assert z.shape[0] == 1
            z = z[0]
        t_lat = z.shape[0]

        # Step 1: fc1 (64 -> 896) on GPU
        g1 = vt.Graph(self.exec_ctx, self.gpu)
        g1.enter()
        z_in = g1.input([t_lat, self.latent_dim], z)
        h1 = vt.add(vt.linear(z_in, self.w["audio.decoder.fc1.weight"]), self.w["audio.decoder.fc1.bias"])
        h1.mark_output()
        g1.exit()
        g1.set_matmul_f32acc(True)
        g1.alloc_static()
        g1.compute_static()
        h1_np = np.frombuffer(h1.to_bytes(), dtype=np.float32).reshape(t_lat, self.hidden_size)

        # Step 2: 4x linear upsample (align_corners=False)
        if self.patch_size != -1:
            h_up = linear_upsample_1d(h1_np, self.patch_size)
        else:
            h_up = h1_np
        t_up = h_up.shape[0]

        # Step 3: 24L Qwen2 (sliding_window=64) + ISTFTHead linear projection on GPU
        mask_np = make_sliding_window_causal_mask_f16(t_up, self.sliding_window)
        mask_mem = vt.Memory(self.gpu, mask_np.nbytes)
        mask_t = mask_mem.tensor([t_up, t_up], vt.F16, mask_np.tobytes())

        g2 = vt.Graph(self.exec_ctx, self.gpu, max_nodes=16384)
        g2.enter()
        x_in = g2.input([t_up, self.hidden_size], h_up)
        pos = g2.input_i32([t_up], np.arange(t_up, dtype=np.int32))
        x = _qwen2_stack(
            x_in, pos, mask_t, self.w, "audio.decoder.decoder",
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_theta=self.rope_theta,
            eps=self.eps,
        )
        spec_pred = vt.add(vt.linear(x, self.w["audio.decoder.head.out.weight"]), self.w["audio.decoder.head.out.bias"])
        spec_pred.mark_output()
        g2.exit()
        g2.set_matmul_f32acc(True)
        g2.alloc_static()
        g2.compute_static()

        spec_np = np.frombuffer(spec_pred.to_bytes(), dtype=np.float32).reshape(t_up, self.n_fft + 2)
        return istft_same_np(spec_np, self.window, n_fft=self.n_fft, hop_length=self.hop_length)


class AudioVAEEncoderRunner:
    """44.1 kHz AudioVAE Encoder on VulkanTorch (for zero-shot voice cloning with prompt_waveform)."""

    def __init__(self, exec_ctx, weights: Dict[str, vt.Tensor], audio_cfg: dict):
        self.exec_ctx = exec_ctx
        self.gpu = exec_ctx.gpu()
        self.w = weights
        self.patch_size = int(audio_cfg.get("patch_size", 4))
        enc_cfg = audio_cfg["enc_kwargs"]
        bb = enc_cfg["backbone"]
        self.input_dim = int(enc_cfg["input_dim"])
        self.hop_size = int(enc_cfg.get("hop_size", 882))
        self.latent_dim = int(enc_cfg["latent_dim"])
        self.hidden_size = int(bb["hidden_size"])
        self.num_layers = int(bb["num_hidden_layers"])
        self.num_heads = int(bb["num_attention_heads"])
        self.num_kv_heads = int(bb["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.rope_theta = float(bb["rope_theta"])
        self.sliding_window = int(bb.get("sliding_window", 64))
        self.eps = float(bb.get("rms_norm_eps", 1e-6))

    def encode_posterior(self, waveform_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Encode 1D 44.1 kHz float32 waveform -> ``(mean [N, 64], std [N, 64])``."""
        wav = np.ascontiguousarray(waveform_1d, dtype=np.float32).reshape(-1)
        n_frames = (len(wav) + self.hop_size - 1) // self.hop_size
        expected_len = (n_frames - 1) * self.hop_size + self.input_dim
        if expected_len > len(wav):
            wav = np.pad(wav, (0, expected_len - len(wav)), mode="constant")
        if self.input_dim == self.hop_size:
            frames = np.ascontiguousarray(wav.reshape(n_frames, self.input_dim))
        else:
            frames = np.stack([wav[i * self.hop_size : i * self.hop_size + self.input_dim] for i in range(n_frames)])

        # Pass 1: fc1 -> fc2 -> 24L Qwen2 encoder
        mask1_np = make_sliding_window_causal_mask_f16(n_frames, self.sliding_window)
        mask1_mem = vt.Memory(self.gpu, mask1_np.nbytes)
        mask1_t = mask1_mem.tensor([n_frames, n_frames], vt.F16, mask1_np.tobytes())

        g1 = vt.Graph(self.exec_ctx, self.gpu, max_nodes=16384)
        g1.enter()
        f_in = g1.input([n_frames, self.input_dim], frames)
        pos1 = g1.input_i32([n_frames], np.arange(n_frames, dtype=np.int32))
        x = vt.linear(f_in, self.w["audio.encoder.fc1.weight"])
        x = vt.add(vt.linear(x, self.w["audio.encoder.fc2.weight"]), self.w["audio.encoder.fc2.bias"])
        x = _qwen2_stack(
            x, pos1, mask1_t, self.w, "audio.encoder.encoder",
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_theta=self.rope_theta,
            eps=self.eps,
        )
        x.mark_output()
        g1.exit()
        g1.set_matmul_f32acc(True)
        g1.alloc_static()
        g1.compute_static()
        enc_np = np.frombuffer(x.to_bytes(), dtype=np.float32).reshape(n_frames, self.hidden_size)

        # Pass 2: pad_patch_insert_cls -> 4L Qwen2 aggregator -> take CLS -> fc3
        if self.patch_size != -1:
            rem = n_frames % self.patch_size
            if rem:
                enc_np = np.pad(enc_np, ((0, self.patch_size - rem), (0, 0)), mode="constant")
            n_patches = enc_np.shape[0] // self.patch_size
            cls_np = np.frombuffer(self.w["audio.encoder.cls_embed"].to_bytes(), dtype=np.float32).reshape(1, 1, self.hidden_size)
            cls_rep = np.broadcast_to(cls_np, (n_patches, 1, self.hidden_size))
            patched = np.concatenate([enc_np.reshape(n_patches, self.patch_size, self.hidden_size), cls_rep], axis=1)
            agg_in_np = np.ascontiguousarray(patched.reshape(n_patches * (self.patch_size + 1), self.hidden_size))
            t_agg = agg_in_np.shape[0]

            mask2_np = make_sliding_window_causal_mask_f16(t_agg, self.sliding_window)
            mask2_mem = vt.Memory(self.gpu, mask2_np.nbytes)
            mask2_t = mask2_mem.tensor([t_agg, t_agg], vt.F16, mask2_np.tobytes())

            g2 = vt.Graph(self.exec_ctx, self.gpu, max_nodes=8192)
            g2.enter()
            a_in = g2.input([t_agg, self.hidden_size], agg_in_np)
            pos2 = g2.input_i32([t_agg], np.arange(t_agg, dtype=np.int32))
            a_out = _qwen2_stack(
                a_in, pos2, mask2_t, self.w, "audio.encoder.aggregator",
                num_layers=4,
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rope_theta=self.rope_theta,
                eps=self.eps,
            )
            # Take every (patch_size + 1)-th token (the CLS at index patch_size)
            cls_ids = g2.input_i32([n_patches], (np.arange(n_patches, dtype=np.int32) * (self.patch_size + 1) + self.patch_size))
            cls_h = vt.get_rows(a_out, cls_ids)
            h_out = vt.add(vt.linear(cls_h, self.w["audio.encoder.fc3.weight"]), self.w["audio.encoder.fc3.bias"])
            h_out.mark_output()
            g2.exit()
            g2.set_matmul_f32acc(True)
            g2.alloc_static()
            g2.compute_static()
            h_np = np.frombuffer(h_out.to_bytes(), dtype=np.float32).reshape(n_patches, self.latent_dim * 2)
        else:
            g2 = vt.Graph(self.exec_ctx, self.gpu)
            g2.enter()
            a_in = g2.input([n_frames, self.hidden_size], enc_np)
            h_out = vt.add(vt.linear(a_in, self.w["audio.encoder.fc3.weight"]), self.w["audio.encoder.fc3.bias"])
            h_out.mark_output()
            g2.exit()
            g2.set_matmul_f32acc(True)
            g2.alloc_static()
            g2.compute_static()
            h_np = np.frombuffer(h_out.to_bytes(), dtype=np.float32).reshape(n_frames, self.latent_dim * 2)

        mean = h_np[:, : self.latent_dim]
        scale = h_np[:, self.latent_dim :]
        # Numerically stable softplus(x) + 1e-4
        std = (np.log1p(np.exp(-np.abs(scale))) + np.maximum(scale, 0.0) + 1e-4).astype(np.float32)
        return mean.astype(np.float32), std

    def encode_latent(
        self,
        waveform_1d: np.ndarray,
        *,
        rng: Optional[np.random.Generator] = None,
        noise: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Sample ``[N, 64]`` acoustic latent from waveform."""
        mean, std = self.encode_posterior(waveform_1d)
        if noise is None:
            r = rng if rng is not None else np.random.default_rng()
            noise = r.standard_normal(mean.shape).astype(np.float32)
        return (mean + std * noise.astype(np.float32)).astype(np.float32)
