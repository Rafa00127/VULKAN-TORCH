"""Qwen-Image 2.1 Wan2.2-layout 2D RGBA VAE on VulkanTorch.

Architecture (matches ComfyUI comfy/ldm/wan/vae2_2.py & comfy/sd.py):
  - temporal_kernel=1, patch_size=1, image_channels=4 (RGBA), z_dim=64, 16x spatial downscale
  - Encoder: dim=96,  dim_mult=[1,2,4,8,8], num_res_blocks=2, temperal_downsample=[False, True, True, True]
  - Decoder: dim=144, dim_mult=[1,2,4,8,8], num_res_blocks=2 (3 per up stage), temperal_upsample=[True, True, True, False]
  - Uses fused Vulkan `vt.rms_norm_nchw(x, gamma, eps=1e-12, silu=...)` (zero NCHW<->NHWC transpose)
  - Uses exact strip-wise execution for high-res (>512x512) decode/encode stages so 2K (2048x2048) fits cleanly in VRAM!
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import vulkantorch as vt

from ._safetensors import SafetensorsFile


# Exact per-channel normalization stats from ComfyUI comfy/latent_formats.py::QwenImage21
LATENTS_MEAN = np.array([
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
], dtype=np.float32).reshape(1, 64, 1, 1)

LATENTS_STD = np.array([
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
], dtype=np.float32).reshape(1, 64, 1, 1)


def process_latent_in(z: np.ndarray) -> np.ndarray:
    """VAE raw latent -> DiT normalized latent."""
    return (z - LATENTS_MEAN) / LATENTS_STD


def process_latent_out(z: np.ndarray) -> np.ndarray:
    """DiT normalized latent -> VAE raw latent."""
    return z * LATENTS_STD + LATENTS_MEAN


def _conv2d_bias(x: vt.Tensor, w: vt.Tensor, b: vt.Tensor,
                 stride: int = 1, pad: int = 0, is_1x1_matmul_thresh: int = 0) -> vt.Tensor:
    # 4D NCHW: x [1, C_in, H, W], w [C_out, C_in, KH, KW], b [C_out]
    # Note: ggml-vulkan automatically fuses CONV_2D + RESHAPE(bias) + ADD!
    y = vt.conv2d(w, x, stride, stride, pad, pad, 1, 1)
    b4 = b.reshape(1, -1, 1, 1)
    return vt.add(y, b4)


def _conv1x1_bias(x: vt.Tensor, w2d: vt.Tensor, b: vt.Tensor, c_in: int, h: int, w_sp: int) -> vt.Tensor:
    """Fast 1x1 conv via conv2d (coopmat1 fused with bias) or matmul."""
    # conv2d_mm with 1x1 F16 weight + fused bias is very fast for large spatial sizes;
    # for small spatial (e.g. 64x64 mid attn), matmul on [HW, C] is even faster.
    if h * w_sp <= 4096:
        # x: [1, C_in, H, W] -> [C_in, HW] -> transpose [HW, C_in] -> linear(w2d [C_out, C_in]) -> [HW, C_out] -> [1, C_out, H, W]
        x2 = x.reshape(c_in, h * w_sp).transpose(0, 1).contiguous()
        y2 = vt.add(vt.linear(x2, w2d), b)  # [HW, C_out]
        return y2.transpose(0, 1).contiguous().reshape(1, -1, h, w_sp)
    w4 = w2d.reshape(-1, c_in, 1, 1)
    return _conv2d_bias(x, w4, b, stride=1, pad=0)


class QwenImage21VAE:
    """Wan2.2-layout 2D RGBA VAE for Qwen-Image 2.1."""

    def __init__(self, path: str, rt: vt.Runtime, f32acc: bool = True):
        self.rt = rt
        self.dev = rt.gpu()
        self.f32acc = f32acc
        self.sf = SafetensorsFile(path)
        self.w: Dict[str, vt.Tensor] = {}
        self._arena_mems: List[vt.Memory] = []
        self._load_weights()

    def _alloc_tensor(self, arr: np.ndarray, ggml_type: int) -> vt.Tensor:
        arr = np.ascontiguousarray(arr)
        mem = vt.Memory(self.dev, arr.nbytes)
        self._arena_mems.append(mem)
        return mem.tensor(list(arr.shape), ggml_type, arr.tobytes())

    def _load_weights(self):
        # Load all needed 2D tensors (skipping unused `time_conv` weights for T=1 single-image mode).
        # Conv weights -> F16 (for KHR_coopmat1 conv2d_mm + 2x less VRAM), norms & biases -> F32.
        # Group into a single contiguous Memory arena to keep Vulkan allocations minimal!
        items = []
        total_bytes = 0
        for name in sorted(self.sf.keys()):
            if "time_conv" in name:
                continue
            shape = self.sf.shape(name)
            is_weight = name.endswith(".weight")
            if is_weight:
                arr = self.sf.load_numpy(name, np.float16)
                # Squeeze temporal dim=1 on 5D CausalConv3d weights: [OC, IC, 1, KH, KW] -> [OC, IC, KH, KW]
                if arr.ndim == 5:
                    assert arr.shape[2] == 1, f"Unexpected temporal kernel in {name}: {arr.shape}"
                    arr = np.ascontiguousarray(arr[:, :, 0, :, :])
                gtype = vt.F16
            else:
                arr = self.sf.load_numpy(name, np.float32)
                # Flatten gamma [C, 1, 1, 1] / [C, 1, 1] -> [C]
                if arr.ndim > 1:
                    arr = np.ascontiguousarray(arr.reshape(-1))
                gtype = vt.F32
            items.append((name, arr, gtype))
            total_bytes += ((arr.nbytes + 15) & ~15) + 16

        mem = vt.Memory(self.dev, total_bytes)
        self._arena_mems.append(mem)
        for name, arr, gtype in items:
            self.w[name] = mem.tensor(list(arr.shape), gtype, arr.tobytes())

    def _resblock(self, x: vt.Tensor, prefix: str, in_c: int, out_c: int, h: int, w: int) -> vt.Tensor:
        # residual: RMS_norm + SiLU -> Conv3x3(pad=1) -> RMS_norm + SiLU -> Conv3x3(pad=1)
        h_in = vt.rms_norm_nchw(x, self.w[f"{prefix}.residual.0.gamma"], 1e-12, True)
        h_in = _conv2d_bias(h_in, self.w[f"{prefix}.residual.2.weight"], self.w[f"{prefix}.residual.2.bias"], 1, 1)
        h_in = vt.rms_norm_nchw(h_in, self.w[f"{prefix}.residual.3.gamma"], 1e-12, True)
        h_in = _conv2d_bias(h_in, self.w[f"{prefix}.residual.6.weight"], self.w[f"{prefix}.residual.6.bias"], 1, 1)
        if in_c != out_c:
            sc = _conv2d_bias(x, self.w[f"{prefix}.shortcut.weight"], self.w[f"{prefix}.shortcut.bias"], 1, 0)
            return vt.add(h_in, sc)
        return vt.add(h_in, x)

    def _attn_block(self, x: vt.Tensor, prefix: str, c: int, h: int, w: int) -> vt.Tensor:
        # Single-head attention on [1, C, H, W] -> HW tokens, dim C (768 enc / 1152 dec)
        xn = vt.rms_norm_nchw(x, self.w[f"{prefix}.norm.gamma"], 1e-12, False)
        hw = h * w
        # to_qkv: [3C, C, 1, 1] -> [3C, C]
        qkv_w = self.w[f"{prefix}.to_qkv.weight"].reshape(3 * c, c)
        qkv_b = self.w[f"{prefix}.to_qkv.bias"]
        x2 = xn.reshape(c, hw).transpose(0, 1).contiguous()  # [HW, C]
        qkv = vt.add(vt.linear(x2, qkv_w), qkv_b)           # [HW, 3C]
        # Split Q, K, V along last dim [HW, 3C] using view_2d
        nb1 = 3 * c * 4
        q = vt.contiguous(vt.view_2d(qkv, c, hw, nb1, 0)).reshape(1, hw, c)
        k = vt.contiguous(vt.view_2d(qkv, c, hw, nb1, c * 4)).reshape(1, hw, c)
        v = vt.contiguous(vt.view_2d(qkv, c, hw, nb1, 2 * c * 4)).reshape(1, hw, c)
        # Scores [1, HW, HW] = (q @ k^T) * (C^-0.5)
        scores = vt.scale(vt.bmm(q, k.transpose(-2, -1)), c ** -0.5)
        probs = vt.soft_max(scores)
        out = vt.bmm(probs, v).reshape(hw, c)  # [HW, C]
        proj_w = self.w[f"{prefix}.proj.weight"].reshape(c, c)
        proj_b = self.w[f"{prefix}.proj.bias"]
        out = vt.add(vt.linear(out, proj_w), proj_b)  # [HW, C]
        out = out.transpose(0, 1).contiguous().reshape(1, c, h, w)
        return vt.add(out, x)

    def _avg_down_shortcut(self, x: vt.Tensor, in_c: int, out_c: int,
                           factor_t: int, factor_s: int, h: int, w: int) -> vt.Tensor:
        """Exact match to Wan2.2 AvgDown3D for single image T=1."""
        if factor_t == 1 and factor_s == 1:
            return x
        # Spatial 2x2 average pool -> [1, in_c, H//2, W//2]
        assert factor_s == 2
        pooled = vt.pool_2d(x, 1, 2, 2, 2, 2, 0.0, 0.0)  # op=1 avg
        if factor_t == 1:
            assert in_c == out_c
            return pooled
        # factor_t == 2 and out_c == 2 * in_c:
        # Even channels 2*c+0 are all zeros (from zero-padded t=0 frame),
        # Odd  channels 2*c+1 are pooled[:, c, :, :]!
        assert factor_t == 2 and out_c == 2 * in_c
        h2, w2 = h // 2, w // 2
        # Build [1, in_c, 2, h2*w2] by concat(zeros, pooled) on axis 1 after reshape -> reshape [1, 2*in_c, h2, w2]
        # Avoid allocating new Memory inside graph: zeros = pooled * 0.0!
        zeros = vt.scale(pooled, 0.0)
        p_flat = pooled.reshape(in_c, 1, h2 * w2)
        z_flat = zeros.reshape(in_c, 1, h2 * w2)
        inter = vt.concat(z_flat, p_flat, 1)  # [in_c, 2, h2*w2]
        return inter.reshape(1, out_c, h2, w2)

    def _dup_up_shortcut(self, x: vt.Tensor, in_c: int, out_c: int,
                         factor_t: int, factor_s: int, h: int, w: int) -> vt.Tensor:
        """Exact match to Wan2.2 DupUp3D(first_chunk=True) for single image T=1."""
        assert factor_s == 2
        if in_c == out_c:
            # Stages 0 & 1 (1152 -> 1152, factor_t=2): exact 2x2 nearest upsample
            return vt.upsample(x, 2, 0)
        if factor_t == 2 and in_c == 2 * out_c:
            # Stage 2 (1152 -> 576, factor_t=2, first_chunk=True):
            # Take odd channels x[:, 1::2, :, :] and 2x2 nearest upsample!
            # x: [1, 2*out_c, h, w] -> [out_c, 2, h*w] -> slice index 1 along dim 1!
            hw = h * w
            # view_3d in ggml ne-space: x_3d has PT [out_c, 2, hw] -> ggml ne=[hw, 2, out_c]
            x3 = x.reshape(out_c, 2, hw)
            # Offset by 1 row of hw floats (hw * 4 bytes), ne=[hw, 1, out_c], nb1=hw*4, nb2=2*hw*4
            odd = vt.contiguous(vt.view_3d(x3, hw, 1, out_c, hw * 4, 2 * hw * 4, hw * 4))
            odd = odd.reshape(1, out_c, h, w)
            return vt.upsample(odd, 2, 0)
        if factor_t == 1 and in_c == 2 * out_c:
            # Stage 3 (576 -> 288, factor_t=1, factor_s=2):
            # Even rows (2y+0) get x[:, 2*oc+0], odd rows (2y+1) get x[:, 2*oc+1], both 2x repeated along W!
            # Trace: x [out_c, 2, h, w] -> permute [out_c, h, 2, w] -> reshape [1, out_c, 2*h, w]
            # Then repeat along W by 2: reshape [out_c*2*h, w, 1] -> concat with self on dim 2 -> [1, out_c, 2*h, 2*w]
            x4 = x.reshape(out_c, 2, h, w)
            x4 = vt.contiguous(vt.permute_pt(x4, 0, 2, 1, 3))  # [out_c, h, 2, w]
            xh = x4.reshape(out_c * 2 * h, w, 1)
            xw = vt.concat(xh, xh, 2)  # [out_c * 2 * h, w, 2]
            return xw.reshape(1, out_c, 2 * h, 2 * w)
        raise ValueError(f"Unsupported DupUp3D config: in_c={in_c} out_c={out_c} ft={factor_t} fs={factor_s}")

    def _run_strip_fn(self, x_np: np.ndarray, fn_builder, scale: int = 1, halo: int = 0,
                      max_elems: int = 1 << 24) -> np.ndarray:
        """Run a Vulkan sub-graph on horizontal strips with exact halo overlap (matches WanVAE strip_apply)."""
        if x_np.ndim == 3:
            x_np = x_np[None]
        b, c, h, w = x_np.shape
        n_strips = max(1, math.ceil((x_np.size * scale * scale) / max_elems))
        if n_strips <= 1:
            g = vt.Graph(self.rt)
            g.set_matmul_f32acc(self.f32acc)
            with g:
                xi = g.input([b, c, h, w], x_np)
                yi = fn_builder(g, xi, h, w)
                g.output(yi)
            g.compute()
            y = yi.numpy()
            return y[None] if y.ndim == 3 else y

        step = math.ceil(h / n_strips)
        out = None
        for a in range(0, h, step):
            b_end = min(h, a + step)
            lo = max(0, a - halo)
            hi = min(h, b_end + halo)
            strip_np = np.ascontiguousarray(x_np[:, :, lo:hi, :])
            sh = hi - lo
            g = vt.Graph(self.rt)
            g.set_matmul_f32acc(self.f32acc)
            with g:
                xi = g.input([b, c, sh, w], strip_np)
                yi = fn_builder(g, xi, sh, w)
                g.output(yi)
            g.compute()
            y_np = yi.numpy()
            if y_np.ndim == 3:
                y_np = y_np[None]
            crop_lo = (a - lo) * scale
            crop_hi = crop_lo + (b_end - a) * scale
            y_crop = y_np[:, :, crop_lo:crop_hi, :]
            if out is None:
                out = np.empty((b, y_crop.shape[1], h * scale, y_crop.shape[3]), dtype=np.float32)
            out[:, :, a * scale:b_end * scale, :] = y_crop
        return out

    def encode(self, image_rgba_or_rgb: np.ndarray) -> np.ndarray:
        """Encode image [H, W, 3|4] or [1, H, W, 3|4] in [0, 1] float32 -> normalized DiT latent [1, 64, H//16, W//16].

        Wait: returns RAW VAE latent (same as ComfyUI `vae.encode`), call `process_latent_in` before feeding DiT!
        """
        img = np.asarray(image_rgba_or_rgb, dtype=np.float32)
        if img.ndim == 3:
            img = img[None]
        assert img.ndim == 4
        # Pad RGB -> RGBA with opaque alpha = 1.0 (matches ComfyUI pad_channel_value=1.0)
        if img.shape[-1] == 3:
            alpha = np.ones((*img.shape[:3], 1), dtype=np.float32)
            img = np.concatenate([img, alpha], axis=-1)
        elif img.shape[-1] > 4:
            img = img[..., :4]
        # ComfyUI process_input: [0, 1] -> [-1, 1], NHWC -> NCHW
        x_np = np.ascontiguousarray(np.transpose(img * 2.0 - 1.0, (0, 3, 1, 2)))
        _, _, H, W = x_np.shape
        assert H % 16 == 0 and W % 16 == 0, f"VAE encode requires H,W % 16 == 0, got {H}x{W}"

        # For <= 1024x1024, run entire encoder in a single Vulkan graph (peak intermediate ~384 MB -> fast!).
        # For > 1024x1024 (e.g. 2K), run stage 0 in strips then stages 1..4 + mid + head in one graph.
        if H * W <= 1024 * 1024:
            g = vt.Graph(self.rt)
            g.set_matmul_f32acc(self.f32acc)
            with g:
                x = g.input([1, 4, H, W], x_np)
                x = _conv2d_bias(x, self.w["encoder.conv1.weight"], self.w["encoder.conv1.bias"], 1, 1)
                x = self._encode_stages(x, H, W, start_stage=0)
                g.output(x)
            g.compute()
            y = x.numpy()
            return y[None] if y.ndim == 3 else y

        # High-res (>1MP, e.g. 2K): run conv1 + stage 0 in GPU-native horizontal strips
        # inside ONE graph (zero 400+ MB PCIe roundtrip), then stages 1..4 + mid + head.
        # Stage 0 has conv1 (r=1) + 2 ResBlocks (r=4) + downsample2d (r=1) = halo 6; step multiple of 2.
        n_strips = max(2, math.ceil((96 * H * W) / (1 << 24)))
        step = ((math.ceil(H / n_strips) + 1) // 2) * 2
        halo = 6
        g = vt.Graph(self.rt, max_nodes=max(8192, 2048 + n_strips * 256))
        g.set_matmul_f32acc(self.f32acc)
        with g:
            x_full = g.input([1, 4, H, W], x_np)
            strips = []
            for a in range(0, H, step):
                b_end = min(H, a + step)
                lo = max(0, (a - halo) & ~1)
                hi = min(H, (b_end + halo + 1) & ~1)
                sh = hi - lo
                sv = vt.view_4d(x_full, W, sh, 4, 1, W * 4, H * W * 4, 4 * H * W * 4, lo * W * 4)
                s = vt.contiguous(sv)
                s = _conv2d_bias(s, self.w["encoder.conv1.weight"], self.w["encoder.conv1.bias"], 1, 1)
                s = self._encode_one_stage(s, 0, 96, 96, False, True, sh, W)
                w2, h2 = W // 2, sh // 2
                c_lo = (a - lo) // 2
                c_h = (b_end - a) // 2
                ov = vt.view_4d(s, w2, c_h, 96, 1, w2 * 4, h2 * w2 * 4, 96 * h2 * w2 * 4, c_lo * w2 * 4)
                strips.append(vt.contiguous(ov))  # [96, c_h, W//2]
            x = strips[0]
            for st in strips[1:]:
                x = vt.concat(x, st, 1)
            x = x.reshape(1, 96, H // 2, W // 2)
            x = self._encode_stages(x, H // 2, W // 2, start_stage=1)
            g.output(x)
        g.compute()
        y = x.numpy()
        return y[None] if y.ndim == 3 else y

    def _encode_one_stage(self, x: vt.Tensor, idx: int, in_c: int, out_c: int,
                          t_down: bool, down_flag: bool, h: int, w: int) -> vt.Tensor:
        x_copy = x
        c = in_c
        for r in range(2):
            x = self._resblock(x, f"encoder.downsamples.{idx}.downsamples.{r}", c, out_c, h, w)
            c = out_c
        if down_flag:
            # ZeroPad2d((0, 1, 0, 1)) -> pad_ext(lp0=0, rp0=1, lp1=0, rp1=1)
            xp = vt.pad_ext(x, 0, 1, 0, 1)
            x = _conv2d_bias(
                xp,
                self.w[f"encoder.downsamples.{idx}.downsamples.2.resample.1.weight"],
                self.w[f"encoder.downsamples.{idx}.downsamples.2.resample.1.bias"],
                stride=2, pad=0,
            )
        sc = self._avg_down_shortcut(x_copy, in_c, out_c, 2 if t_down else 1, 2 if down_flag else 1, h, w)
        return vt.add(x, sc)

    def _encode_stages(self, x: vt.Tensor, h: int, w: int, start_stage: int = 0) -> vt.Tensor:
        # dims = [96, 96, 192, 384, 768, 768]
        stages = [
            (96,  96,  False, True),
            (96,  192, True,  True),
            (192, 384, True,  True),
            (384, 768, True,  True),
            (768, 768, False, False),
        ]
        for i in range(start_stage, len(stages)):
            in_c, out_c, t_down, down_flag = stages[i]
            x = self._encode_one_stage(x, i, in_c, out_c, t_down, down_flag, h, w)
            if down_flag:
                h //= 2
                w //= 2

        # Middle: ResBlock -> AttentionBlock -> ResBlock
        x = self._resblock(x, "encoder.middle.0", 768, 768, h, w)
        x = self._attn_block(x, "encoder.middle.1", 768, h, w)
        x = self._resblock(x, "encoder.middle.2", 768, 768, h, w)

        # Head: RMS_norm + SiLU -> Conv3x3(768 -> 128) -> conv1(128 -> 128) -> chunk(2)[0] (mu: 64 ch)
        x = vt.rms_norm_nchw(x, self.w["encoder.head.0.gamma"], 1e-12, True)
        x = _conv2d_bias(x, self.w["encoder.head.2.weight"], self.w["encoder.head.2.bias"], 1, 1)
        x = _conv2d_bias(x, self.w["conv1.weight"], self.w["conv1.bias"], 1, 0)
        # First 64 channels = mu
        hw = h * w
        mu = vt.contiguous(vt.view_4d(x, w, h, 64, 1, w * 4, hw * 4, 64 * hw * 4, 0))
        return mu

    def decode(self, z_raw: np.ndarray) -> np.ndarray:
        """Decode raw VAE latent [1, 64, h, w] -> image [1, H, W, 4] RGBA float32 in [0, 1].

        Runs the ENTIRE decoder in a single Vulkan graph using GPU-native horizontal strips
        for the high-res upsample tail (zero multi-GB PCIe roundtrips; ~4x faster at 1K/2K).
        """
        z_np = np.ascontiguousarray(z_raw, dtype=np.float32)
        if z_np.ndim == 3:
            z_np = z_np[None]
        _, c, lh, lw = z_np.shape
        assert c == 64

        H_out, W_out = lh * 16, lw * 16
        # Keep peak strip working set around ~160M floats (~640 MB) so ggml_gallocr reuses
        # VRAM cleanly across strips on 12-24 GB GPUs without ever touching host RAM.
        use_stage2_strips = (lh * lw > 4096)
        if use_stage2_strips:
            n_strips = max(4, math.ceil((288 * H_out * W_out) / 160_000_000))
            n_strips = min(n_strips, lh * 4)
        else:
            n_strips = max(1, math.ceil((288 * H_out * W_out) / 160_000_000))
            n_strips = min(n_strips, lh * 8)

        g = vt.Graph(self.rt, max_nodes=max(8192, 2048 + n_strips * 512))
        g.set_matmul_f32acc(self.f32acc)
        with g:
            zi = g.input([1, 64, lh, lw], z_np)
            x = _conv2d_bias(zi, self.w["conv2.weight"], self.w["conv2.bias"], 1, 0)
            x = _conv2d_bias(x, self.w["decoder.conv1.weight"], self.w["decoder.conv1.bias"], 1, 1)
            x = self._resblock(x, "decoder.middle.0", 1152, 1152, lh, lw)
            x = self._attn_block(x, "decoder.middle.1", 1152, lh, lw)
            x = self._resblock(x, "decoder.middle.2", 1152, 1152, lh, lw)
            # Stage 0: 1152 -> 1152, up2x (t_up=True)
            x = self._decode_one_stage(x, 0, 1152, 1152, True, True, lh, lw)
            # Stage 1: 1152 -> 1152, up2x (t_up=True)
            x = self._decode_one_stage(x, 1, 1152, 1152, True, True, lh * 2, lw * 2)

            if not use_stage2_strips:
                # Stage 2: 1152 -> 576, up2x (t_up=True) -> [1, 576, 8*lh, 8*lw]
                x = self._decode_one_stage(x, 2, 1152, 576, True, True, lh * 4, lw * 4)
                h2, w2 = lh * 8, lw * 8
                if n_strips <= 1:
                    x = self._decode_one_stage(x, 3, 576, 288, False, True, h2, w2)
                    x = self._decode_one_stage(x, 4, 288, 144, False, False, h2 * 2, w2 * 2)
                    x = vt.rms_norm_nchw(x, self.w["decoder.head.0.gamma"], 1e-12, True)
                    out = _conv2d_bias(x, self.w["decoder.head.2.weight"], self.w["decoder.head.2.bias"], 1, 1)
                else:
                    # Fused Stage 3 + Stage 4 + Head in GPU strips (exact receptive field halo = 10 -> 11)
                    halo = 11
                    step = math.ceil(h2 / n_strips)
                    strips = []
                    for a in range(0, h2, step):
                        b_end = min(h2, a + step)
                        lo = max(0, a - halo)
                        hi = min(h2, b_end + halo)
                        sh = hi - lo
                        sv = vt.view_4d(x, w2, sh, 576, 1, w2 * 4, h2 * w2 * 4, 576 * h2 * w2 * 4, lo * w2 * 4)
                        s = vt.contiguous(sv)
                        s = self._decode_one_stage(s, 3, 576, 288, False, True, sh, w2)
                        s = self._decode_one_stage(s, 4, 288, 144, False, False, sh * 2, w2 * 2)
                        s = vt.rms_norm_nchw(s, self.w["decoder.head.0.gamma"], 1e-12, True)
                        s = _conv2d_bias(s, self.w["decoder.head.2.weight"], self.w["decoder.head.2.bias"], 1, 1)
                        w3, h3 = w2 * 2, sh * 2
                        crop_lo = (a - lo) * 2
                        crop_h = (b_end - a) * 2
                        ov = vt.view_4d(s, w3, crop_h, 4, 1, w3 * 4, h3 * w3 * 4, 4 * h3 * w3 * 4, crop_lo * w3 * 4)
                        strips.append(vt.contiguous(ov))  # [4, crop_h, W_out]
                    out = strips[0]
                    for st in strips[1:]:
                        out = vt.concat(out, st, 1)
            else:
                # >1MP (e.g. 2K): fuse Stage 2 + Stage 3 + Stage 4 + Head in GPU strips from Stage 1
                # Exact receptive field halo in Stage 1 coords: 6 + ceil(11/2) = 12 -> 13
                h1, w1 = lh * 4, lw * 4
                halo = 13
                step = math.ceil(h1 / n_strips)
                strips = []
                for a in range(0, h1, step):
                    b_end = min(h1, a + step)
                    lo = max(0, a - halo)
                    hi = min(h1, b_end + halo)
                    sh = hi - lo
                    sv = vt.view_4d(x, w1, sh, 1152, 1, w1 * 4, h1 * w1 * 4, 1152 * h1 * w1 * 4, lo * w1 * 4)
                    s = vt.contiguous(sv)
                    s = self._decode_one_stage(s, 2, 1152, 576, True, True, sh, w1)
                    s = self._decode_one_stage(s, 3, 576, 288, False, True, sh * 2, w1 * 2)
                    s = self._decode_one_stage(s, 4, 288, 144, False, False, sh * 4, w1 * 4)
                    s = vt.rms_norm_nchw(s, self.w["decoder.head.0.gamma"], 1e-12, True)
                    s = _conv2d_bias(s, self.w["decoder.head.2.weight"], self.w["decoder.head.2.bias"], 1, 1)
                    w4, h4 = w1 * 4, sh * 4
                    crop_lo = (a - lo) * 4
                    crop_h = (b_end - a) * 4
                    ov = vt.view_4d(s, w4, crop_h, 4, 1, w4 * 4, h4 * w4 * 4, 4 * h4 * w4 * 4, crop_lo * w4 * 4)
                    strips.append(vt.contiguous(ov))  # [4, crop_h, W_out]
                out = strips[0]
                for st in strips[1:]:
                    out = vt.concat(out, st, 1)

            g.output(out)
        g.compute()
        x_np = out.numpy()
        if x_np.ndim == 3:
            x_np = x_np[None]
        # NCHW -> NHWC, [-1, 1] -> [0, 1] clamped
        img = np.clip((np.transpose(x_np, (0, 2, 3, 1)) + 1.0) * 0.5, 0.0, 1.0)
        return np.ascontiguousarray(img, dtype=np.float32)

    def _decode_one_stage(self, x: vt.Tensor, idx: int, in_c: int, out_c: int,
                          t_up: bool, up_flag: bool, h: int, w: int) -> vt.Tensor:
        x_in = x
        c = in_c
        for r in range(3):  # num_res_blocks + 1 = 3
            x = self._resblock(x, f"decoder.upsamples.{idx}.upsamples.{r}", c, out_c, h, w)
            c = out_c
        if up_flag:
            x = vt.upsample(x, 2, 0)  # nearest 2x
            x = _conv2d_bias(
                x,
                self.w[f"decoder.upsamples.{idx}.upsamples.3.resample.1.weight"],
                self.w[f"decoder.upsamples.{idx}.upsamples.3.resample.1.bias"],
                stride=1, pad=1,
            )
            sc = self._dup_up_shortcut(x_in, in_c, out_c, 2 if t_up else 1, 2, h, w)
            return vt.add(x, sc)
        return x
