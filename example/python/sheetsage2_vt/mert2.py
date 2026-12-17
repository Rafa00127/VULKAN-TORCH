"""MERT-v2-FullSong encoder + SheetSage2 adapter mixing in vulkantorch.

Architecture (from ``modeling_mert2.py`` and ``modeling_sheetsage2.py``):
  waveform [24 kHz mono] -> power log-mel (CPU NumPy/SciPy, f32, exact
  torchaudio semantics) -> 3 ConvNext blocks (128/512/1024, strides 1/2/2,
  depths 3/4/5, GRN) -> 24 Conformer blocks (hidden 1024, 16 heads x 64,
  NEOX RoPE base 10000, depthwise conv k=31) -> softmax(layer_weight) mix over
  the subsampling output and all 24 block outputs -> encoder_projection
  (Linear 1024->512) = memory [T, 512].

The SheetSage2 adapter LoRA updates are merged into the Conformer attention
projections at conversion time:  W += (B @ A) * (lora_alpha / lora_rank) = 2*B@A.
"""
import time

import numpy as np

import vulkantorch as vt

SAMPLE_RATE = 24000
HOP = 240
N_FFT = 2048
WIN_LENGTH = 2048
N_MELS = 128
FRAME_RATE = 25.0
INPUTS_TO_LOGITS_RATIO = 960
HIDDEN = 1024
HEADS = 16
HEAD_DIM = 64
INTERMEDIATE = 4096
NUM_LAYERS = 24
CONV_KERNEL = 31
LAYER_NORM_EPS = 1e-5
SUBSAMPLING_LN_EPS = 1e-6
ROPE_BASE = 10000.0
MINIMUM_SAMPLES = 1025

# F32 accumulation for matmul / flash-attention when weights are reduced
# precision; harmless for F32 weights and required for the F16 bundle.
F32_ACC = True


def set_acc(g):
    if F32_ACC:
        g.set_matmul_f32acc(True)


# ---------------------------------------------------------------------------
# mel frontend (host, float32)
# ---------------------------------------------------------------------------

def mel_frontend(waveform, mel_mean, mel_std, fb, window):
    """Power log-mel features, matching torchaudio's Spectrogram/MelScale/AmplitudeToDB.

    waveform: float32 [samples] (already padded to the model window). Returns
    float32 [frames - 1, 128] (time-major, normalized).
    """
    from scipy.fft import rfft
    from numpy.lib.stride_tricks import sliding_window_view

    waveform = np.asarray(waveform, dtype=np.float32)
    pad = N_FFT // 2
    padded = np.pad(waveform, (pad, pad), mode="reflect")
    nframes = 1 + (len(padded) - N_FFT) // HOP
    frames = sliding_window_view(padded, N_FFT)[::HOP][:nframes]
    # window from the checkpoint (float32 hann periodic); multiplied in f32
    spec = frames.astype(np.float32, copy=False) * window[None, :]
    fft = rfft(spec, n=N_FFT, axis=1, workers=-1).astype(np.complex64, copy=False)
    power = (fft.real * fft.real + fft.imag * fft.imag).astype(np.float32, copy=False)
    mel = power @ fb                                      # [nframes, 128]
    np.maximum(mel, np.float32(1e-10), out=mel)
    mel = (np.float32(10.0) * np.log10(mel)).astype(np.float32, copy=False)
    mel = mel[:-1]                                        # drop last frame (torchaudio quirk)
    std = np.maximum(mel_std, np.float32(1e-5))
    mel = (mel - mel_mean[None, :]) / std[None, :]
    return mel.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# graph helpers
# ---------------------------------------------------------------------------

def _affine_ln(x, w, name, eps):
    y = vt.layer_norm(x, eps)
    return vt.add(vt.mul(y, w[name + ".weight"]), w[name + ".bias"])


def _linear_bias(x, w, name):
    return vt.add(vt.linear(x, w[name + ".weight"]), w[name + ".bias"])


def _conv1d_bias(x, w, name, stride, pad):
    """Conv1d applied to PT [T, Cin] with PyTorch weights [Cout, Cin, K]."""
    return vt.add(vt.conv1d(x, w[name + ".weight"], stride, pad, 1), w[name + ".bias"])


def _conv1d_dw_bias(x, w, name, pad):
    """Depthwise Conv1d on PT [T, C] with PyTorch weights [C, 1, K]."""
    return vt.add(vt.conv1d_dw(x, w[name + ".weight"], 1, pad, 1), w[name + ".bias"])


def _grn(x, w, name, channels):
    """GlobalResponseNorm: p=2 norm over time per channel, scaled by the channel-mean ratio."""
    xt = vt.contiguous(x.transpose(0, 1))          # PT [C, T]
    # sum_rows sums over ne0 (=T here); the result's C values sit in ne1, so
    # reshape to a [C] vector before using it as a broadcast operand.
    mag = vt.reshape(vt.sqrt(vt.sum_rows(vt.sqr(xt))), [channels])
    total = vt.sum_rows(mag)                       # scalar sum over C
    mean = vt.scale(total, 1.0 / channels)
    denom = vt.scale_bias(mean, 1.0, 1e-6)
    norm = vt.div(mag, denom)                      # PT [C]
    y = vt.mul(x, norm)                            # x [T, C] * norm [C]
    y = vt.mul(y, w[name + ".weight"])
    y = vt.add(y, w[name + ".bias"])
    return vt.add(y, x)


def _convnext_layer(x, w, p, eps):
    """ConvNextLayer: x + pointwise(depthwise(x))."""
    y = _conv1d_dw_bias(x, w, p + ".depthwise_block.1", pad=3)
    y = _affine_ln(y, w, p + ".pointwise_block.0", eps)
    y = _linear_bias(y, w, p + ".pointwise_block.1")
    y = vt.gelu_erf(y)
    y = _grn(y, w, p + ".pointwise_block.3", 4 * x.shape[-1])
    y = _linear_bias(y, w, p + ".pointwise_block.4")
    return vt.add(x, y)


def _convnext_block(x, w, p, in_channels, out_channels, stride, depth, eps):
    y = x
    rp = p + ".resampling_layer"
    if f"{rp}.0.weight" in w:
        y = _affine_ln(y, w, rp + ".0", eps)
        y = _conv1d_bias(y, w, rp + ".2", stride, 0)
    for i in range(depth):
        y = _convnext_layer(y, w, f"{p}.convnext_layers.{i}", eps)
    return y


def _conformer_ffn(x, w, p):
    y = _linear_bias(x, w, p + ".w_1")
    y = vt.gelu_erf(y)
    return _linear_bias(y, w, p + ".w_2")


def _conformer_attention(x, w, p, pos, T):
    h = _affine_ln(x, w, p + ".attn_layer_norm", LAYER_NORM_EPS)
    q = _linear_bias(h, w, p + ".attn.query_proj")
    k = _linear_bias(h, w, p + ".attn.key_proj")
    v = _linear_bias(h, w, p + ".attn.value_proj")
    q = vt.reshape(q, [T, HEADS, HEAD_DIM])
    k = vt.reshape(k, [T, HEADS, HEAD_DIM])
    v = vt.reshape(v, [T, HEADS, HEAD_DIM])
    q = vt.rope(q, pos, HEAD_DIM, 2, 0, ROPE_BASE, 1.0, 0.0, 1.0, 32.0, 1.0)
    k = vt.rope(k, pos, HEAD_DIM, 2, 0, ROPE_BASE, 1.0, 0.0, 1.0, 32.0, 1.0)
    # flash_attn wants PT [heads, T, head_dim] (ggml ne=[hd, T, heads]); output is PT [T, heads, hd]
    qf = vt.contiguous(q.transpose(0, 1))
    kf = vt.contiguous(k.transpose(0, 1))
    vf = vt.contiguous(v.transpose(0, 1))
    attn = vt.flash_attn(qf, kf, vf, None, float(HEAD_DIM) ** -0.5, 0.0, 0.0)
    y = vt.reshape(vt.contiguous(attn), [T, HIDDEN])
    return _linear_bias(y, w, p + ".attn.out_proj")


def _conformer_conv_module(x, w, p, T):
    h = _affine_ln(x, w, p + ".conv_module.layer_norm", LAYER_NORM_EPS)
    # Conv1d(1024 -> 2048, k=1, no bias) + GLU(dim=channel)
    c = vt.linear(h, w[p + ".conv_module.conv_block.1.weight"])        # [T, 2048]
    a = vt.reshape(vt.contiguous(vt.view_3d(c, HIDDEN, 1, T, HIDDEN * 4, 2 * HIDDEN * 4, 0)),
                   [T, HIDDEN])
    b = vt.reshape(vt.contiguous(vt.view_3d(c, HIDDEN, 1, T, HIDDEN * 4, 2 * HIDDEN * 4, HIDDEN * 4)),
                   [T, HIDDEN])
    c = vt.mul(a, vt.sigmoid(b))
    # depthwise Conv1d(k=31, padding=15, no bias)
    c = vt.conv1d_dw(c, w[p + ".conv_module.conv_block.3.weight"], 1, (CONV_KERNEL - 1) // 2, 1)
    # LayerNorm (eps 1e-5) + GELU + Conv1d(k=1, no bias)
    c = _affine_ln(c, w, p + ".conv_module.conv_block.4.1", LAYER_NORM_EPS)
    c = vt.gelu_erf(c)
    c = vt.linear(c, w[p + ".conv_module.conv_block.6.weight"])
    return c


def _conformer_block(x, w, p, pos, T):
    # 0.5 * ffn1(LN1(x)) + x
    h = _affine_ln(x, w, p + ".ffn1_layer_norm", LAYER_NORM_EPS)
    x = vt.add(x, vt.scale(_conformer_ffn(h, w, p + ".ffn1"), 0.5))
    # attn(LN2(x)) + x
    x = vt.add(_conformer_attention(x, w, p, pos, T), x)
    # conv_module(x) + x
    x = vt.add(_conformer_conv_module(x, w, p, T), x)
    # x + 0.5 * ffn2(LN3(x))
    h = _affine_ln(x, w, p + ".ffn2_layer_norm", LAYER_NORM_EPS)
    x = vt.add(x, vt.scale(_conformer_ffn(h, w, p + ".ffn2"), 0.5))
    return _affine_ln(x, w, p + ".final_layer_norm", LAYER_NORM_EPS)


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------

class MERT2Encoder:
    """Builds and replays the encoder graph for one frame length T (7500 = 300 s)."""

    def __init__(self, w, rt, device):
        self.w = w
        self.rt = rt
        self.device = device
        self.graphs = {}
        self.layer_weight = np.frombuffer(
            w["layer_weight"].to_bytes(), dtype=np.float32
        ).astype(np.float32).copy()
        lw = self.layer_weight
        e = np.exp(lw - lw.max())
        self.mix_weights = (e / e.sum()).astype(np.float32)
        # host copies for the mel frontend
        self.mel_mean = self._host("feature_extractor.mel_mean")
        self.mel_std = self._host("feature_extractor.mel_std")
        self.mel_fb = self._host("feature_extractor.mel_scale.fb").reshape(1025, 128)
        self.mel_window = self._host("feature_extractor.spectrogram.window").reshape(2048)

    def _host(self, name):
        return np.frombuffer(self.w[name].to_bytes(), dtype=np.float32).copy()

    # ---- graph build ----
    def _build(self, T, capture=()):
        """Graph for mel length 4*T -> memory [T, 512] (+ optional layer states)."""
        w = self.w
        capture = tuple(sorted(int(i) for i in capture))
        g = vt.Graph(self.rt, self.device)
        g.enter()
        set_acc(g)
        T_mel = 4 * T
        mel_in = g.input([T_mel, N_MELS], np.zeros((T_mel, N_MELS), np.float32).tobytes())
        pos = g.input_i32([T], np.arange(T, dtype=np.int32).tobytes())

        x = mel_in
        channels = [N_MELS, 128, 512, 1024]
        strides = (1, 2, 2)
        depths = (3, 4, 5)
        for i in range(3):
            x = _convnext_block(
                x, w, f"subsampling_module.{i}", channels[i], channels[i + 1],
                strides[i], depths[i], SUBSAMPLING_LN_EPS,
            )
        states = {}
        if -1 in capture:
            states["input_hidden"] = x
        mixed = vt.scale(x, float(self.mix_weights[0]))
        for i in range(NUM_LAYERS):
            x = _conformer_block(x, w, f"layers.{i}", pos, T)
            mixed = vt.add(mixed, vt.scale(x, float(self.mix_weights[i + 1])))
            if i in capture:
                states[f"layer_{i}"] = x
        if -2 in capture:
            states["mixed"] = mixed
        memory = _linear_bias(mixed, w, "encoder_projection")
        memory.mark_output()
        for t in states.values():
            t.mark_output()
        g.exit()
        t0 = time.time()
        g.alloc_static()
        return {"g": g, "mel": mel_in, "pos": pos, "memory": memory, "states": states,
                "T": T, "capture": capture, "build_s": time.time() - t0}

    def ensure_graph(self, T, capture=()):
        capture = tuple(sorted(int(i) for i in capture))
        key = (int(T), capture)
        entry = self.graphs.get(key)
        if entry is None:
            entry = self._build(int(T), capture)
            self.graphs[key] = entry
        return entry

    # ---- run ----
    def _encode_mel_impl(self, mel, capture=()):
        T = mel.shape[0] // 4
        entry = self.ensure_graph(T, capture)
        g = entry["g"]
        g.set_input(entry["mel"], np.ascontiguousarray(mel, np.float32).tobytes())
        g.compute_static()
        memory = np.frombuffer(entry["memory"].to_bytes(), dtype=np.float32).reshape(T, 512).copy()
        states = {
            name: np.frombuffer(t.to_bytes(), dtype=np.float32).reshape(T, 1024).copy()
            for name, t in entry["states"].items()
        }
        return memory, states

    def encode_mel(self, mel, capture=()):
        """Encode a [4*T, 128] mel array -> (memory [T, 512], states dict)."""
        return self._encode_mel_impl(mel, capture)

    def encode_waveform(self, waveform, capture=()):
        """Encode one padded 300 s (7 200 000-sample) waveform -> (memory [T,512], states).

        Only the documented 300 s window is supported (T = 7500 at 25 Hz).
        """
        waveform = np.asarray(waveform, dtype=np.float32)
        length = len(waveform)
        if length < MINIMUM_SAMPLES:
            raise ValueError("Each waveform must contain at least 1025 samples at 24 kHz")
        window = round(300.0 * SAMPLE_RATE)
        if length > window:
            raise ValueError("Audio exceeds one model window")
        target = window
        if window % INPUTS_TO_LOGITS_RATIO:
            target = window + (INPUTS_TO_LOGITS_RATIO - window % INPUTS_TO_LOGITS_RATIO)
        padded = np.zeros(target, dtype=np.float32)
        padded[:length] = waveform
        T = target // INPUTS_TO_LOGITS_RATIO
        mel = mel_frontend(padded, self.mel_mean, self.mel_std, self.mel_fb, self.mel_window)
        return self._encode_mel_impl(mel, capture) + (T,)

    def close(self):
        self.graphs = {}
