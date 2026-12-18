"""Audio decoder: 128-channel latent (25 frames/s) -> 48 kHz stereo PCM.

Ported from the released PyTorch reference
(``acemusic/backend/pytorch/audio_decoder.py`` + ``audio_decoder_model.py``).
The network is a 1-D bottleneck, a pre-split block, seven 2-D upsampling
blocks run once per stereo side, a 7x7 output convolution that predicts the
real/imaginary spectrum, and a centered inverse STFT.

Layout in the graph follows the official C++ port: every feature map is
``[C, T, F]`` in PyTorch order (ggml ``ne=[F, T, C]``). The released
transposed convolutions are rewritten on load into plain 2-D convolutions with
one output channel per phase plus a depth-to-space interleave, exactly as
``src/cpp/convert/convert_audio_decoder.py`` does.
"""
import json
import os
import wave
from pathlib import Path

import numpy as np

import vulkantorch as vt

from .weights import DeviceWeights, SafeTensors, bytes_of

STRIDES = [(1, 1)] + [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]
STREAM_KEYS = ["pre_split_block"] + [f"decoder_stream.{i}" for i in range(7)]
N_FFT = 4096
HOP = 480
SAMPLES_PER_LATENT = 1920


# ---------------------------------------------------------------------------
# weight preparation (host): folded release weights -> conv2d kernels
# ---------------------------------------------------------------------------

def _conv_weight(stored):
    """Release layout (out, kernel_time, kernel_freq, in) -> (out, in, kt, kf)."""
    return np.ascontiguousarray(stored.transpose(0, 3, 1, 2))


def _axis_taps(stride):
    if stride == 1:
        return [(0, [2, 1, 0])]  # kernel 3, padding 1: flipped
    pad = stride // 2
    return [
        (
            (phase + pad) % stride,
            [phase + pad + stride, phase + pad] if phase < pad else [phase + pad, phase + pad - stride],
        )
        for phase in range(stride)
    ]


def _upsampling_kernel(stored, stride):
    """Transposed conv (out, kt, kf, in) -> plain conv kernel, one channel per phase."""
    out, _, _, inputs = stored.shape
    time, freq = _axis_taps(stride[0]), _axis_taps(stride[1])
    kernel = np.empty((out * len(time) * len(freq), inputs, len(time[0][1]), len(freq[0][1])), np.float32)
    channel = np.arange(out)
    for slot_time, taps_time in time:
        for slot_freq, taps_freq in freq:
            rows = slot_freq + stride[1] * (slot_time + stride[0] * channel)
            for tap_time, index_time in enumerate(taps_time):
                for tap_freq, index_freq in enumerate(taps_freq):
                    kernel[rows, :, tap_time, tap_freq] = stored[:, index_time, index_freq, :]
    return np.ascontiguousarray(kernel)


def load_decoder_weights(device, decoder_dir, record=None):
    """Read the folded bundle and upload transformed weights as F32 tensors."""
    decoder_dir = Path(decoder_dir)
    st = SafeTensors(decoder_dir / "weights.safetensors")
    arrays = {name: st.get(name, np.float32) for name in st.names()}
    out = {}

    for nm in ("act", "act2"):
        out[f"bottleneck.{nm}.alpha"] = arrays[f"bottleneck_block.{nm}.alpha"].astype(np.float32)
        out[f"bottleneck.{nm}.inverse_beta"] = arrays[f"bottleneck_block.{nm}.inverse_beta"].astype(np.float32)
    for nm in ("conv1", "conv2", "shortcut"):
        w = arrays[f"bottleneck_block.{nm}.weight"]
        out[f"bottleneck.{nm}.weight"] = np.ascontiguousarray(w, np.float32)
        out[f"bottleneck.{nm}.bias"] = arrays[f"bottleneck_block.{nm}.bias"].astype(np.float32)

    for index, (source, stride) in enumerate(zip(STREAM_KEYS, STRIDES)):
        name = f"block.{index}"
        out[f"{name}.alpha"] = arrays[f"{source}.act.alpha"].astype(np.float32)
        out[f"{name}.inverse_beta"] = arrays[f"{source}.act.inverse_beta"].astype(np.float32)
        out[f"{name}.conv1.weight"] = _conv_weight(arrays[f"{source}.conv1.weight"].astype(np.float32))
        out[f"{name}.conv1.bias"] = arrays[f"{source}.conv1.bias"].astype(np.float32)
        out[f"{name}.upsample.weight"] = _upsampling_kernel(
            arrays[f"{source}.transposed_conv.weight"].astype(np.float32), stride
        )
        proj = arrays[f"{source}.projection.weight"].astype(np.float32)
        out[f"{name}.shortcut.weight"] = np.ascontiguousarray(proj[:, :, None, None])
        out[f"{name}.bias"] = (
            arrays[f"{source}.transposed_conv.bias"].astype(np.float32)
            + arrays[f"{source}.projection.bias"].astype(np.float32)
        )
    out["output.weight"] = _conv_weight(arrays["output_conv.weight"].astype(np.float32))
    out["output.bias"] = arrays["output_conv.bias"].astype(np.float32)

    total = sum(bytes_of(a.shape, vt.F32) for a in out.values())
    w = DeviceWeights(device, total, record=record)
    for name, arr in out.items():
        w.put(name, arr, dtype=vt.F32)
    return w


# ---------------------------------------------------------------------------
# graph helpers
# ---------------------------------------------------------------------------

_CONV_DIRECT = None


def _conv_fused():
    global _CONV_DIRECT
    if _CONV_DIRECT is None:
        _CONV_DIRECT = bool(vt.conv_coopmat_available())
    return _CONV_DIRECT


def _conv2d(x4, kernel, bias=None, pad=1):
    """x4: PT [1, C, T, F] (ne=[F,T,C,1]); kernel: PT [OC, IC, KH, KW]."""
    if _conv_fused():
        y = vt.conv2d_direct(kernel, x4, 1, 1, pad, pad, 1, 1)
    else:
        y = vt.conv2d_tiled(kernel, x4, 1, 1, pad, pad, 1, 1, 0)
    if bias is not None:
        oc = kernel.shape[0]
        y = vt.add(y, vt.reshape(bias, [oc, 1, 1]))
    return y


def _snake(x, alpha, inv_beta):
    """Fused SnakeBeta: x + inv_beta * sin(x * alpha)^2 in one Vulkan pass."""
    return vt.snake_beta(x, alpha, inv_beta)


def _to4(x):
    c, t, f = x.shape[0], x.shape[1], x.shape[2]
    return vt.reshape(x, [1, c, t, f])


def _decoder_block(w, x, index, stride, cin, cout, t, f):
    name = f"block.{index}"
    st, sf = stride
    alpha = w[f"{name}.alpha"]
    inv_beta = w[f"{name}.inverse_beta"]

    # Shortcut 1x1 projection at input resolution; nearest upsample is fused into d2s_crop_add.
    s = _conv2d(_to4(x), w[f"{name}.shortcut.weight"], None, pad=0)

    h = _snake(x, alpha, inv_beta)
    h = _conv2d(_to4(h), w[f"{name}.conv1.weight"], w[f"{name}.conv1.bias"], pad=1)
    h = _snake(h, alpha, inv_beta)
    h = _conv2d(_to4(h), w[f"{name}.upsample.weight"], None, pad=1)
    t0 = st // 2 if st > 1 else 0
    f0 = sf // 2 if sf > 1 else 0
    return vt.d2s_crop_add(h, s, w[f"{name}.bias"], st, sf, t0, f0)


def _bottleneck(w, x, t):
    """x: PT [T, 128] -> PT [T, 64 * 128]."""
    shortcut = vt.add(vt.linear(x, w["bottleneck.shortcut.weight"]), w["bottleneck.shortcut.bias"])
    h = _snake(x, w["bottleneck.act.alpha"], w["bottleneck.act.inverse_beta"])
    h = vt.add(vt.linear(h, w["bottleneck.conv1.weight"]), w["bottleneck.conv1.bias"])
    h = _snake(h, w["bottleneck.act2.alpha"], w["bottleneck.act2.inverse_beta"])
    h = vt.add(vt.linear(h, w["bottleneck.conv2.weight"]), w["bottleneck.conv2.bias"])
    return vt.add(h, shortcut)


def _build_decode_graph(rt, device, w, frames, c0=128):
    """Build and statically allocate the spectral decoder graph for a fixed frame count."""
    g = vt.Graph(rt, device)
    g.enter()
    if os.environ.get("ACEMUSIC_DECODER_F32_ACC", "0").strip().lower() not in ("0", "false", "no", "off"):
        g.set_matmul_f32acc(True)
    x = g.input([frames, 128], bytes(frames * 128 * 4))
    z = _bottleneck(w, x, frames)                     # PT [T, 8192]
    # [T, 8192] (ne=[8192, T]) -> [C=1024, T, F=8]: ne=[8, T, 1024]
    z = vt.contiguous(vt.view_3d(z, 8, frames, 1024, 8192 * 4, 8 * 4, 0))
    # pre-split block: 1024 -> 2048 channels, stride (1, 1), input F = 8
    z = _decoder_block(w, z, 0, STRIDES[0], 8 * c0, 16 * c0, frames, 8)
    # split into the left and right stereo streams (first/second half of channels)
    c_half = 8 * c0
    t, f = frames, 8
    nb_t = f * 4
    nb_c = t * f * 4
    outs = []
    specs = [(8, 8, (2, 2)), (8, 4, (2, 2)), (4, 4, (1, 2)), (4, 4, (1, 2)),
             (4, 2, (1, 4)), (2, 2, (1, 2)), (2, 1, (1, 2))]
    for side in range(2):
        y = vt.contiguous(vt.view_3d(z, f, t, c_half, nb_t, nb_c, side * c_half * nb_c))
        ct, cf = t, f
        for k, (im, om, st) in enumerate(specs):
            y = _decoder_block(w, y, k + 1, st, im * c0, om * c0, ct, cf)
            ct, cf = ct * st[0], cf * st[1]
        # output conv: 128 -> 2 channels, 7x7, pad 3
        y = _conv2d(_to4(y), w["output.weight"], w["output.bias"], pad=3)   # PT [2, 4T, 2048]
        y.mark_output()
        outs.append(y)
    g.exit()
    g.alloc_static()
    return {"g": g, "x": x, "outs": outs}


def _decode_network(rt, device, w, latent, c0=128, graph_cache=None):
    """Run the spectral decoder on a latent PT [T, 128]; returns (left, right) as
    numpy arrays PT [2(re/im), 4T, 2048]."""
    frames = latent.shape[0]
    if graph_cache is not None:
        entry = graph_cache.get(frames)
        if entry is None:
            if len(graph_cache) >= 2:
                graph_cache.pop(next(iter(graph_cache)))
            entry = graph_cache[frames] = _build_decode_graph(rt, device, w, frames, c0)
    else:
        entry = _build_decode_graph(rt, device, w, frames, c0)
    entry["g"].set_input(entry["x"], np.ascontiguousarray(latent, np.float32).tobytes())
    entry["g"].compute_static()
    return [
        np.frombuffer(y.to_bytes(), np.float32).reshape(y.shape).copy()
        for y in entry["outs"]
    ]


# ---------------------------------------------------------------------------
# numpy inverse STFT (matches torch.istft(center=True, onesided=True, length=...))
# ---------------------------------------------------------------------------

def _hann_window(n):
    """torch.hann_window(n, periodic=True) as float64."""
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


try:                                     # scipy's pocketfft is a bit faster and bit-identical here
    from scipy.fft import irfft as _irfft
except Exception:                        # pragma: no cover - fall back to numpy
    _irfft = np.fft.irfft


def istft_center_true(spectrum, original_length, n_fft=N_FFT, hop=HOP):
    """spectrum: complex [channels, n_frames, n_fft//2 + 1] -> [channels, original_length].

    Reproduces torch.istft(..., center=True, onesided=True, length=original_length + hop//2)
    followed by trimming to ``original_length`` (``istft_center_true`` in the reference).
    """
    ch, freq, n_frames = spectrum.shape
    win = _hann_window(n_fft)
    # irfft along the frequency axis for every frame: [ch, n_fft, n_frames] -> [ch, n_frames, n_fft]
    frames = _irfft(spectrum, n=n_fft, axis=-2).transpose(0, 2, 1)
    frames *= win[None, None, :]
    expected = n_fft + hop * (n_frames - 1)
    y = np.zeros((ch, expected), dtype=np.float64)
    env = np.zeros(expected, dtype=np.float64)
    w2 = win * win
    for i in range(n_frames):
        off = i * hop
        y[:, off:off + n_fft] += frames[:, i, :]
        env[off:off + n_fft] += w2
    length = original_length + hop // 2
    start = n_fft // 2
    end = start + length
    y = y[:, start:end] / env[start:end][None, :]
    return y[:, :original_length].astype(np.float32)


def _chunk_stft(left_right):
    """Reference channel order -> complex spectrum [2, 2049, 4T].

    ``left_right`` is the pair of [2(re/im), 4T, 2048] arrays returned by the
    network. The reference builds complex(real, imag) per side, transposes to
    [channels, freq, frames] and appends a zero Nyquist bin.
    """
    n = left_right[0].shape[1]
    out = np.zeros((2, 2049, n), np.complex64)    # Nyquist bin stays zero
    for i, side in enumerate(left_right):         # [2, 4T, 2048]
        out[i, :2048, :].real = side[0].T
        out[i, :2048, :].imag = side[1].T
    return out


class AudioDecoder:
    """Latent frames -> stereo PCM with the reference's chunk ownership."""

    def __init__(self, rt, device, decoder_path=None):
        from ._paths import DECODER_GGUF
        from .weights import load_gguf_weights

        p = Path(decoder_path) if decoder_path is not None else Path(DECODER_GGUF)
        if p.suffix.lower() == ".gguf":
            cfg_path = p.parent / "decoder.config.json"
            if not cfg_path.is_file():
                cfg_path = p.parent / "config.json"
            config = json.loads(cfg_path.read_text())
            self.w = load_gguf_weights(device, p, arena_bytes=1_500_000_000)
        else:
            config = json.loads((p / "config.json").read_text())
            self.w = load_decoder_weights(device, p)
        self.rt = rt
        self.device = device
        self.c0 = int(config["width"])
        self.chunk = int(config.get("chunk_frames", 128))
        self.overlap = int(config.get("chunk_overlap", 32))
        self.samples_per_latent = int(config.get("samples_per_latent", 1920))
        self._graph_cache = {}

    def _decode_chunk(self, latent):
        """latent: [frames, 128] float32 -> [frames*1920, 2] float32."""
        frames = latent.shape[0]
        left, right = _decode_network(self.rt, self.device, self.w, latent, self.c0, self._graph_cache)
        spectrum = _chunk_stft([left, right])       # [2, 2049, 4*frames]
        wav = istft_center_true(spectrum, frames * self.samples_per_latent)  # [2, n]
        return np.ascontiguousarray(wav.T)          # [n, 2]

    def iter_pcm(self, latent, *, start_sample=0):
        """Yield stable consecutive [samples, 2] chunks, as the reference does."""
        latent = np.ascontiguousarray(latent, dtype=np.float32)
        total = len(latent)
        spl = self.samples_per_latent
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside latent window")
        if start_sample == total * spl or total == 0:
            return
        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]
        position = start_sample
        for start in starts:
            end = min(total, start + self.chunk)
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * spl <= position:
                continue
            audio = self._decode_chunk(latent[start:end])
            yield audio[position - start * spl:(stable_end - start) * spl]
            position = stable_end * spl

    def decode(self, latent, *, start_sample=0):
        pieces = list(self.iter_pcm(latent, start_sample=start_sample))
        if not pieces:
            return np.zeros((0, 2), np.float32)
        return np.concatenate(pieces, axis=0)

    def close(self):
        self._graph_cache.clear()
        self.w = None
        self.rt = None
