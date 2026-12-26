"""Audio I/O and CAM++ speaker embedding extractor for Ming-3.0-tts-tiny.

Supports both:
  - ``CampPlusVulkanRunner``: native VulkanTorch GPU CAM++ using ``campplus.*``
    tensors packed inside self-contained GGUFs (zero ONNX Runtime dependency).
  - ``CampPlusExtractor``: legacy fallback loading external ``campplus.onnx``.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Dict, Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import vulkantorch as vt

try:
    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as _kaldi
    _HAS_TORCHAUDIO = True
except Exception:
    _HAS_TORCHAUDIO = False


def load_audio_mono(path: Union[str, Path], target_sr: int) -> np.ndarray:
    """Load mono float32 waveform resampled to ``target_sr``. Returns 1D float32 array."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1).astype(np.float32)  # [samples]
    if sr == target_sr:
        return np.ascontiguousarray(mono)
    if _HAS_TORCHAUDIO:
        t = torch.from_numpy(mono).unsqueeze(0)
        t = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(t)
        return np.ascontiguousarray(t[0].numpy(), dtype=np.float32)
    g = gcd(int(sr), int(target_sr))
    return np.ascontiguousarray(resample_poly(mono, target_sr // g, sr // g).astype(np.float32))


def save_wav(path: Union[str, Path], waveform: np.ndarray, sample_rate: int = 44100) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    wav = np.clip(wav, -1.0, 1.0)
    sf.write(str(p), wav, sample_rate, subtype="PCM_16")


def _kaldi_fbank_80_np(wav_16k: np.ndarray) -> np.ndarray:
    """Pure-NumPy fallback for Kaldi 80-dim fbank (16 kHz, 25ms frame, 10ms shift, Povey window)."""
    sr = 16000
    frame_len = 400
    frame_shift = 160
    n_fft = 512
    n_mels = 80
    wav = wav_16k.astype(np.float64)
    n_frames = max(1, 1 + (len(wav) - frame_len) // frame_shift)
    if len(wav) < frame_len:
        wav = np.pad(wav, (0, frame_len - len(wav)))
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * frame_shift
    frames = wav[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    win = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_len) / (frame_len - 1)), 0.85)
    frames *= win[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2

    def hz2mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    low_m, high_m = hz2mel(20.0), hz2mel(sr / 2.0)
    mel_pts = np.linspace(low_m, high_m, n_mels + 2)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    mel_f = hz2mel(freqs)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        l, c, r = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((mel_f - l) / (c - l), (r - mel_f) / (r - c)))
    e = np.maximum(spec @ fb.T, 1e-10)
    return np.log(e).astype(np.float32)


def _extract_fbank_cmvn(wav_16k: np.ndarray) -> np.ndarray:
    """Return ``[T, 80]`` float32 CMVN Kaldi fbank features from 16 kHz mono waveform."""
    if _HAS_TORCHAUDIO:
        t = torch.from_numpy(np.ascontiguousarray(wav_16k, dtype=np.float32)).reshape(1, -1)
        feat = _kaldi.fbank(t, num_mel_bins=80, dither=0.0, sample_frequency=16000)
        return np.ascontiguousarray((feat - feat.mean(dim=0, keepdim=True)).numpy(), dtype=np.float32)
    feat = _kaldi_fbank_80_np(wav_16k)
    return np.ascontiguousarray(feat - feat.mean(axis=0, keepdims=True), dtype=np.float32)


class CampPlusVulkanRunner:
    """Native VulkanTorch GPU CAM++ speaker encoder from GGUF ``campplus.*`` tensors."""

    _FEAT = 80
    _MC = 32
    _GROWTH = 32
    _BN_SIZE = 4
    _SEG_LEN = 100
    _PREFIX = "campplus."
    _BLOCKS = ((12, 1), (24, 2), (16, 2))

    def __init__(self, exec_ctx, weights: Dict[str, vt.Tensor]):
        self.exec_ctx = exec_ctx
        self.w = weights

    def fork(self, exec_ctx) -> "CampPlusVulkanRunner":
        return CampPlusVulkanRunner(exec_ctx, self.w)

    def _bn(self, x: vt.Tensor, name: str) -> vt.Tensor:
        return vt.add(vt.mul(x, self.w[self._PREFIX + name + ".scale"]), self.w[self._PREFIX + name + ".shift"])

    def _conv2d_bias(self, x: vt.Tensor, name: str, s0: int, s1: int, p0: int, p1: int) -> vt.Tensor:
        return vt.add(
            vt.conv2d(self.w[self._PREFIX + name + ".weight"], x, s0, s1, p0, p1, 1, 1),
            self.w[self._PREFIX + name + ".bias"],
        )

    def _resblock2d(self, x: vt.Tensor, name: str, stride: int) -> vt.Tensor:
        o = vt.relu(self._conv2d_bias(x, name + ".conv1", 1, stride, 1, 1))
        o = self._conv2d_bias(o, name + ".conv2", 1, 1, 1, 1)
        if stride != 1:
            x = self._conv2d_bias(x, name + ".shortcut.0", 1, stride, 0, 0)
        return vt.relu(vt.add(o, x))

    def _transit(self, x: vt.Tensor, name: str, has_folded_out_bn: bool) -> vt.Tensor:
        y = vt.relu(self._bn(x, name + ".nonlinear.batchnorm"))
        y = vt.conv1d(y, self.w[self._PREFIX + name + ".linear.weight"], 1, 0, 1)
        if has_folded_out_bn:
            y = vt.relu(vt.add(y, self.w[self._PREFIX + name + ".linear.bias"]))
        return y

    def _seg_pool(self, g: vt.Graph, x: vt.Tensor, t: int) -> vt.Tensor:
        n_seg = (t + self._SEG_LEN - 1) // self._SEG_LEN
        fwd = np.zeros((n_seg, t), dtype=np.float32)
        back = np.zeros((t, n_seg), dtype=np.float32)
        for s in range(n_seg):
            lo = s * self._SEG_LEN
            hi = min(lo + self._SEG_LEN, t)
            fwd[s, lo:hi] = 1.0 / (hi - lo)
            back[lo:hi, s] = 1.0
        segs = vt.matmul(g.input([n_seg, t], fwd), x)
        return vt.matmul(g.input([t, n_seg], back), segs)

    def _cam(self, g: vt.Graph, x: vt.Tensor, ones_t: vt.Tensor, name: str, dil: int, t: int) -> vt.Tensor:
        bc = self._BN_SIZE * self._GROWTH
        local = vt.conv1d(x, self.w[self._PREFIX + name + ".linear_local.weight"], 1, dil, dil)
        mean = vt.scale(vt.matmul(ones_t, x), 1.0 / t)
        seg = self._seg_pool(g, x, t)
        ctx = vt.add(seg, vt.repeat(vt.reshape(mean, [1, bc]), [t, bc]))
        ctx = vt.relu(vt.add(vt.conv1d(ctx, self.w[self._PREFIX + name + ".linear1.weight"], 1, 0, 1),
                             self.w[self._PREFIX + name + ".linear1.bias"]))
        m = vt.sigmoid(vt.add(vt.conv1d(ctx, self.w[self._PREFIX + name + ".linear2.weight"], 1, 0, 1),
                              self.w[self._PREFIX + name + ".linear2.bias"]))
        return vt.mul(local, m)

    def _cam_dense_block(self, g: vt.Graph, x: vt.Tensor, ones_t: vt.Tensor, name: str, layers: int, dil: int, t: int) -> vt.Tensor:
        for i in range(layers):
            p = f"{name}.tdnnd{i + 1}."
            h = vt.relu(self._bn(x, p + "nonlinear1.batchnorm"))
            h = vt.relu(vt.add(vt.conv1d(h, self.w[self._PREFIX + p + "linear1.weight"], 1, 0, 1),
                               self.w[self._PREFIX + p + "linear1.bias"]))
            h = self._cam(g, h, ones_t, p + "cam_layer", dil, t)
            x = vt.concat(x, h, 1)
        return x

    def extract_from_waveform(self, wav_16k: np.ndarray) -> np.ndarray:
        """Extract ``[1, 192]`` float32 speaker embedding from 16 kHz mono waveform."""
        fbank = _extract_fbank_cmvn(wav_16k)
        t_in = int(fbank.shape[0])
        g = vt.Graph(self.exec_ctx, max_nodes=16384)
        g.set_matmul_f32acc(True)
        with g:
            x = g.input([t_in, self._FEAT], fbank)
            h = vt.reshape(vt.contiguous(x.transpose(0, 1)), [1, 1, self._FEAT, t_in])
            h = vt.relu(self._conv2d_bias(h, "head.conv1", 1, 1, 1, 1))
            h = self._resblock2d(h, "head.layer1.0", 2)
            h = self._resblock2d(h, "head.layer1.1", 1)
            h = self._resblock2d(h, "head.layer2.0", 2)
            h = self._resblock2d(h, "head.layer2.1", 1)
            h = vt.relu(self._conv2d_bias(h, "head.conv2", 1, 2, 1, 1))

            y = vt.contiguous(vt.reshape(h, [self._MC * (self._FEAT // 8), t_in]).transpose(0, 1))
            y = vt.relu(vt.add(
                vt.conv1d(y, self.w[self._PREFIX + "xvector.tdnn.linear.weight"], 2, 2, 1),
                self.w[self._PREFIX + "xvector.tdnn.linear.bias"],
            ))
            t = int(y.shape[0])
            ones_t = g.input([1, t], np.ones((1, t), dtype=np.float32))

            ch = 128
            for b, (layers, dil) in enumerate(self._BLOCKS):
                y = self._cam_dense_block(g, y, ones_t, f"xvector.block{b + 1}", layers, dil, t)
                ch += layers * self._GROWTH
                y = self._transit(y, f"xvector.transit{b + 1}", has_folded_out_bn=(b == 2))
                ch //= 2

            mean = vt.scale(vt.matmul(ones_t, y), 1.0 / t)
            d = vt.sub(y, vt.repeat(mean, [t, ch]))
            var_t = vt.scale(vt.matmul(ones_t, vt.mul(d, d)), 1.0 / max(1, t - 1))
            std = vt.sqrt(var_t)

            dense = vt.add(
                vt.linear(mean, self.w[self._PREFIX + "xvector.dense.weight_mean"]),
                vt.linear(std, self.w[self._PREFIX + "xvector.dense.weight_std"]),
            )
            dense = self._bn(dense, "xvector.dense.nonlinear.batchnorm")
            g.output(dense)
        g.alloc_static()
        g.compute_static()
        return np.ascontiguousarray(dense.numpy().reshape(1, 192), dtype=np.float32)

    def extract(self, wav_path: Union[str, Path]) -> np.ndarray:
        wav_16k = load_audio_mono(wav_path, target_sr=16000)
        return self.extract_from_waveform(wav_16k)


class CampPlusExtractor:
    """Legacy 192-dim speaker embedding extractor using external ``campplus.onnx``."""

    def __init__(self, onnx_path: Union[str, Path], intra_op_threads: int = 2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = intra_op_threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def extract_from_waveform(self, wav_16k: np.ndarray) -> np.ndarray:
        """Extract ``[1, 192]`` float32 speaker embedding from 16 kHz mono waveform."""
        feat = _extract_fbank_cmvn(wav_16k)[None, :, :]
        emb = self.sess.run(None, {self.in_name: feat})[0]
        return np.ascontiguousarray(emb.reshape(1, 192), dtype=np.float32)

    def extract(self, wav_path: Union[str, Path]) -> np.ndarray:
        wav_16k = load_audio_mono(wav_path, target_sr=16000)
        return self.extract_from_waveform(wav_16k)
