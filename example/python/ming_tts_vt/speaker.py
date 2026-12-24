"""Audio I/O and CAM++ speaker embedding extractor (campplus.onnx) for Ming-3.0-tts-tiny."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Union

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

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


class CampPlusExtractor:
    """192-dim speaker embedding extractor using ``campplus.onnx``."""

    def __init__(self, onnx_path: Union[str, Path], intra_op_threads: int = 2):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = intra_op_threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def extract_from_waveform(self, wav_16k: np.ndarray) -> np.ndarray:
        """Extract ``[1, 192]`` float32 speaker embedding from 16 kHz mono waveform."""
        if _HAS_TORCHAUDIO:
            t = torch.from_numpy(np.ascontiguousarray(wav_16k, dtype=np.float32)).reshape(1, -1)
            feat = _kaldi.fbank(t, num_mel_bins=80, dither=0.0, sample_frequency=16000)
            feat = (feat - feat.mean(dim=0, keepdim=True)).unsqueeze(0).numpy().astype(np.float32)
        else:
            feat = _kaldi_fbank_80_np(wav_16k)
            feat = (feat - feat.mean(axis=0, keepdims=True))[None, :, :].astype(np.float32)
        emb = self.sess.run(None, {self.in_name: feat})[0]
        return np.ascontiguousarray(emb.reshape(1, 192), dtype=np.float32)

    def extract(self, wav_path: Union[str, Path]) -> np.ndarray:
        wav_16k = load_audio_mono(wav_path, target_sr=16000)
        return self.extract_from_waveform(wav_16k)
