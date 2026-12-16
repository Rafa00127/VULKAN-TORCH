"""Audio loading + log-Mel preprocessing matching CohereAsrFeatureExtractor.

Pure numpy (no torch): 16 kHz mono -> 128-bin log-Mel [T, 128] with the same
STFT (n_fft=512, win=400 centered, hop=160), Slaney mel bank, log guard 2^-24
and feature normalization (ddof=1, eps=1e-5) as the original transformers
feature extractor. Dither (deterministic 1e-5 noise) is skipped on purpose.

Audio loading matches transformers' soundfile backend: soundfile decode,
channel mean, soxr_hq resample to 16 kHz, pad/trim to ceil(n * 16000 / sr).
"""

from __future__ import annotations

import math

import numpy as np

SAMPLE_RATE = 16000
N_MEL = 128
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
PREEMPHASIS = 0.97
LOG_ZERO_GUARD = 2.0 ** -24
NORM_EPS = 1e-5
MAX_AUDIO_CLIP_S = 35.0
OVERLAP_CHUNK_S = 5.0
MIN_ENERGY_WINDOW_SAMPLES = 1600

_MEL_FB = None
_WINDOW = None


def load_audio(path_or_array, sampling_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load audio as 16 kHz mono float32, same steps as transformers' soundfile backend."""
    if isinstance(path_or_array, np.ndarray):
        return np.ascontiguousarray(path_or_array, dtype=np.float32)
    import soundfile as sf
    import soxr

    with sf.SoundFile(path_or_array) as f:
        src_sr = f.samplerate
        wav = f.read(dtype="float32", always_2d=True).T
    wav = wav.mean(axis=0) if wav.shape[0] > 1 else wav[0]
    if src_sr != sampling_rate:
        n = math.ceil(wav.shape[-1] * sampling_rate / src_sr)
        wav = soxr.resample(wav, src_sr, sampling_rate, quality="soxr_hq")
        wav = np.pad(wav, (0, max(0, n - len(wav))))[:n]
    return np.ascontiguousarray(wav, dtype=np.float32)


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    m = 3.0 * f / 200.0
    region = f >= 1000.0
    if f.ndim == 0:
        if f >= 1000.0:
            m = 15.0 + np.log(f / 1000.0) * (27.0 / np.log(6.4))
    else:
        m[region] = 15.0 + np.log(f[region] / 1000.0) * (27.0 / np.log(6.4))
    return m


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    region = m >= 15.0
    if m.ndim == 0:
        if m >= 15.0:
            f = 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0))
    else:
        f[region] = 1000.0 * np.exp(np.log(6.4) / 27.0 * (m[region] - 15.0))
    return f


def mel_filter_bank() -> np.ndarray:
    """[128, 257] fp32 Slaney mel filter bank (transformers mel_filter_bank(...).T)."""
    global _MEL_FB
    if _MEL_FB is None:
        n_bins = N_FFT // 2 + 1
        mel_min = _hz_to_mel(0.0)
        mel_max = _hz_to_mel(SAMPLE_RATE / 2)
        mel_freqs = np.linspace(mel_min, mel_max, N_MEL + 2)
        filter_freqs = _mel_to_hz(mel_freqs)
        fft_freqs = np.linspace(0, SAMPLE_RATE // 2, n_bins)
        fdiff = np.diff(filter_freqs)
        slopes = filter_freqs[None, :] - fft_freqs[:, None]
        down = -slopes[:, :-2] / fdiff[:-1]
        up = slopes[:, 2:] / fdiff[1:]
        fb = np.maximum(0.0, np.minimum(down, up)).astype(np.float32)
        enorm = 2.0 / (filter_freqs[2:N_MEL + 2] - filter_freqs[:N_MEL])
        fb *= enorm[None, :]
        _MEL_FB = np.ascontiguousarray(fb.T, dtype=np.float32)  # [128, 257]
    return _MEL_FB


def hann_window() -> np.ndarray:
    global _WINDOW
    if _WINDOW is None:
        # torch.hann_window(win_length, periodic=False): symmetric Hann, centered in n_fft
        n = np.arange(WIN_LENGTH, dtype=np.float64)
        w = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / (WIN_LENGTH - 1))).astype(np.float32)
        w512 = np.zeros(N_FFT, dtype=np.float32)
        off = (N_FFT - WIN_LENGTH) // 2
        w512[off:off + WIN_LENGTH] = w
        _WINDOW = w512
    return _WINDOW


def _find_split_point_energy(wav: np.ndarray, start: int, end: int) -> int:
    """Quietest 100 ms window in wav[start:end]; matches CohereAsrFeatureExtractor."""
    seg = wav[start:end]
    if seg.shape[0] <= MIN_ENERGY_WINDOW_SAMPLES:
        return (start + end) // 2
    min_energy = float("inf")
    quietest_idx = start
    upper = seg.shape[0] - MIN_ENERGY_WINDOW_SAMPLES
    for i in range(0, upper, MIN_ENERGY_WINDOW_SAMPLES):
        win = seg[i:i + MIN_ENERGY_WINDOW_SAMPLES]
        energy = float(np.sqrt(np.mean(win * win)))
        if energy < min_energy:
            min_energy = energy
            quietest_idx = start + i
    return quietest_idx


def split_audio_chunks(wav: np.ndarray) -> list[np.ndarray]:
    """Split audio > (35 - 5) s at quiet energy points, like CohereAsrFeatureExtractor."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    chunk_size = max(1, int(round(MAX_AUDIO_CLIP_S * SAMPLE_RATE)))
    context = max(1, int(round(OVERLAP_CHUNK_S * SAMPLE_RATE)))
    total = wav.shape[0]
    if total / SAMPLE_RATE <= MAX_AUDIO_CLIP_S - OVERLAP_CHUNK_S:
        return [wav]
    if total <= chunk_size:
        return [wav]
    chunks = []
    idx = 0
    while idx < total:
        if idx + chunk_size >= total:
            chunks.append(wav[idx:total])
            break
        search_start = max(idx, idx + chunk_size - context)
        search_end = min(idx + chunk_size, total)
        if search_end <= search_start:
            split_point = idx + chunk_size
        else:
            split_point = _find_split_point_energy(wav, search_start, search_end)
        split_point = max(idx + 1, min(split_point, total))
        chunks.append(wav[idx:split_point])
        idx = split_point
    return chunks


def extract_mel(waveform: np.ndarray, return_mask: bool = True):
    """16 kHz mono float32 waveform -> (features [T, 128] fp32, attention_mask [T] int64, lengths).

    Single short clip only (<= 35 s fast path); matches CohereAsrFeatureExtractor.
    """
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    audio_len = int(wav.shape[0])

    # preemphasis (dither skipped)
    if PREEMPHASIS:
        p = np.empty_like(wav)
        p[0] = wav[0]
        p[1:] = wav[1:] - PREEMPHASIS * wav[:-1]
    else:
        p = wav

    xp = np.pad(p, (N_FFT // 2, N_FFT // 2), mode="constant")
    n_frames = 1 + (xp.shape[0] - N_FFT) // HOP_LENGTH
    idx = np.arange(N_FFT)[None, :] + HOP_LENGTH * np.arange(n_frames)[:, None]
    frames = xp[idx] * hann_window()[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
    mel = (power @ mel_filter_bank().T).astype(np.float32)
    mel = np.log(mel + LOG_ZERO_GUARD)

    # mask / lengths: floor(audio_len / hop)
    feat_len = audio_len // HOP_LENGTH
    mask = np.arange(n_frames) < feat_len
    m = mask[:, None].astype(np.float32)
    mean = (mel * m).sum(axis=0) / feat_len
    var = (((mel - mean) ** 2) * m).sum(axis=0) / (feat_len - 1)
    std = np.sqrt(var)
    feats = ((mel - mean) / (std + NORM_EPS)) * m
    feats = feats.astype(np.float32)

    if not return_mask:
        return feats, None, feat_len
    return feats, mask.astype(np.int64), feat_len
