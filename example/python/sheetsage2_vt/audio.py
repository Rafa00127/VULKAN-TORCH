"""Audio decoding and window slicing for SheetSage2 (no torch dependency).

Files go through FFmpeg (mono, 24 kHz, float32 little-endian), exactly like the
official default preset. When FFmpeg is missing the loader falls back to
soundfile + polyphase resampling.
"""
from pathlib import Path
import io
import math
import numbers
import shutil
import subprocess

import numpy as np

SAMPLE_RATE = 24000
MINIMUM_SAMPLES = 1025


def _resample(waveform, source_rate, target_rate=SAMPLE_RATE):
    if int(source_rate) == int(target_rate):
        return waveform
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(int(source_rate), int(target_rate))
    return resample_poly(waveform, int(target_rate) // g, int(source_rate) // g).astype(np.float32)


def _load_with_ffmpeg(path_or_bytes, max_seconds):
    if not shutil.which("ffmpeg"):
        return None
    encoded = None
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        encoded = bytes(path_or_bytes)
        source = "pipe:0"
    else:
        source = str(Path(path_or_bytes).resolve())
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", source, "-vn"]
    if max_seconds is not None:
        command += ["-t", str(float(max_seconds))]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, input=encoded, capture_output=True, timeout=600, check=False)
    if result.returncode:
        raise ValueError(
            "Cannot decode audio: " + result.stderr.decode(errors="replace")[-1200:]
        )
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=True)


def _load_with_soundfile(path_or_bytes):
    import soundfile as sf

    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        source = io.BytesIO(bytes(path_or_bytes))
    else:
        source = str(path_or_bytes)
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float32)
    return _resample(mono, rate)


def load_audio(audio, *, sampling_rate=None, max_seconds=None, preset="default"):
    """Decode a path/bytes/stream or accept a mono waveform, to 24 kHz float32.

    No amplitude normalization is applied (matching the official processor).
    """
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    if isinstance(audio, (str, Path)) or isinstance(audio, (bytes, bytearray, memoryview)):
        if isinstance(audio, (bytes, bytearray, memoryview)) and not bytes(audio):
            raise ValueError("Encoded audio must not be empty")
        waveform = _load_with_ffmpeg(audio, max_seconds)
        if waveform is None:
            waveform = _load_with_soundfile(audio)
    else:
        if (
            not isinstance(sampling_rate, numbers.Real)
            or not math.isfinite(sampling_rate)
            or sampling_rate <= 0
            or sampling_rate != int(sampling_rate)
        ):
            raise ValueError("Provide sampling_rate for an array or tensor waveform")
        waveform = np.asarray(audio, dtype=np.float32)
        if waveform.ndim == 2:
            if waveform.shape[0] > 32:
                raise ValueError("Multichannel audio must have shape [channels, samples]")
            waveform = waveform.mean(axis=0)
        if waveform.ndim != 1:
            raise ValueError("Audio must have shape [samples] or [channels, samples]")
        if int(sampling_rate) != SAMPLE_RATE:
            waveform = _resample(waveform, int(sampling_rate))
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if max_seconds is not None:
        waveform = waveform[: round(max_seconds * SAMPLE_RATE)]
    if waveform.size < MINIMUM_SAMPLES or not np.isfinite(waveform).all():
        raise ValueError("Audio must contain at least 1025 finite samples at 24 kHz")
    return waveform


def slice_audio(audio, start, seconds):
    offset, count = round(start * SAMPLE_RATE), round(seconds * SAMPLE_RATE)
    result = audio[offset:offset + count]
    if len(result) < count:
        result = np.pad(result, (0, count - len(result)))
    return result.astype(np.float32, copy=False)
