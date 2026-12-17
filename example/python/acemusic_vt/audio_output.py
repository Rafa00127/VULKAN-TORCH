"""48 kHz stereo listening output: loudness gain, oversampled soft clip, 24-bit WAV.

Ported from ``acemusic/audio_output.py`` (BS.1770 K-weighted gated gain to -16 LUFS,
4x Hann-windowed-sinc oversampled exponential knee, 24-bit stereo WAV).
"""
import wave
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.signal import resample_poly, sosfilt

RATE = 48000
BLOCK = RATE * 4
HOP = RATE // 10
TARGET_LUFS = -16.0
K_WEIGHT = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
)
_phase = np.arange(-135, 136) * (0.95 / 4)
FIR = (np.sinc(_phase) * np.cos(np.clip(_phase, -32, 32) * np.pi / 64) ** 2 * (0.95 / 4)).astype(np.float32)
CONTEXT = 70


def track_gain(audio):
    """Gate overlapping 400 ms K-weighted blocks and return one stereo gain."""
    if not len(audio):
        return 1.0
    energies = []
    state = np.zeros((2, 2, 2))
    for start in range(0, len(audio), BLOCK):
        samples = audio[start:start + BLOCK]
        if not np.isfinite(samples).all():
            raise ValueError("Non-finite decoder PCM")
        filtered, state = sosfilt(K_WEIGHT, samples, axis=0, zi=state)
        power = np.square(filtered).sum(axis=1)
        if len(audio) < 4 * HOP:
            power = np.pad(power, (0, 4 * HOP - len(power)))
        hops = len(power) // HOP
        energies.extend(power[:hops * HOP].reshape(hops, HOP).mean(axis=1))
    blocks = np.convolve(energies, np.full(4, 0.25), mode="valid")
    audible = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not audible.size:
        return 1.0
    gated = audible[audible >= audible.mean() * 0.1]
    loudness = -0.691 + 10 * np.log10(gated.mean())
    return float(10 ** ((TARGET_LUFS - loudness) / 20))


def soft_clip(audio):
    """Oversampled exponential knee, then bound output samples."""
    if not len(audio):
        return audio
    up = resample_poly(audio, 4, 1, axis=0, window=FIR)
    threshold = 10 ** (-0.01 / 20)
    knee = 10 ** (-2 / 20)
    room = threshold - knee
    mag = np.abs(up)
    above = mag > knee
    up[above] = np.sign(up[above]) * (threshold - room * np.exp(-(mag[above] - knee) / room))
    return resample_poly(up, 1, 4, axis=0, window=FIR).clip(-1, 1)


def processed_range(audio, start, end, gain):
    left = max(0, start - CONTEXT)
    samples = audio[left:min(len(audio), end + CONTEXT)] * np.float32(gain)
    return soft_clip(samples)[start - left:end - left]


def write_wav(audio, destination):
    """Publish a complete 24-bit listening WAV and return the applied gain."""
    gain = track_gain(audio)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with wave.open(str(path), "wb") as output:
            output.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
            for start in range(0, len(audio), BLOCK):
                chunk = processed_range(audio, start, min(start + BLOCK, len(audio)), gain)
                ints = np.rint(chunk * 8388608).clip(-8388608, 8388607).astype("<i4")
                output.writeframesraw(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return gain
