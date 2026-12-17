"""Incremental audio playback for ACE Music Studio streaming generation.

``StreamPlayer`` buffers PCM chunks emitted by the worker thread and plays them
through a ``QAudioSink`` in push mode (48 kHz stereo Int16). It is intentionally
independent from the generation code so the GUI can ignore/mute it or run
without QtMultimedia.

The preview uses a fixed soft-clip gain: the final saved WAV is still mastered
by ``audio_output.write_wav`` (-16 LUFS + oversampled soft clip) from the raw
decoder PCM, exactly like the non-streaming path.
"""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QObject, QTimer

SAMPLE_RATE = 48000
CHANNELS = 2
PREVIEW_GAIN = 3.0
PREVIEW_HEADROOM = 0.9


def preview_pcm_bytes(chunk) -> bytes:
    """float32 [n, 2] decoder PCM -> interleaved little-endian Int16 bytes for playback."""
    x = np.asarray(chunk, np.float32)
    if not x.size:
        return b""
    y = np.tanh(x * PREVIEW_GAIN) * PREVIEW_HEADROOM
    pcm = np.clip(np.rint(y * 32767.0), -32768, 32767).astype("<i2", copy=False)
    return pcm.tobytes()


class StreamPlayer(QObject):
    """Push-mode QAudioSink player with a host-side ring buffer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._QAudioSink = None
        self._QAudioFormat = None
        self._QMediaDevices = None
        try:
            from PyQt6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

            self._QAudioSink = QAudioSink
            self._QAudioFormat = QAudioFormat
            self._QMediaDevices = QMediaDevices
            self.available = True
        except Exception:
            self.available = False
        self._sink = None
        self._io = None
        self._buffer = bytearray()
        self._volume = 0.8
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._pump)
        self._fed_bytes = 0

    @property
    def volume(self) -> float:
        return self._volume

    def set_volume(self, value: float):
        try:
            self._volume = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return
        if self._sink is not None:
            try:
                self._sink.setVolume(self._volume)
            except Exception:
                pass

    def start(self):
        """Reset the buffer for a new generation."""
        self.stop()

    def feed_pcm(self, chunk):
        """Append a float32 stereo PCM chunk (converted to preview Int16 bytes)."""
        if not self.available:
            return
        data = preview_pcm_bytes(chunk)
        if data:
            self.feed_bytes(data)

    def feed_bytes(self, data: bytes):
        if not self.available or not data:
            return
        self._buffer.extend(data)
        self._fed_bytes += len(data)
        if self._sink is None:
            self._create_sink()

    def _create_sink(self):
        try:
            fmt = self._QAudioFormat()
            fmt.setSampleRate(SAMPLE_RATE)
            fmt.setChannelCount(CHANNELS)
            fmt.setSampleFormat(self._QAudioFormat.SampleFormat.Int16)
            device = self._QMediaDevices.defaultAudioOutput()
            if device is None or device.isNull():
                self.available = False
                return
            self._sink = self._QAudioSink(device, fmt, self)
            self._sink.setBufferSize(192000)  # ~1 s of 48 kHz stereo Int16
            self._sink.setVolume(self._volume)
            self._io = self._sink.start()
            self._timer.start()
        except Exception:
            self._sink = None
            self._io = None

    def _pump(self):
        if self._sink is None or self._io is None:
            return
        try:
            free = int(self._sink.bytesFree())
        except Exception:
            return
        if free <= 0 or not self._buffer:
            return
        n = min(len(self._buffer), free)
        n -= n % 4  # one stereo Int16 frame = 4 bytes
        if n <= 0:
            return
        chunk = bytes(self._buffer[:n])
        del self._buffer[:n]
        try:
            self._io.write(chunk)
        except Exception:
            pass

    def buffered_bytes(self) -> int:
        return len(self._buffer)

    def stop(self):
        self._timer.stop()
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            try:
                self._sink.deleteLater()
            except Exception:
                pass
        self._sink = None
        self._io = None
        self._buffer.clear()
        self._fed_bytes = 0

    def shutdown(self):
        self.stop()
