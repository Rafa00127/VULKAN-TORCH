"""Incremental audio playback for ACE Music Studio.

``StreamPlayer`` buffers PCM chunks emitted by the worker thread and plays them
through a ``QAudioSink`` in push mode (48 kHz stereo Int16). It is intentionally
independent from the generation code so the GUI can ignore/mute it or run
without QtMultimedia.

The same sink also replays a finished WAV (``play_file`` / ``seek_seconds``), so
the GUI can draw one playback progress bar for both the live streaming preview
and a replay of the saved result.

The preview uses a fixed soft-clip gain: the final saved WAV is still mastered
by ``audio_output.write_wav`` (-16 LUFS + oversampled soft clip) from the raw
decoder PCM, exactly like the non-streaming path.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QObject, QTimer

SAMPLE_RATE = 48000
CHANNELS = 2
FRAME_BYTES = CHANNELS * 2          # one stereo Int16 frame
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


def wav_to_int16(path) -> bytes:
    """Read a 48 kHz stereo 16/24-bit PCM WAV (the studio's output format) as Int16 bytes."""
    with wave.open(str(path), "rb") as handle:
        channels, width, rate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
        if channels != CHANNELS or rate != SAMPLE_RATE or width not in (2, 3):
            raise ValueError(
                f"unsupported WAV format: {channels} channel(s), {width * 8}-bit, {rate} Hz"
            )
        parts = []
        while True:
            raw = handle.readframes(1 << 18)          # ~5.5 s per block
            if not raw:
                break
            if width == 2:
                parts.append(raw)
                continue
            a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)   # 24-bit little-endian
            v = np.where(v >= 0x800000, v - 0x1000000, v)    # sign-extend
            parts.append((v >> 8).astype("<i2").tobytes())
        return b"".join(parts)


class StreamPlayer(QObject):
    """Push-mode QAudioSink player with a host-side ring buffer.

    Modes: ``idle``, ``stream`` (live preview fed by ``feed_bytes``), ``file``
    (replay of a saved WAV) and ``paused`` (a file replay suspended).
    """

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
        self._mode = "idle"
        self._file_pcm = b""
        self._file_cursor = 0
        self._seek_base = 0.0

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
        """Reset the buffer for a new generation (live streaming preview)."""
        self.stop()
        self._mode = "stream"

    def feed_pcm(self, chunk):
        """Append a float32 stereo PCM chunk (converted to preview Int16 bytes)."""
        if not self.available:
            return
        data = preview_pcm_bytes(chunk)
        if data:
            self.feed_bytes(data)

    def feed_bytes(self, data: bytes):
        if not self.available or not data or self._mode == "file" or self._mode == "paused":
            return
        self._buffer.extend(data)
        self._fed_bytes += len(data)
        if self._sink is None:
            self._create_sink()

    # ---- replay of a saved WAV ----
    def play_file(self, path, start_seconds: float = 0.0):
        """Replay a saved 48 kHz stereo WAV through the same sink (from ``start_seconds``)."""
        if not self.available:
            raise RuntimeError("QtMultimedia audio output is not available")
        pcm = wav_to_int16(Path(path))          # raises ValueError for unsupported formats
        self.stop()
        self._file_pcm = pcm
        self._mode = "file"
        if self._sink is None:
            self._create_sink()
        self._seek(start_seconds)

    def seek_seconds(self, seconds: float):
        """Jump inside the file being replayed (no-op for the live streaming preview)."""
        if self._mode not in ("file", "paused"):
            return
        if self._mode == "paused" and self._sink is not None:
            try:
                self._sink.resume()
            except Exception:
                pass
            self._mode = "file"
        self._seek(seconds)

    def _seek(self, seconds: float):
        total = self.total_seconds()
        t = max(0.0, min(float(seconds), total))
        self._seek_base = t
        self._file_cursor = int(t * SAMPLE_RATE) * FRAME_BYTES
        self._file_cursor -= self._file_cursor % FRAME_BYTES
        if self._sink is None:
            self._create_sink()
        else:
            try:
                self._sink.reset()              # drop queued audio, processedUSecs restarts
            except Exception:
                pass
            try:
                self._io = self._sink.start()
            except Exception:
                self._io = None
        if not self._timer.isActive():
            self._timer.start()
        self._pump()

    def pause(self):
        if self._sink is None or self._mode != "file":
            return
        try:
            self._sink.suspend()
        except Exception:
            return
        self._mode = "paused"

    def resume(self):
        if self._sink is None or self._mode != "paused":
            return
        try:
            self._sink.resume()
        except Exception:
            return
        self._mode = "file"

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
        if self._sink is None or self._io is None or self._mode == "paused":
            return
        try:
            free = int(self._sink.bytesFree())
        except Exception:
            return
        free -= free % FRAME_BYTES
        if free <= 0:
            return
        if self._mode == "file":
            remaining = len(self._file_pcm) - self._file_cursor
            n = min(free, remaining)
            n -= n % FRAME_BYTES
            if n <= 0:
                return
            chunk = self._file_pcm[self._file_cursor:self._file_cursor + n]
            self._file_cursor += n
            try:
                self._io.write(chunk)
            except Exception:
                pass
            return
        if not self._buffer:
            return
        n = min(len(self._buffer), free)
        n -= n % FRAME_BYTES          # one stereo Int16 frame = 4 bytes
        if n <= 0:
            return
        chunk = bytes(self._buffer[:n])
        del self._buffer[:n]
        try:
            self._io.write(chunk)
        except Exception:
            pass

    # ---- position / state for the GUI progress bar ----
    def is_file_mode(self) -> bool:
        return self._mode in ("file", "paused")

    def is_paused(self) -> bool:
        return self._mode == "paused"

    def is_active(self) -> bool:
        return self._sink is not None

    def total_seconds(self) -> float:
        if self._mode in ("file", "paused") and self._file_pcm:
            return len(self._file_pcm) / FRAME_BYTES / SAMPLE_RATE
        return self._fed_bytes / FRAME_BYTES / SAMPLE_RATE

    def position_seconds(self) -> float:
        """How much audio has actually been played (QAudioSink processed time)."""
        if self._sink is None:
            return 0.0
        try:
            processed = float(self._sink.processedUSecs()) / 1e6
        except Exception:
            processed = 0.0
        base = self._seek_base if self._mode in ("file", "paused") else 0.0
        pos = max(0.0, base + processed)
        total = self.total_seconds()
        return min(pos, total) if total > 0 else pos

    def is_playing(self) -> bool:
        """True while audio is audible or queued in the sink."""
        if self._sink is None or self._mode in ("idle", "paused"):
            return False
        try:
            queued = self._sink.bytesFree() < self._sink.bufferSize()
        except Exception:
            queued = False
        if self._mode == "file":
            return self._file_cursor < len(self._file_pcm) or queued
        return bool(self._buffer) or queued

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
        self._file_pcm = b""
        self._file_cursor = 0
        self._seek_base = 0.0
        self._mode = "idle"

    def shutdown(self):
        self.stop()
