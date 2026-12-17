"""Streaming audio windows for ACE Music V1 Flash.

Port of the official streaming scheme (``acemusic/timeline.py`` and the window loop
of ``pipeline.py``): the LM keeps writing music tokens (25 per second of audio)
while the DiT renders fixed 768-frame windows (30.72 s) as soon as enough tokens
exist. After the first window, every later window starts 256 frames (10.24 s)
back, re-denoises the locked overlap except ``redo`` frames, and adds 512 new
frames (20.48 s) of audio.

Every window uses the song's seed for its noise, the previous window latent as
``reference`` and only the stable prefix of each window's PCM is published; the
rest stays pending and cross-fades into the next window. The output is
bit-for-bit the same layout the official CLI produces in streaming mode, adapted
to this port's decoder (whose window PCM length is exactly ``frames * 1920``
samples; there is no codec tail to trim).
"""
from dataclasses import dataclass
import time

import numpy as np

FRAME_RATE = 25
SAMPLE_RATE = 48000
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE   # 1920
CONTEXT_FRAMES = 256                             # 10.24 s overlap looked back by each window
HOP_FRAMES = 512                                 # 20.48 s new audio per non-final window
WINDOW_FRAMES = CONTEXT_FRAMES + HOP_FRAMES      # 768 frames = 30.72 s
DEFAULT_REDO = 16                                # frames re-denoised inside the overlap
LATENT_DIM = 128


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    overlap: int
    redo: int
    final: bool

    @property
    def frames(self) -> int:
        return self.end - self.start

    @property
    def locked(self) -> int:
        return self.overlap - self.redo

    @property
    def stable_frames(self) -> int:
        """Absolute frame boundary safe to publish before the next window arrives."""
        return self.end if self.final else max(0, self.end - CONTEXT_FRAMES)

    @property
    def stable_pcm_end(self) -> int:
        return self.stable_frames * SAMPLES_PER_FRAME


class StreamingSong:
    """Render a song in streaming windows while the LM is still writing tokens.

    ``get_audio_engines()`` is called lazily on the first window and must return
    ``(dit, decoder)``. ``on_pcm(chunk, start_sample)`` receives stable float32
    stereo PCM chunks in absolute sample order while the song is being produced.
    """

    def __init__(self, *, condition=None, seed=42, sampler="midpoint", steps=None,
                 redo=DEFAULT_REDO, get_audio_engines=None, on_pcm=None, on_progress=None,
                 log=None, window_frames=WINDOW_FRAMES, context_frames=CONTEXT_FRAMES,
                 hop_frames=HOP_FRAMES, sample_rate=SAMPLE_RATE):
        if not 0 <= redo <= context_frames < window_frames:
            raise ValueError("require 0 <= redo <= context <= window frames")
        if hop_frames != window_frames - context_frames or hop_frames <= 0:
            raise ValueError("streaming requires hop == window - context")
        self.condition = dict(condition) if isinstance(condition, dict) else condition
        self.seed = int(seed)
        self.sampler = sampler
        self.steps = steps
        self.redo = int(redo)
        self.window_frames = int(window_frames)
        self.context_frames = int(context_frames)
        self.hop_frames = int(hop_frames)
        self.samples_per_frame = int(sample_rate) // FRAME_RATE
        self.sample_rate = int(sample_rate)
        self.get_audio_engines = get_audio_engines
        self.on_pcm = on_pcm
        self.on_progress = on_progress
        self.log = log if log is not None else (lambda *a: None)
        self.dit = None
        self.decoder = None

        self.latent = np.empty((0, LATENT_DIM), np.float32)
        self.pending = np.empty((0, 2), np.float32)
        self.committed = 0
        self._published_chunks = []
        self.windows = []
        self.closed = False

    # ---- timeline ----
    def set_condition(self, condition):
        self.condition = dict(condition) if isinstance(condition, dict) else condition

    def next_window(self, available, closed):
        """The next window to render, or None while more tokens are needed."""
        previous = len(self.latent)
        if available <= previous:
            return None
        overlap = min(previous, self.context_frames)
        target = previous - overlap + self.window_frames
        if not closed and available < target:
            return None
        end = min(available, target)
        redo = min(overlap, self.redo)
        return Window(previous - overlap, end, overlap, redo, bool(closed and end == available))

    def reference(self, window):
        if not window.overlap:
            return np.zeros((0, LATENT_DIM), np.float32)
        return self.latent[window.start:window.start + window.overlap].copy()

    def _accept(self, window, latent, pcm):
        length = window.frames
        expected = length * self.samples_per_frame
        if latent.shape != (length, LATENT_DIM):
            raise ValueError(f"window latent shape {latent.shape} != {(length, LATENT_DIM)}")
        if len(pcm) != expected:
            raise ValueError(f"window PCM length {len(pcm)} != {expected}")
        if len(self.latent) != window.start + window.overlap:
            raise ValueError("stale streaming window")
        offset = self.committed - window.start * self.samples_per_frame
        if not 0 <= offset <= len(pcm):
            raise ValueError("decoded window does not cover the next PCM sample")
        continuation = pcm[offset:].astype(np.float32, copy=True)
        # Fade the previous window's pending tail into the new window's opening.
        fade = min(len(self.pending), len(continuation))
        if fade:
            weight = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            continuation[:fade] = (1.0 - weight) * self.pending[:fade] + weight * continuation[:fade]
        count = min(len(continuation), max(0, window.stable_pcm_end - self.committed))
        begin = self.committed
        self.committed += count
        self.pending = continuation[count:]
        if not np.array_equal(latent[:window.locked], self.reference(window)[:window.locked]):
            raise ValueError("locked streaming prefix changed")
        self.latent = np.concatenate((self.latent[:window.start], latent.astype(np.float32, copy=False)), 0)
        return begin, continuation[:count]

    # ---- rendering ----
    def _ensure_audio(self):
        if self.dit is None or self.decoder is None:
            if self.get_audio_engines is None:
                raise RuntimeError("StreamingSong has no audio engine loader")
            self.dit, self.decoder = self.get_audio_engines()

    def _target_samples(self):
        cond = self.condition
        seconds = cond.get("duration_seconds") if isinstance(cond, dict) else getattr(cond, "duration_seconds", None)
        if not seconds:
            return 0
        return int(round(float(seconds) * self.sample_rate))

    def render_window(self, window, tokens):
        self._ensure_audio()
        codes = [int(t) for t in tokens[window.start:window.end]]
        if len(codes) != window.frames:
            raise ValueError("token slice does not match the window")
        reference = self.reference(window)
        t0 = time.monotonic()
        latent = self.dit.generate(
            codes, self.condition, seed=self.seed, steps=self.steps, sampler=self.sampler,
            reference=reference, redo=window.redo, full_context=False,
        )
        dit_seconds = time.monotonic() - t0
        t1 = time.monotonic()
        pcm = self.decoder.decode(latent)
        decode_seconds = time.monotonic() - t1
        begin, published = self._accept(window, latent, pcm)
        if len(published):
            self._published_chunks.append(published.astype(np.float32, copy=True))
            if self.on_pcm is not None:
                self.on_pcm(published.astype(np.float32, copy=False), begin)
        index = len(self.windows) + 1
        entry = {
            "index": index, "start": window.start, "end": window.end, "frames": window.frames,
            "overlap": window.overlap, "redo": window.redo, "final": window.final,
            "locked": window.locked, "dit_seconds": round(dit_seconds, 3),
            "decode_seconds": round(decode_seconds, 3),
            "published_samples": int(len(published)), "committed_samples": int(self.committed),
            "committed_seconds": round(self.committed / self.sample_rate, 3),
        }
        self.windows.append(entry)
        self.log(
            f"[stream] window {index}: frames {window.start}-{window.end} "
            f"({window.frames}{', final' if window.final else ''}, overlap {window.overlap}, redo {window.redo}) "
            f"DiT {dit_seconds:.2f}s decode {decode_seconds:.2f}s "
            f"published {len(published) / self.sample_rate:.2f}s "
            f"(committed {self.committed / self.sample_rate:.1f}s)"
        )
        if self.on_progress is not None:
            self.on_progress(self.committed, self._target_samples())
        return entry

    def render_ready(self, tokens, closed=False):
        """Render every window whose tokens are available; returns windows rendered."""
        rendered = []
        while True:
            window = self.next_window(len(tokens), closed)
            if window is None:
                break
            rendered.append(self.render_window(window, tokens))
        return rendered

    def finish(self):
        """Flush the pending tail after the last window and return the full raw PCM."""
        self.closed = True
        if len(self.pending):
            begin = self.committed
            tail = self.pending.astype(np.float32, copy=True)
            self.committed += len(tail)
            self.pending = np.empty((0, 2), np.float32)
            self._published_chunks.append(tail)
            if self.on_pcm is not None:
                self.on_pcm(tail, begin)
            self.log(f"[stream] flushed tail {len(tail) / self.sample_rate:.2f}s "
                     f"(total {self.committed / self.sample_rate:.1f}s)")
            if self.on_progress is not None:
                self.on_progress(self.committed, self._target_samples())
        if not self._published_chunks:
            return np.zeros((0, 2), np.float32)
        return np.concatenate(self._published_chunks, axis=0).astype(np.float32, copy=False)
