"""Whole-song SheetSage2 transcription: sliding windows, prefix stitching, exports.

Ported from ``pipeline_sheetsage2.py`` of the released reference. The model
calls go to :class:`sheetsage2_vt.engine.SheetSage2Engine`; tensor exports are
written as NumPy ``.npy``/``.npz`` files instead of safetensors.
"""
from pathlib import Path
import json
import time

import numpy as np

from .audio import SAMPLE_RATE, load_audio, slice_audio
from .exports import export_result
from .generation import (
    FULL_TASK_PROMPTS, build_overlap_prefix_tokens, decode_generated_tokens,
    event_time_map, stitched_window_events, write_window_tokens,
)
from .io_utils import atomic_write_text

FRAME_RATE = 25.0
INPUTS_TO_LOGITS_RATIO = 960


def sliding_window_plan(duration, window_seconds=300.0, overlap_seconds=200.0, lookahead_seconds=100.0):
    if not duration > 0 or not window_seconds > 0:
        raise ValueError("Duration and window length must be positive")
    if not 0 <= lookahead_seconds <= overlap_seconds < window_seconds:
        raise ValueError("Require 0 <= lookahead <= overlap < window length")
    hop = window_seconds - overlap_seconds
    start, accepted = 0.0, 0.0
    result = []
    while True:
        last = start + window_seconds >= duration - 1e-6
        accept_end = duration if last else start + window_seconds - lookahead_seconds
        result.append(dict(
            start=start, end=min(duration, start + window_seconds),
            accept_start=accepted, accept_end=accept_end, prefix_end=accepted,
            generation_stop=None if last else window_seconds - lookahead_seconds,
        ))
        if last:
            return result
        accepted = accept_end
        start = min(start + hop, duration - window_seconds)


class _WindowTensors:
    """Collects optional per-window features/logits; saves NPZ or keeps in memory."""

    def __init__(self, output_dir, index, window, export_logits, export_scores):
        self.directory = (
            Path(output_dir) / "tensors" / f"window-{index:04d}" if output_dir is not None else None
        )
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.window = dict(window)
        self.window_index = index
        self.export_logits = bool(export_logits)
        self.export_scores = bool(export_scores)
        self.files = []
        self.logits = []
        self.scores = []
        self.data = None if self.directory is not None else {
            "window_index": index, "window": dict(window),
        }

    def _save_npz(self, name, arrays):
        if self.directory is not None:
            np.savez(self.directory / name, **arrays)
            self.files.append(name)
        return arrays

    def encoder_payload(self, window, memory, states, valid_seconds):
        frames = int(memory.shape[0])
        payload = {
            "encoder_last_hidden_state": np.ascontiguousarray(memory, np.float32),
            "feature_attention_mask": (np.arange(frames) / FRAME_RATE < valid_seconds)[None].astype(bool),
            "frame_times": np.arange(frames, dtype=np.float64) / FRAME_RATE + float(window["start"]),
        }
        if "input_hidden" in states:
            payload["input_hidden_state"] = np.ascontiguousarray(states["input_hidden"], np.float32)
        if "mixed" in states:
            payload["mixed_hidden_state"] = np.ascontiguousarray(states["mixed"], np.float32)
        if "layer_23" in states:
            payload["backbone_last_hidden_state"] = np.ascontiguousarray(states["layer_23"], np.float32)
        layers = {k: v for k, v in states.items() if k.startswith("layer_")}
        if len(layers) <= 1:  # export_embeddings only captures layer_23 for backbone_last_hidden_state
            layers = {}
        if layers:
            # backbone_hidden_states.<i> in saved files; dictionary in memory mode
            layers = {f"backbone_hidden_states.{k.split('_')[1]}": np.ascontiguousarray(v, np.float32)
                      for k, v in sorted(layers.items(), key=lambda kv: int(kv[0].split("_")[1]))}
            if self.directory is not None:
                payload.update(layers)
            else:
                payload["backbone_hidden_states"] = layers
        if self.directory is not None:
            self._save_npz("audio.npz", payload)
        else:
            self.data["audio"] = payload

    def capture(self, position, logits, masked):
        if self.export_logits:
            self.logits.append(np.ascontiguousarray(logits, np.float32))
        if self.export_scores:
            self.scores.append(np.ascontiguousarray(masked, np.float32))

    def finish(self, memory=None, hidden_states=None):
        arrays = {}
        if self.export_logits and self.logits:
            arrays["logits"] = np.stack(self.logits)
        if self.export_scores and self.scores:
            arrays["scores"] = np.stack(self.scores)
        metadata = dict(self.window)
        metadata["frame_rate"] = FRAME_RATE
        if self.directory is not None:
            if arrays:
                self._save_npz("tokens.npz", arrays)
            metadata["files"] = self.files
            metadata["token_position_convention"] = (
                "logits predict the token at token_position; rows cover generated tokens after the prompt prefix"
            )
            (self.directory / "index.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            return None
        if self.data is not None:
            if arrays:
                self.data["tokens"] = arrays
            else:
                self.data.pop("logits", None)
                self.data.pop("scores", None)
            self.data["metadata"] = metadata
        return self.data


class Transcriber:
    def __init__(self, engine, dtype=None):
        self.engine = engine
        self.tokenizer = engine.tokenizer
        self.window_seconds = float(engine.window_seconds)
        self.max_output_seq_len = int(engine.max_output_seq_len)
        self.dtype = dtype or getattr(engine, "dtype", "f32")

    def analyze(self, audio_path, output_dir=None, *, prompts=FULL_TASK_PROMPTS,
                sampling_rate=None, max_seconds=None, preset="default",
                overlap_seconds=None, lookahead_seconds=None, progress=None,
                export_logits=False, export_scores=False, export_embeddings=False,
                output_hidden_states=False, melody_only=False):
        def report(stage, **fields):
            if progress:
                progress(dict(stage=stage, **fields))

        if not isinstance(melody_only, bool):
            raise ValueError("melody_only must be True or False")
        if preset not in ("default", "paper"):
            raise ValueError("preset must be default or paper")
        defaults = (200.0, 100.0) if preset == "default" else (100.0, 0.0)
        overlap_seconds = defaults[0] if overlap_seconds is None else float(overlap_seconds)
        lookahead_seconds = defaults[1] if lookahead_seconds is None else float(lookahead_seconds)
        if preset == "paper" and (overlap_seconds, lookahead_seconds) != defaults:
            raise ValueError("paper preset fixes overlap=100 and lookahead=0")
        started = time.monotonic()
        output_dir = Path(output_dir) if output_dir is not None else None
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
        tensor_results = []
        prompts = self.tokenizer.normalize_prompts(prompts)
        if "timestamp" not in prompts:
            raise ValueError("timestamp is required to export timed annotations")
        report("audio")
        audio = load_audio(audio_path, sampling_rate=sampling_rate, max_seconds=max_seconds, preset=preset)
        duration = len(audio) / SAMPLE_RATE
        window_length = self.window_seconds
        plan = sliding_window_plan(duration, window_length, overlap_seconds, lookahead_seconds)
        stitched, records, warnings = [], [], []
        for index, window in enumerate(plan):
            report("encoding", window=index + 1, windows=len(plan), start=window["start"])
            segment = slice_audio(audio, window["start"], window_length)
            prefix, base = None, 0
            if index:
                _, prefix, base = build_overlap_prefix_tokens(
                    stitched, self.tokenizer, prompts, window["start"], window["prefix_end"])
                if prefix is not None:
                    if preset == "paper" and len(prefix) >= self.max_output_seq_len - 16:
                        warnings.append(f"Window {index + 1}: overlap prefix exceeded the context")
                        prefix = None
                    elif preset != "paper" and len(prefix) >= self.max_output_seq_len - 128:
                        raise ValueError("Overlap prefix fills the context; reduce overlap_seconds")
            tick = time.monotonic()
            need_tensors = export_logits or export_scores or export_embeddings or output_hidden_states
            tensor_record = _WindowTensors(output_dir, index, window, export_logits, export_scores) if need_tensors else None
            if export_embeddings or output_hidden_states:
                memory, states = self.engine.encode(
                    segment, output_hidden_states=bool(output_hidden_states),
                    capture_extras=bool(export_embeddings))
                tensor_record.encoder_payload(window, memory, states, window["end"] - window["start"])
            else:
                memory, states = self.engine.encode(segment, output_hidden_states=False)
            tokens = self.engine.generate(
                memory, prompts=prompts, prefix_tokens=prefix,
                stop_time_seconds=(
                    None if preset == "paper" else
                    window["generation_stop"] if window["generation_stop"] is not None else
                    min(duration - window["start"], window_length)
                ),
                max_sequence_length=self.max_output_seq_len,
                step_callback=tensor_record.capture if tensor_record is not None and (export_logits or export_scores) else None,
                progress_callback=lambda n: report("decoding", window=index + 1, windows=len(plan), tokens=n),
            )
            if tensor_record is not None:
                data = tensor_record.finish()
                if data is not None:
                    tensor_results.append(data)
            if len(tokens) > self.max_output_seq_len:
                warnings.append(f"Window {index + 1} reached the token limit; inspect its token coverage")
            song_id = Path(audio_path).stem if isinstance(audio_path, (str, Path)) else "audio"
            decoded, warning = decode_generated_tokens(self.tokenizer, tokens, song_id, index)
            if warning:
                warnings.append(warning["error"])
            lookup = event_time_map(decoded, window_length)
            accepted = stitched_window_events(
                decoded, lookup, window["start"], window["accept_start"], window["accept_end"],
                duration, index, global_subbeat_base=base or 0,
            )
            stitched.extend(accepted)
            if preset == "paper":
                stitched.sort(key=lambda e: (float(e.get("time", 0)), int(e.get("window_index", 0)),
                                             int(e.get("source_subbeat", e["subbeat"]))))
            record = dict(window, window_index=index, prefix_tokens=0 if prefix is None else len(prefix),
                          tokens=tokens, events=len(decoded["events"]), accepted_events=len(accepted),
                          elapsed_seconds=time.monotonic() - tick)
            records.append(record)
            report("window_complete", window=index + 1, windows=len(plan), tokens=len(tokens))
        if preset != "paper":
            stitched.sort(key=lambda e: (e["time"], e["global_subbeat"]))
        decoded = dict(schema_version=self.tokenizer.schema_version,
                       prompts=list(prompts), events=stitched, has_eos=True)
        report("notation")
        exported = export_result(decoded, self.tokenizer, output_dir, duration,
                                 paper=preset == "paper", melody_only=melody_only)
        payload = exported.pop("payload")
        if output_dir is not None:
            write_window_tokens(output_dir / "tokens.txt", records, self.tokenizer)
            atomic_write_text(output_dir / "tokens.json", json.dumps([
                dict(r, tokens=list(r["tokens"])) for r in records
            ]))
        result = dict(
            audio=Path(audio_path).name if isinstance(audio_path, (str, Path)) else "audio",
            duration_seconds=duration, prompts=list(prompts), preset=preset, melody_only=melody_only,
            dtype=self.dtype,
            window_seconds=window_length, overlap_seconds=overlap_seconds, lookahead_seconds=lookahead_seconds,
            windows=[dict(r, tokens=len(r["tokens"])) for r in records],
            elapsed_seconds=time.monotonic() - started, warnings=warnings,
            peak_gpu_mib=0,
            **exported,
        )
        if output_dir is not None:
            atomic_write_text(output_dir / "result.json", json.dumps(result, indent=2))
        report("complete", **exported)
        return dict(result, num_events=result["events"], **payload,
                    tokens=[list(r["tokens"]) for r in records], tensors=tensor_results,
                    _metadata=result)


def transcribe(engine, audio, output_dir=None, *, dtype=None, melody_only=False, **kwargs):
    """Transcribe a path, encoded audio bytes, binary stream, or waveform."""
    if not isinstance(melody_only, bool):
        raise ValueError("melody_only must be True or False")
    output_dir = Path(output_dir) if output_dir is not None else None
    result = Transcriber(engine, dtype=dtype).analyze(audio, output_dir, melody_only=melody_only, **kwargs)
    metadata = result.pop("_metadata", None)
    if metadata is None:
        metadata = dict(result)
    if melody_only and not result.get("abc"):
        reason = result.get("abc_error") or "No ABC score was produced"
        error = RuntimeError(f"Melody-only ABC unavailable: {reason}")
        error.result = result
        raise error
    return result
