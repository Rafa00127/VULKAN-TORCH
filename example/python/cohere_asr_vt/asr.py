"""Cohere Transcribe 2.0 ASR engine on vulkantorch (transcription + word timestamps)."""

from __future__ import annotations

import json
import os
import time
import unicodedata

import numpy as np

import vulkantorch as mt

from cohere_asr_vt import _paths
from cohere_asr_vt import mel as MEL
from cohere_asr_vt import model as M
from cohere_asr_vt.align import WordAligner
from cohere_asr_vt.sentences import sentence_segments
from cohere_asr_vt import weights as W

LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko",
    "nl", "pl", "pt", "vi", "zh",
)
_NO_SPACE_LANGS = {"ja", "zh"}


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF66 <= cp <= 0xFF9F)
    )


def _is_cjk_text(text: str) -> bool:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    return 2 * sum(_is_cjk_char(ch) for ch in letters) > len(letters)


def _reassemble_chunk_texts(texts, separator: str) -> str:
    """Same joining rule as CohereAsrV2Processor._reassemble_chunk_texts."""
    non_empty = [t for t in texts if t and t.strip()]
    if not non_empty:
        return ""
    parts = [non_empty[0].rstrip()] + [t.strip() for t in non_empty[1:]]
    return separator.join(parts)


class CohereAsr:
    def __init__(self, model_dir=None, dtype="f16", verbose=False, f32acc=None, gguf=None):
        # f32acc: f32 accumulation for F16-weight compute (default: on for f16,
        # moot for f32). With it, f16 weights match the f32 reference output
        # (word timestamps included) at ~the same speed.
        # Weights source: an explicit `gguf` path, else <model_dir>/<GGUF_NAME>
        # (cohere-transcribe-2.0.f16.gguf, from tools/convert/convert_cohere_asr_to_gguf.py)
        # when dtype == "f16" and it exists, else model.safetensors.
        self.model_dir = os.path.abspath(model_dir or _paths.MODEL_DIR)
        self.rt = mt.Runtime()
        self.gpu = self.rt.gpu()
        mt.set_default_device(self.gpu, runtime=self.rt)
        t0 = time.perf_counter()
        gguf_path = gguf
        if gguf_path is None and dtype == "f16":
            cand = os.path.join(self.model_dir, W.GGUF_NAME)
            if os.path.exists(cand):
                gguf_path = cand
        if gguf_path is not None:
            self.w = W.CohereAsrWeights.from_gguf(gguf_path, self.gpu, verbose=verbose)
            self.dtype = "f16"   # types (F16 matrices, F32 norms/alignment) are baked in
            self.weights_path = gguf_path
        else:
            self.w = W.CohereAsrWeights(os.path.join(self.model_dir, "model.safetensors"),
                                        self.gpu, dtype=dtype, verbose=verbose)
            self.dtype = dtype
            self.weights_path = os.path.join(self.model_dir, "model.safetensors")
        if f32acc is None:
            f32acc = (self.dtype == "f16")
        self.f32acc = bool(f32acc)
        load_s = time.perf_counter() - t0
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(os.path.join(self.model_dir, "tokenizer.json"))
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>") or M.EOS_ID
        self.decoder_start_id = self.tokenizer.token_to_id("▁") or M.DECODER_START_ID

        cfg_path = os.path.join(self.model_dir, "processor_config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
        fe = cfg.get("feature_extractor", {})
        self.subsampling_factor = cfg.get("subsampling_factor", 8)
        self.hop_length = fe.get("hop_length", MEL.HOP_LENGTH)
        self.sampling_rate = fe.get("sampling_rate", MEL.SAMPLE_RATE)
        self.word_boundary_window_frames = cfg.get("word_boundary_window_frames", 48)
        self.word_boundary_penalty = cfg.get("word_boundary_penalty", 0.05)
        self.word_boundary_min_duration_frames = cfg.get("word_boundary_min_duration_frames", 6)

        self.alignment_tokenizer = None
        self.aligner = None
        align_tok_path = os.path.join(self.model_dir, "alignment_tokenizer", "tokenizer.json")
        if os.path.exists(align_tok_path):
            self.alignment_tokenizer = Tokenizer.from_file(align_tok_path)
            self.aligner = WordAligner(
                self.tokenizer, self.alignment_tokenizer,
                subsampling_factor=self.subsampling_factor,
                hop_length=self.hop_length, sampling_rate=self.sampling_rate,
                word_boundary_window_frames=self.word_boundary_window_frames,
                word_boundary_penalty=self.word_boundary_penalty,
                word_boundary_min_duration_frames=self.word_boundary_min_duration_frames,
            )

        self.model = M.CohereAsrModel(self.rt, self.gpu, self.w, verbose=verbose,
                                      f32acc=self.f32acc)
        if verbose:
            print(f"[load] {load_s:.2f}s on {self.gpu} ({self.dtype}, "
                  f"{os.path.basename(self.weights_path)}, "
                  f"{'f32acc' if self.f32acc else 'f16acc'})")

    # ------------------------------------------------------------- prompts
    def prompt_ids(self, language=None, transcript_mode="verbatim"):
        if language in (None, "", "auto", "None"):
            lang_tok = "<|unklang|>"
        else:
            if language not in LANGUAGES:
                raise ValueError(f"unsupported language {language!r}; one of {LANGUAGES} or None")
            lang_tok = f"<|{language}|>"
        if transcript_mode not in ("verbatim", "clean"):
            raise ValueError("transcript_mode must be 'verbatim' or 'clean'")
        text = (
            "<|startofcontext|><|startoftranscript|><|pnc|>"
            f"<|{transcript_mode}|>{lang_tok}"
        )
        body = self.tokenizer.encode(text, add_special_tokens=False).ids
        return [self.decoder_start_id] + list(body)

    # -------------------------------------------------------------- transcribe
    def transcribe(self, audio, language=None, transcript_mode="verbatim",
                   max_len=M.MAX_LEN, trace_enc_layers=None, trace_dec=False,
                   features=None, mel_mask=None, use_graph_cache=True,
                   word_timestamps=False):
        """Transcribe a wav path or 16 kHz mono float32 array.

        Audio longer than 30 s is split into <=35 s chunks at quiet points (like
        the original feature extractor) and the per-chunk texts are joined with
        the processor's rules (no separator for zh/ja; language=None picks by CJK
        script ratio).

        With `word_timestamps=True`, also runs the word timestamp (CTC) and word
        boundary heads on the same encoder pass and adds:
          result["words"]     -> [{"text", "timestamp": (start, end)}, ...]
          result["alignment"] -> official processor output dict
                                 {"text", "chunks", "unaligned_words", "alignment_error"}

        Returns dict: text, ids, prompt_ids, chunk_texts, timing (+ `trace` when
        validation tracing was requested).
        """
        if word_timestamps and self.aligner is None:
            raise RuntimeError("alignment_tokenizer missing from model directory; cannot compute word timestamps")
        if features is not None:
            clips = [(np.ascontiguousarray(features, dtype=np.float32),
                      np.asarray(mel_mask, dtype=np.int64))]
            pre_ms = 0.0
        else:
            t0 = time.perf_counter()
            wav = MEL.load_audio(audio)
            chunks = MEL.split_audio_chunks(wav)
            clips = []
            for ch in chunks:
                f, m, _ = MEL.extract_mel(ch)
                clips.append((f, m))
            pre_ms = (time.perf_counter() - t0) * 1000

        prompt = self.prompt_ids(language, transcript_mode)
        texts, chunk_ids = [], []
        chunk_ts_rows, chunk_wb_rows, chunk_masks = [], [], []
        enc_ms = dec_ms = align_ms = 0.0
        steps = 0
        trace = {}
        first_trace_layers = trace_enc_layers

        for ci, (feats, msk) in enumerate(clips):
            t0 = time.perf_counter()
            enc_trace = self.model.encode(
                feats, msk, trace_layers=first_trace_layers if ci == 0 else None,
                alignment=word_timestamps)
            enc_ms += (time.perf_counter() - t0) * 1000
            if enc_trace is not None and ci == 0:
                trace.update(enc_trace)
            if word_timestamps:
                t0 = time.perf_counter()
                al = self.model.alignment_logits(feats, msk)
                align_ms += (time.perf_counter() - t0) * 1000
                chunk_ts_rows.append(al["word_timestamp_logits"])
                chunk_wb_rows.append(al["word_boundary_logits"])
                chunk_masks.append(np.asarray(msk))

            cache = M.KVCache(self.gpu)
            t0 = time.perf_counter()
            seq = list(prompt)
            pos = 0
            last_nid = self.eos_id

            def step(tok, pos_, want_trace=None):
                if use_graph_cache and want_trace is None:
                    nid, _ = self.model.decoder_step_cached(tok, pos_, cache)
                    return nid, None
                return self.model.decoder_step(tok, pos_, cache, trace_layers=want_trace)

            for i, tok in enumerate(prompt):
                want_trace = None
                if trace_dec and ci == 0 and i == len(prompt) - 1:
                    want_trace = ["dec_norm", "logits"] + [f"dec_layer_{L:02d}" for L in range(8)]
                last_nid, tr = step(tok, pos, want_trace)
                pos += 1
                if tr:
                    trace.update(tr)
            if len(seq) < max_len:
                seq.append(last_nid)
                while last_nid != self.eos_id and len(seq) < max_len:
                    last_nid, _ = step(last_nid, pos)
                    pos += 1
                    seq.append(last_nid)
            dec_ms += (time.perf_counter() - t0) * 1000
            steps += pos
            chunk_ids.append(seq)
            texts.append(self.tokenizer.decode(seq, skip_special_tokens=True).strip())

        if len(texts) == 1:
            text = texts[0]
        elif language in _NO_SPACE_LANGS:
            text = _reassemble_chunk_texts(texts, "")
        elif language is None:
            joined = _reassemble_chunk_texts(texts, "")
            text = joined if _is_cjk_text(joined) else _reassemble_chunk_texts(texts, " ")
        else:
            text = _reassemble_chunk_texts(texts, " ")

        res = {
            "text": text,
            "ids": chunk_ids[0] if len(chunk_ids) == 1 else None,
            "chunk_ids": chunk_ids,
            "chunk_texts": texts,
            "n_chunks": len(clips),
            "prompt_ids": prompt,
            "steps": steps,
            "pre_ms": pre_ms,
            "enc_ms": enc_ms,
            "dec_ms": dec_ms,
            "total_ms": pre_ms + enc_ms + dec_ms,
        }
        if word_timestamps:
            t0 = time.perf_counter()
            audio_chunk_index = [(0, ci) for ci in range(len(clips))]
            aligned = self.aligner.align(
                texts, chunk_ts_rows, chunk_wb_rows, chunk_masks,
                language, audio_chunk_index=audio_chunk_index,
            )
            if isinstance(aligned, list):
                aligned = aligned[0]
            align_ms += (time.perf_counter() - t0) * 1000
            res["alignment"] = aligned
            res["words"] = aligned["chunks"]
            res["sentences"] = sentence_segments(
                res["words"], text=res["text"], language=language)
            res["align_ms"] = align_ms
            res["total_ms"] += align_ms
        if trace:
            res["trace"] = trace
        return res

    def align_text(self, audio, text, language=None, features=None, mel_mask=None):
        """Forced alignment: time an existing transcript on the audio.

        Returns the processor-style dict {"text", "chunks", "unaligned_words",
        "alignment_error"} (for long audio, the text is aligned across all chunks).
        """
        if self.aligner is None:
            raise RuntimeError("alignment_tokenizer missing from model directory; cannot align")
        if features is not None:
            clips = [(np.ascontiguousarray(features, dtype=np.float32),
                      np.asarray(mel_mask, dtype=np.int64))]
        else:
            wav = MEL.load_audio(audio)
            clips = []
            for ch in MEL.split_audio_chunks(wav):
                f, m, _ = MEL.extract_mel(ch)
                clips.append((f, m))
        ts_rows, wb_rows, masks = [], [], []
        for feats, msk in clips:
            self.model.encode(feats, msk, alignment=True)
            al = self.model.alignment_logits(feats, msk)
            ts_rows.append(al["word_timestamp_logits"])
            wb_rows.append(al["word_boundary_logits"])
            masks.append(np.asarray(msk))
        if len(clips) == 1:
            return self.aligner.align(text, ts_rows, wb_rows, masks, language)
        idx = [(0, ci) for ci in range(len(clips))]
        out = self.aligner.align([text], ts_rows, wb_rows, masks, language,
                                 audio_chunk_index=idx)
        return out[0] if isinstance(out, list) else out
