"""Word-level timestamp alignment for Cohere Transcribe 2.0.

Port of the original transformers processor's alignment path:
  * `CohereAsrV2Processor.align_word_timestamps` and its helpers
    (`_align_row`, `_align_text_across_chunks`, `_align_labels_across_chunks`,
    `_spectrogram_spans`, `_alignment_targets`, `_time_words`, `_split_words`,
    `_map_to_ctc_labels`, `_place_word_boundaries`, `_audio_outputs`)
  * torchaudio.functional.forced_align (CPU C++ algorithm, ported to numpy)
  * torchaudio.functional.merge_tokens

No torch / torchaudio dependency: logits and masks are passed as numpy arrays
per row:
    ts_rows: list of float32 [T_enc, 14965] word timestamp (CTC) logits
    wb_rows: list of float32 [T_mel, 2] word boundary logits (or None)
    masks:   list of int64 [T_mel] spectrogram attention masks
"""

from __future__ import annotations

import math
import unicodedata
from collections import namedtuple

import numpy as np
from tokenizers import pre_tokenizers

NO_SPACE_LANGS = {"ja", "zh"}

TokenSpan = namedtuple("TokenSpan", ["token", "start", "end", "score"])


# ---------------------------------------------------------------------------
# CTC forced alignment (torchaudio.functional.forced_align port) + merge_tokens
# ---------------------------------------------------------------------------

def forced_align(log_probs: np.ndarray, targets, blank: int):
    """Viterbi CTC alignment identical to torchaudio's CPU forced_align.

    log_probs: float32 [T, C] (log probabilities)
    targets:   1-D sequence of class ids, must not contain `blank`
    Returns (path [T] int64, scores [T] float32 where scores[t] = log_probs[t, path[t]]).
    """
    log_probs = np.ascontiguousarray(log_probs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    T, C = log_probs.shape
    L = int(targets.shape[0])
    if L == 0:
        path = np.full(T, blank, dtype=np.int64)
        return path, log_probs[np.arange(T), blank].copy()
    if np.any(targets == blank):
        raise ValueError("targets must not contain blank")
    if int(targets.max()) >= C:
        raise ValueError("targets values must be less than the CTC dimension")
    S = 2 * L + 1
    R = int(np.sum(targets[1:] == targets[:-1]))
    if T < L + R:
        raise ValueError(
            f"targets length is too long for CTC. Found log_probs length: {T}, targets length: {L}, "
            f"and number of repeats: {R}")

    NEG = np.float32(-np.inf)
    label_of_state = np.empty(S, dtype=np.int64)
    label_of_state[0::2] = blank
    label_of_state[1::2] = targets

    can_skip = np.zeros(S, dtype=bool)
    for i in range(3, S, 2):
        if targets[i // 2] != targets[i // 2 - 1]:
            can_skip[i] = True

    prev = np.full(S, NEG, dtype=np.float32)
    back = np.full((T, S), -1, dtype=np.int8)
    start = 0 if (T - (L + R) > 0) else 1
    end = 1 if S == 1 else 2
    for i in range(start, min(end, S)):
        prev[i] = log_probs[0, label_of_state[i]]

    pad2 = np.full(2, NEG, dtype=np.float32)
    for t in range(1, T):
        if T - t <= L + R:
            if (start % 2 == 1) and (targets[start // 2] != targets[start // 2 + 1]):
                start += 1
            start += 1
        if t <= L + R:
            if end % 2 == 0 and end < 2 * L and (targets[end // 2 - 1] != targets[end // 2]):
                end += 1
            end += 1
        curr = np.full(S, NEG, dtype=np.float32)
        startloop = start
        if start == 0:
            curr[0] = np.float32(prev[0] + log_probs[t, blank])
            back[t, 0] = 0
            startloop = 1
        if startloop < end:
            idx = np.arange(startloop, end)
            prev_pad = np.concatenate([pad2, prev])
            x0 = prev[idx]
            x1 = prev_pad[idx + 1]      # prev[j - 1]
            x2_raw = prev_pad[idx]      # prev[j - 2]
            x2 = np.where(can_skip[idx], x2_raw, NEG).astype(np.float32)
            # torchaudio tie-breaking (strict >, falls back to x0)
            choose2 = (x2 > x1) & (x2 > x0)
            choose1 = (~choose2) & (x1 > x0) & (x1 > x2)
            best = np.where(choose2, x2, np.where(choose1, x1, x0)).astype(np.float32)
            ptr = np.where(choose2, 2, np.where(choose1, 1, 0)).astype(np.int8)
            curr[idx] = best + log_probs[t, label_of_state[idx]]
            back[t, idx] = ptr
        prev = curr

    ltr = (S - 1) if prev[S - 1] > prev[S - 2] else (S - 2)
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = label_of_state[ltr]
        ltr -= int(back[t, ltr])
    scores = log_probs[np.arange(T), path].astype(np.float32)
    return path, scores


def merge_tokens(tokens: np.ndarray, scores: np.ndarray, blank: int = 0):
    """torchaudio.functional.merge_tokens port: constant runs of non-blank tokens."""
    tokens = np.asarray(tokens)
    scores = np.asarray(scores)
    if tokens.ndim != 1 or scores.ndim != 1 or len(tokens) != len(scores):
        raise ValueError("tokens and scores must be 1D and of equal length")
    if len(tokens) == 0:
        return []
    diff = np.diff(tokens, prepend=-1, append=-1)
    changes = np.flatnonzero(diff != 0).tolist()
    spans = []
    for start, end in zip(changes[:-1], changes[1:]):
        token = int(tokens[start])
        if token != blank:
            spans.append(TokenSpan(token=token, start=start, end=end,
                                   score=float(scores[start:end].mean())))
    return spans


# ---------------------------------------------------------------------------
# Word boundary dynamic program (verbatim from the original processor)
# ---------------------------------------------------------------------------

def _place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
):
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[low:high + 1] - penalty * np.abs(
            positions - anchor)
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(positions - gap, previous_start + len(previous_values) - 1) - previous_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append((previous_start, np.where(reachable, previous_best_index[latest], 0)))
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(np.where(values >= previous_best, indices, 0))

    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


# ---------------------------------------------------------------------------
# CJK detection (same ranges as the processor)
# ---------------------------------------------------------------------------

def _is_chinese_or_japanese_char(char: str) -> bool:
    cp = ord(char)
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


def _is_chinese_or_japanese_script(text: str) -> bool:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(ch) for ch in letters) > len(letters)


def _unaligned_words(words, first: int = 0):
    timeable = [word for word, word_labels in words if word_labels]
    return [{"text": word, "index": index} for index, word in enumerate(timeable) if index >= first]


def _rows_by_audio(audio_chunk_index):
    audios = {}
    for row, (sample, chunk) in enumerate(audio_chunk_index):
        audios.setdefault(sample, []).append((chunk if chunk is not None else 0, row))
    return {sample: [row for _, row in sorted(rows)] for sample, rows in sorted(audios.items())}


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m - np.log(e.sum(axis=-1, keepdims=True))).astype(np.float32)


def _log_sigmoid_f32(x: np.ndarray) -> np.ndarray:
    # torch.nn.functional.logsigmoid: min(0, x) - log1p(exp(-|x|))
    x = np.asarray(x, dtype=np.float32)
    return (np.minimum(x, 0.0) - np.log1p(np.exp(-np.abs(x)))).astype(np.float32)


class WordAligner:
    """Port of CohereAsrV2Processor's word timestamp alignment."""

    def __init__(self, tokenizer, alignment_tokenizer,
                 subsampling_factor=8, hop_length=160, sampling_rate=16000,
                 word_boundary_window_frames=48, word_boundary_penalty=0.05,
                 word_boundary_min_duration_frames=6, word_start_token="▁"):
        self.tokenizer = tokenizer
        self.alignment_tokenizer = alignment_tokenizer
        self.subsampling_factor = subsampling_factor
        self.hop_length = hop_length
        self.sampling_rate = sampling_rate
        self.word_boundary_window_frames = word_boundary_window_frames
        self.word_boundary_penalty = word_boundary_penalty
        self.word_boundary_min_duration_frames = word_boundary_min_duration_frames
        self.word_start_token = word_start_token
        self.blank_id = alignment_tokenizer.token_to_id(word_start_token)
        if self.blank_id is None:
            raise ValueError(f"alignment tokenizer has no {word_start_token!r} token")
        self._splitter = pre_tokenizers.Metaspace(
            replacement=word_start_token, prepend_scheme="never", split=True)

    # ------------------------------------------------------------- word split
    def _token_to_string(self, token: str) -> str:
        dec = self.tokenizer.decoder
        return dec.decode([token]) if dec is not None else token

    def split_words(self, text: str, no_space: bool) -> list[str]:
        if no_space:
            tokens = self.tokenizer.encode(text, add_special_tokens=False).tokens
            return [self._token_to_string(t) for t in tokens]
        norm = self.tokenizer.normalizer
        normalized = norm.normalize_str(text) if norm is not None else text
        pieces = [w for w, _ in self._splitter.pre_tokenize_str(normalized)]
        return [self._token_to_string(p) for p in pieces]

    def map_to_ctc_labels(self, text: str, no_space: bool):
        words = []
        for word in self.split_words(text, no_space):
            ids = self.alignment_tokenizer.encode(
                unicodedata.normalize("NFKC", word).casefold(), add_special_tokens=False).ids
            words.append((word, [label for label in ids if label != self.blank_id]))
        return words

    def alignment_targets(self, text: str, language):
        no_space = language in NO_SPACE_LANGS or (
            language is None and _is_chinese_or_japanese_script(text))
        words = self.map_to_ctc_labels(text, no_space)
        labels = [label for _, word_labels in words for label in word_labels]
        repeats = sum(label == next_label for label, next_label in zip(labels, labels[1:]))
        return words, labels, repeats

    # ---------------------------------------------------------------- alignment
    def _align_row(self, text, language, row, ts_rows, wb_rows, masks):
        blank_id = self.blank_id
        num_frames = -(-int(np.asarray(masks[row]).sum()) // self.subsampling_factor)
        words, labels, repeats = self.alignment_targets(text, language)
        if not labels:
            return [], [], None
        split = next((parts for parts in (1, 2) if num_frames * parts >= len(labels) + repeats), None)
        if split is None:
            error = (
                f"{num_frames} frames are too few for {len(labels)} CTC labels with {repeats} adjacent repeats, even "
                "with each frame split in two.")
            return [], _unaligned_words(words), error
        log_probs = _log_softmax(np.asarray(ts_rows[row])[:num_frames])
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)
        frame_labels, frame_scores = forced_align(log_probs, labels, blank_id)
        step = self.subsampling_factor // split
        label_spans = [(sp.start * step, sp.end * step)
                       for sp in merge_tokens(frame_labels, frame_scores, blank_id)]
        timed, error = self._time_words(words, label_spans, [row], ts_rows, wb_rows, masks)
        return timed, [], error

    def _time_words(self, words, label_spans, rows, ts_rows, wb_rows, masks):
        hop_duration = self.hop_length / self.sampling_rate
        lengths = [int(np.asarray(masks[r]).sum()) for r in rows]
        label_spans = iter(label_spans)
        word_spans = []
        for word, word_labels in words:
            spans = [next(label_spans) for _ in word_labels]
            if spans:
                word_spans.append((word, spans[0][0], spans[-1][1]))
        ctc_timed = [
            (word, start * hop_duration, min(end, sum(lengths)) * hop_duration)
            for word, start, end in word_spans
        ]
        if wb_rows is None:
            return ctc_timed, None
        scores = np.concatenate(
            [np.asarray(wb_rows[r])[:length] for r, length in zip(rows, lengths)], axis=0)
        scores = _log_sigmoid_f32(scores).astype(np.float64)
        scores = np.concatenate([scores, scores[-1:]], axis=0)
        boundaries = _place_word_boundaries(
            scores[:, 0], scores[:, 1],
            [(start, end) for _, start, end in word_spans],
            window=self.word_boundary_window_frames,
            penalty=self.word_boundary_penalty,
            min_duration=self.word_boundary_min_duration_frames,
        )
        if boundaries is None:
            return ctc_timed, (
                f"Infeasible word boundary placement: {len(word_spans)} words in {sum(lengths)} spectrogram frames "
                f"with `word_boundary_min_duration_frames={self.word_boundary_min_duration_frames}` and "
                f"`word_boundary_window_frames={self.word_boundary_window_frames}`; the words keep the word "
                "timestamp head's times."
            )
        timed = [
            (word, start * hop_duration, end * hop_duration)
            for (word, _, _), (start, end) in zip(word_spans, boundaries)
        ]
        return timed, None

    def _spectrogram_spans(self, spans, lengths, num_frames):
        chunk_starts = np.cumsum([0] + lengths)
        frame_starts = np.concatenate(
            [start + self.subsampling_factor * np.arange(count)
             for start, count in zip(chunk_starts, num_frames)]
        ).tolist()
        chunk_ends = np.repeat(chunk_starts[1:], num_frames).tolist()
        return [
            (frame_starts[start], min(frame_starts[end - 1] + self.subsampling_factor, chunk_ends[end - 1]))
            for start, end in spans
        ]

    def _align_labels_across_chunks(self, labels, rows, num_frames, ts_rows):
        blank_id = self.blank_id
        spans, window_log_probs, first_chunk, first_label = [], [], 0, 0
        for cut in range(1, len(rows) + 1):
            if first_label == len(labels):
                break
            chunks = range(first_chunk, min(cut + 2, len(rows)))
            reaches_end = chunks.stop == len(rows)
            end_label = len(labels) if reaches_end else first_label + sum(num_frames[c] for c in chunks)
            for c in list(chunks)[len(window_log_probs):]:
                window_log_probs.append(
                    _log_softmax(np.asarray(ts_rows[rows[c]])[:num_frames[c]]))
            piece_labels = labels[first_label:end_label]
            piece_repeats = sum(label == next_label
                                for label, next_label in zip(piece_labels, piece_labels[1:]))
            classes, targets = np.unique(np.asarray(piece_labels + [blank_id], dtype=np.int64),
                                         return_inverse=True)
            blank_local = int(np.where(classes == blank_id)[0][0])
            log_probs = np.concatenate(
                [chunk_log_probs[:, classes] for chunk_log_probs in window_log_probs], axis=0)
            if not reaches_end or len(log_probs) < len(piece_labels) + piece_repeats:
                free_frames = np.zeros((len(piece_labels) + piece_repeats, len(classes)), dtype=np.float32)
                log_probs = np.concatenate([log_probs, free_frames], axis=0)
            frame_labels_local, frame_scores = forced_align(
                log_probs, targets[:-1], blank_local)
            frame_labels = classes[frame_labels_local]
            end = sum(num_frames[first_chunk:cut])
            if cut < len(rows) and not (frame_labels[end - 1] == frame_labels[end] == blank_id):
                continue
            offset = sum(num_frames[:first_chunk])
            kept = merge_tokens(frame_labels[:end], frame_scores[:end], blank_id)
            spans += [(sp.start + offset, sp.end + offset) for sp in kept]
            window_log_probs = window_log_probs[cut - first_chunk:]
            first_chunk, first_label = cut, first_label + len(kept)
        return spans

    def _align_text_across_chunks(self, text, language, rows, ts_rows, wb_rows, masks):
        if len(rows) == 1:
            return self._align_row(text, language, rows[0], ts_rows, wb_rows, masks)
        lengths = [int(np.asarray(masks[r]).sum()) for r in rows]
        num_frames = [-(-length // self.subsampling_factor) for length in lengths]
        words, labels, _ = self.alignment_targets(text, language)
        spans = self._align_labels_across_chunks(labels, rows, num_frames, ts_rows)
        kept_words, kept_labels = [], 0
        for word, word_labels in words:
            if kept_labels + len(word_labels) > len(spans):
                break
            kept_words.append((word, word_labels))
            kept_labels += len(word_labels)
        unaligned = _unaligned_words(words, first=sum(1 for _, wl in kept_words if wl))
        label_spans = self._spectrogram_spans(spans[:kept_labels], lengths, num_frames)
        timed, error = self._time_words(kept_words, label_spans, rows, ts_rows, wb_rows, masks)
        if unaligned:
            leftover = (f"The last {len(unaligned)} words of the text could not be aligned; "
                        "it may not match the audio.")
            error = leftover if error is None else f"{leftover} {error}"
        return timed, unaligned, error

    def _audio_outputs(self, transcriptions, languages, aligned, masks, audio_chunk_index):
        if audio_chunk_index is None:
            audio_chunk_index = [(row, None) for row in range(len(aligned))]
        hop_duration = self.hop_length / self.sampling_rate
        durations = [(int(np.asarray(m).sum()) * hop_duration) for m in masks]
        outputs = []
        for rows in _rows_by_audio(audio_chunk_index).values():
            chunks, unaligned, errors, offset = [], [], [], 0.0
            for row in rows:
                timed, row_unaligned, error = aligned[row]
                position = len(chunks) + len(unaligned)
                chunks += [
                    {"text": word, "timestamp": (round(offset + start, 2), round(offset + end, 2))}
                    for word, start, end in timed
                ]
                unaligned += [{"text": word["text"], "index": position + word["index"]}
                              for word in row_unaligned]
                if error is not None:
                    errors.append(error)
                offset += durations[row]
            texts = [transcriptions[row].strip() for row in rows if transcriptions[row].strip()]
            language = languages[rows[0]]
            no_space = language in NO_SPACE_LANGS or (
                language is None and _is_chinese_or_japanese_script("".join(texts))
            )
            outputs.append({
                "text": ("" if no_space else " ").join(texts),
                "chunks": chunks,
                "unaligned_words": unaligned,
                "alignment_error": " ".join(errors) or None,
            })
        return outputs

    def align(self, transcriptions, ts_rows, wb_rows, masks, language,
              audio_chunk_index=None):
        """Port of CohereAsrV2Processor.align_word_timestamps.

        transcriptions: str or list[str] (one per row, or one per audio with audio_chunk_index)
        ts_rows: list of [T_enc, 14965] numpy logits
        wb_rows: list of [T_mel, 2] numpy logits, or None
        masks:   list of [T_mel] 0/1 masks
        Returns dict (single str) or list[dict], same shape as the original.
        """
        is_single = isinstance(transcriptions, str)
        transcriptions = [transcriptions] if is_single else list(transcriptions)
        languages = language if isinstance(language, list) else [language] * len(transcriptions)
        text_per_audio = audio_chunk_index is not None and len(transcriptions) != len(masks)
        num_rows = len(ts_rows)
        if text_per_audio:
            audios = _rows_by_audio(audio_chunk_index)
            num_texts = len(audios)
        else:
            num_texts = num_rows
        if not (len(transcriptions) == len(languages) == num_texts):
            raise ValueError(
                f"Got {len(transcriptions)} transcriptions and {len(languages)} languages for {num_rows} rows of "
                "logits: pass one text per row (per chunk of long audio), or with `audio_chunk_index` one per "
                "audio.")

        if text_per_audio:
            audios = _rows_by_audio(audio_chunk_index)
            aligned = [
                self._align_text_across_chunks(text, tlang, audios[sample], ts_rows, wb_rows, masks)
                for sample, text, tlang in zip(sorted(audios), transcriptions, languages)
            ]
            audio_chunk_index = None
        else:
            aligned = [
                self._align_row(text, rlang, row, ts_rows, wb_rows, masks)
                for row, (text, rlang) in enumerate(zip(transcriptions, languages))
            ]
        outputs = self._audio_outputs(transcriptions, languages, aligned, masks, audio_chunk_index)
        return outputs[0] if is_single else outputs
