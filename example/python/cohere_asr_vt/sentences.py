"""Sentence-level timestamps built from Cohere Transcribe 2.0 word timestamps.

The alignment heads return timed words/tokens for the transcript, but (for
Chinese/Japanese especially) punctuation-only tokens are dropped and some
characters can be missing from the timed token stream. This module maps the
timed words back onto the full transcript text (sequential substring match) so
the sentence text is recovered verbatim, then groups words into sentences:

  * hard break at sentence-ending punctuation (`。！？!?` and Western `.`)
  * break at long pauses (`long_pause`, default 1.5 s)
  * break at medium pauses (`pause_threshold`, default 0.8 s) once the current
    sentence has at least `min_chars_for_pause` non-space characters
  * split over-long sentences by `max_duration` / `max_chars`, preferring
    internal weak punctuation (`、，,;；:：…`) or the largest pause

API:
    from cohere_asr_vt.sentences import sentence_segments, to_srt

    r = asr.transcribe(audio, language="ja", word_timestamps=True)
    segs = sentence_segments(r["words"], text=r["text"], language="ja")
    # [{"text": "...", "start": 9.76, "end": 11.92,
    #   "word_start": 0, "word_end": 6}, ...]
    print(to_srt(segs))
"""

from __future__ import annotations

import unicodedata

_STRONG = set("。！？!?‼⁉．")
_DOT = "."
_WEAK = set("、，,;；:：…‥")
_CLOSERS = set("」』）】》〉”’\"')]}］")
_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "no", "e.g", "i.e"}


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


_CJK_BAD_END_CHARS = set("はがをにでともてばへのや")
_JA_BAD_END_SUFFIXES = ("けど", "けれど", "から", "ので", "のに", "たら", "れば", "なら")
_ZH_BAD_END_SUFFIXES = (
    "这个", "那个", "一个", "这些", "那些", "一些", "或者", "还是", "但是", "然后",
    "而且", "因为", "所以", "如果", "虽然", "就是", "只是", "不过", "以及", "还有",
    "关于", "对于", "通过", "把", "被", "给", "跟", "和", "与", "对", "向", "从",
    "到", "为", "在", "的", "地", "得", "着",
)
_CJK_BAD_END_SUFFIXES = _JA_BAD_END_SUFFIXES + _ZH_BAD_END_SUFFIXES
_EN_BAD_END_WORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "and", "or",
    "but", "nor", "so", "yet", "that", "which", "who", "whom", "whose", "when",
    "while", "if", "because", "as", "than", "then", "is", "are", "was", "were",
    "be", "been", "being", "am", "do", "does", "did", "have", "has", "had",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "not", "no", "my", "your", "his", "her", "its", "our", "their", "this",
    "these", "those", "he", "she", "it", "we", "they", "i", "you", "from", "by",
    "about", "into", "over", "after", "before", "between", "under",
}


def _next_is_continuation(next_text: str, no_space: bool) -> bool:
    """True when the next timed token continues the current Japanese clause."""
    if not no_space:
        return False
    return next_text.startswith(_JA_BAD_END_SUFFIXES) or next_text.startswith(
        ("と", "って", "という", "こと", "は", "が", "を", "に", "で", "て", "も", "の", "へ", "ば", "や", "な"))


def _is_bad_split_ending(segment_text: str, no_space: bool) -> bool:
    """True when a pause right after this text falls inside a phrase/clause."""
    s = segment_text.rstrip()
    if not s:
        return True
    # strip trailing punctuation / closing quotes
    while s and (s[-1] in _STRONG or s[-1] in _WEAK or s[-1] in _CLOSERS or s[-1].isspace()):
        s = s[:-1]
    if not s:
        return True
    if no_space:
        return s[-1] in _CJK_BAD_END_CHARS or s.endswith(_CJK_BAD_END_SUFFIXES)
    last = s.rsplit(None, 1)[-1].strip("\"'([{").lower()
    return last in _EN_BAD_END_WORDS


def _char_len(text: str) -> int:
    return len("".join(text.split()))


def _map_word_spans(words, text):
    """Sequential substring match of timed words onto the full transcript text.

    Returns list of (start_char, end_char) or None when a word can't be found.
    """
    spans = []
    cur = 0
    for w in words:
        wt = w["text"]
        if not wt:
            spans.append(None)
            continue
        idx = text.find(wt, cur)
        if idx < 0:
            spans.append(None)
            continue
        spans.append((idx, idx + len(wt)))
        cur = idx + len(wt)
    return spans


def _strong_positions(region: str, abs_start: int, full_text: str, word_end_abs: int):
    """Absolute char indices of valid sentence-ending punctuation in region.

    A `.` inside digits / a known abbreviation is ignored; a punctuation mark
    inside a word followed by more word characters is ignored (not a boundary).
    """
    out = []
    n = len(region)
    for rel, ch in enumerate(region):
        abs_i = abs_start + rel
        is_strong = False
        if ch in _STRONG:
            is_strong = True
        elif ch == _DOT:
            prevc = full_text[abs_i - 1] if abs_i > 0 else ""
            nextc = full_text[abs_i + 1] if abs_i + 1 < len(full_text) else ""
            if not (prevc.isdigit() and nextc.isdigit()):
                # token before the dot against common abbreviations
                head = full_text[:abs_i].rstrip()
                tok = head.rsplit(None, 1)[-1].lower() if head else ""
                if tok not in _ABBREV:
                    is_strong = True
        if not is_strong:
            continue
        if abs_i < word_end_abs:
            # inside the timed word: only accept if the remainder of this word
            # is punctuation/closers (e.g. "What?!", "Lord.")
            rest = full_text[abs_i + 1:word_end_abs]
            if any(not (c in _STRONG or c in _WEAK or c in _CLOSERS or c.isspace())
                   for c in rest):
                continue
        out.append(abs_i)
    return out


def _extend_punct(full_text: str, pos_after: int, chars) -> int:
    """Extend a cut position over a run of punctuation/closing-quote chars."""
    i = pos_after
    n = len(full_text)
    while i < n and full_text[i] in chars:
        i += 1
    return i


def _boundary_meta(words, spans, text, no_space: bool):
    """Per-boundary metadata for boundaries after word i (i = 0 .. n-2)."""
    n = len(words)
    metas = []
    for i in range(n - 1):
        s_i, e_i = spans[i]
        s_next = spans[i + 1][0]
        region_end = s_next
        region = text[s_i:region_end]
        strong_pos = _strong_positions(region, s_i, text, e_i)
        strong_cut = None
        if strong_pos:
            p = max(strong_pos)
            strong_cut = _extend_punct(text, p + 1, _STRONG | _WEAK | _CLOSERS)
            # do not cut into the next word
            strong_cut = min(strong_cut, s_next)
            if strong_cut <= e_i and p < e_i:
                strong_cut = max(strong_cut, e_i)
        tail = text[e_i:s_next]
        # weak punctuation at/after word end (or embedded at end of word text)
        weak = any(c in _WEAK for c in text[s_i:region_end])
        # cut for a soft break after this word: include trailing weak punctuation
        # (possibly after alignment-dropped characters, as in "碳氮键," before 然后)
        tail = text[e_i:s_next]
        last_weak = -1
        for k, ch in enumerate(tail):
            if ch in _WEAK:
                last_weak = k
        p_cut = (e_i + last_weak + 1) if last_weak >= 0 else e_i
        while p_cut < s_next and text[p_cut] in (_WEAK | _CLOSERS):
            p_cut += 1
        weak_cut = p_cut
        t_end = float(words[i]["timestamp"][1])
        t_next = float(words[i + 1]["timestamp"][0])
        gap = max(0.0, t_next - t_end)
        metas.append({
            "strong": strong_cut is not None,
            "strong_cut": strong_cut,
            "weak": weak,
            "weak_cut": weak_cut,
            "soft_cut": p_cut,
            "gap": gap,
        })
    return metas


def _choose_split(a, b, words, metas, text, cut_of_end):
    """Pick a split boundary j in [a, b-1] for an over-long raw segment."""
    mid = (a + b) / 2.0
    start_ch = cut_of_end(a - 1) if a > 0 else 0
    end_ch = cut_of_end(b)
    best_j, best_score = a, -1e18
    for j in range(a, b):
        m = metas[j]
        cut_j = cut_of_end(j)
        left_n = _char_len(text[start_ch:cut_j])
        right_n = _char_len(text[cut_j:end_ch])
        score = (1000.0 if m["weak"] else 0.0) + m["gap"] * 10.0 - abs(j - mid) * 0.05
        if left_n < 3 or right_n < 3:
            score -= 400.0
        if score > best_score:
            best_score = score
            best_j = j
    return best_j


def sentence_segments(words, text=None, language=None, *,
                      max_duration=12.0, max_chars=60,
                      pause_threshold=0.8, long_pause=1.5,
                      min_chars_for_pause=6):
    """Group timed words into sentence-level segments.

    Args:
        words: list of {"text": str, "timestamp": (start, end)} (from
               `CohereAsr.transcribe(..., word_timestamps=True)["words"]`).
        text:  full transcript (with punctuation). If omitted, reconstructed by
               joining word texts.
        language: language code or None (CJK script detection for no-space join).
        max_duration / max_chars: split long raw sentences at weak punctuation or
               the largest internal pause.
        pause_threshold: medium pause (seconds) that ends a sentence once the
               current sentence has `min_chars_for_pause` non-space chars.
        long_pause: pause (seconds) that always ends a sentence.
        min_chars_for_pause: minimum non-space chars before a medium pause splits.

    Returns list of {"text", "start", "end", "word_start", "word_end"}.
    """
    words = [w for w in words if w.get("text")]
    n = len(words)
    if n == 0:
        return []

    if language in ("ja", "zh"):
        no_space = True
    elif language is None:
        probe = text if text is not None else "".join(w["text"] for w in words)
        no_space = _is_cjk_text(probe)
    else:
        no_space = False
    if text is None:
        text = ("" if no_space else " ").join(w["text"] for w in words)
    spans = _map_word_spans(words, text)
    if any(sp is None for sp in spans):
        # fallback: reconstruct text from words so spans are always valid
        text = ("" if no_space else " ").join(w["text"] for w in words)
        spans = []
        cur = 0
        for w in words:
            spans.append((cur, cur + len(w["text"])))
            cur += len(w["text"]) + (0 if no_space else 1)

    metas = _boundary_meta(words, spans, text, no_space)

    def cut_for_end(b):
        """Char index ending a segment at word b (exclusive), restoring punctuation."""
        if b >= n - 1:
            return len(text)
        m = metas[b]
        if m["strong"]:
            return m["strong_cut"]
        if m["weak"]:
            return m["weak_cut"]
        return m["soft_cut"]

    # ---- phase 1: raw segmentation by strong punctuation / pauses
    raw_break = {}  # boundary word index -> "strong"|"pause"
    seg_start_word = 0
    for i in range(n - 1):
        m = metas[i]
        if m["strong"]:
            raw_break[i] = "strong"
            seg_start_word = i + 1
            continue
        gap = m["gap"]
        break_now = False
        if gap >= long_pause:
            break_now = True
        elif gap >= pause_threshold:
            prev_cut = cut_for_end(seg_start_word - 1) if seg_start_word > 0 else 0
            cur_text = text[prev_cut:m["soft_cut"]].strip()
            if (_char_len(cur_text) >= min_chars_for_pause
                    and not _is_bad_split_ending(cur_text, no_space)
                    and not _next_is_continuation(words[i + 1]["text"], no_space)):
                break_now = True
        if break_now:
            raw_break[i] = "pause"
            seg_start_word = i + 1

    raw_ranges = []
    a = 0
    for i in sorted(raw_break):
        raw_ranges.append((a, i))
        a = i + 1
    raw_ranges.append((a, n - 1))

    # ---- phase 2: split over-long raw segments
    final_ranges = []
    for (a, b) in raw_ranges:
        stack = [(a, b)]
        while stack:
            a2, b2 = stack.pop()
            if a2 >= b2:
                final_ranges.append((a2, b2))
                continue
            start_ch = cut_for_end(a2 - 1) if a2 > 0 else 0
            end_ch = cut_for_end(b2)
            dur = float(words[b2]["timestamp"][1]) - float(words[a2]["timestamp"][0])
            clen = _char_len(text[start_ch:end_ch])
            if dur > max_duration or clen > max_chars:
                j = _choose_split(a2, b2, words, metas, text, cut_for_end)
                stack.append((j + 1, b2))
                stack.append((a2, j))
            else:
                final_ranges.append((a2, b2))

    # ---- build outputs (char ranges cover the transcript text once)
    out = []
    for (a, b) in final_ranges:
        ch_start = cut_for_end(a - 1) if a > 0 else 0
        ch_end = cut_for_end(b)
        seg_text = text[ch_start:ch_end].strip()
        t0 = float(words[a]["timestamp"][0])
        t1 = float(words[b]["timestamp"][1])
        if not seg_text:
            continue
        out.append({
            "text": seg_text,
            "start": round(t0, 2),
            "end": round(t1, 2),
            "word_start": a,
            "word_end": b,
        })
    return out


def _srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments, time_offset: float = 0.0) -> str:
    """Render sentence segments as an SRT string."""
    lines = []
    for i, seg in enumerate(segments, 1):
        s = seg["start"] + time_offset
        e = seg["end"] + time_offset
        lines.append(str(i))
        lines.append(f"{_srt_time(s)} --> {_srt_time(e)}")
        lines.append(seg["text"])
        lines.append("")
    return "\n".join(lines)
