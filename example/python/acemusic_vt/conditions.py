"""Text conditions handed from the language model to the DiT.

Ported from ``acemusic/lm/conditions.py``.
"""
import math
import re
from dataclasses import dataclass

MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
CAPTION_PROMPT = """# Instruction
{}

# Caption
{}

# Metas
{}<|endoftext|>
"""
LYRIC_PROMPT = """# Languages
{}

# Lyric
{}<|endoftext|>
"""

TRAINING_LANGUAGES = (
    "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi",
    "sv", "vi", "ar", "he", "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr",
    "da", "ca", "ro", "ms", "fa", "sr", "pa", "bn", "af", "ta", "az", "sk", "sw", "zu",
    "lv", "te", "bg", "lt", "kk", "is", "ur", "la",
)
_identifier = None


def dit_language(planned, lyrics):
    """The DiT's language line: one language code, "zxx" for an instrumental."""
    global _identifier
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    if _identifier is None:
        try:
            from py3langid.langid import MODEL_FILE, LanguageIdentifier

            _identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
            _identifier.set_languages(list(TRAINING_LANGUAGES))
        except Exception:
            _identifier = False
    if _identifier:
        return _identifier.classify(words)[0]
    return "en"


def _meta_text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


@dataclass(frozen=True)
class Condition:
    caption: str
    lyrics: str
    duration_seconds: float
    bpm: object = None
    timesignature: object = None
    keyscale: object = None
    vocal_language: object = None
    caption_source: str = "cot"


def format_condition(condition):
    """Return the (prompt_text, lyric_text) pair the DiT's two text encoders read."""
    timesignature = _meta_text(condition.timesignature)
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    metadata = (
        f"- bpm: {_meta_text(condition.bpm)}\n"
        f"- timesignature: {timesignature}\n"
        f"- keyscale: {_meta_text(condition.keyscale)}\n"
        f"- duration: {math.ceil(condition.duration_seconds)} seconds\n"
    )
    prompt_text = CAPTION_PROMPT.format(MUSIC_TOKEN_TASK_INSTRUCTION, condition.caption, metadata)
    lyric_text = LYRIC_PROMPT.format(dit_language(condition.vocal_language, condition.lyrics), condition.lyrics)
    return prompt_text, lyric_text
