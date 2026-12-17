"""Prompt format, plan (CoT) parsing and music-token handoff of the language model.

Ported from ``acemusic/lm/contract.py`` (the reference's byte-stable prompt format).
"""
import math
import re

import yaml

SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
MUSIC_TOKEN_RATE_HZ = 25
MUSIC_TOKEN_VOCAB = 32_768
UNCONDITIONAL_USER_PROMPT = "NO USER INPUT"
MIN_AUTOMATIC_DURATION_SECONDS = 30
MAX_DURATION_SECONDS = 600
MAX_CODE_NEW_TOKENS = MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ
DEFAULT_MAX_CODE_NEW_TOKENS = MAX_CODE_NEW_TOKENS
COT_RETRY_SEED_STRIDE = 1_000_003

_BIDI_AND_BOM_STRIP = "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"


def usable_caption(value):
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


def _strip_line_marks(line):
    return line.strip().strip(_BIDI_AND_BOM_STRIP).strip()


def is_instrumental_lyric(value):
    text = str(value or "")
    if not _strip_line_marks(text):
        return True
    for line in text.splitlines():
        stripped = _strip_line_marks(line)
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption, lyrics, *, strict=False):
    caption = caption.lstrip("\ufeff").strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized_lyrics = lyrics.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    normalized_lyrics = "\n".join(line.strip() for line in normalized_lyrics.splitlines())
    if is_instrumental_lyric(normalized_lyrics):
        normalized_lyrics = "[Instrumental]"
    prompt = f"# Caption\n{caption}\n\n# Lyric\n{normalized_lyrics}\n"
    if strict and len(prompt) > 4096:
        raise ValueError("The description and lyrics must fit 4096 characters with their headings")
    return prompt[:4096]


def plan_language_text(language):
    return yaml.safe_dump({"language": language}, allow_unicode=True).removeprefix("language: ").rstrip("\n")


def build_chat_prompt(user_prompt, *, system_prompt=SYSTEM_PROMPT):
    return (
        f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def validate_music_tokenizer(tokenizer):
    first = tokenizer.token_to_id("<|00000|>")
    last = tokenizer.token_to_id("<|32767|>")
    if first is None or last is None:
        raise ValueError(
            f"checkpoint tokenizer does not expose the complete music-token range: first={first} last={last}"
        )
    first, last = int(first), int(last)
    if last - first + 1 != MUSIC_TOKEN_VOCAB:
        raise ValueError(f"music-token range is not 32768 contiguous IDs: first={first} last={last}")
    for raw in (0, 1, 17, 1024, 32767):
        token_id = tokenizer.token_to_id(f"<|{raw:05d}|>")
        if token_id != first + raw:
            raise ValueError(f"music token <|{raw:05d}|> is not contiguous: id={token_id}")
    return first, last


def stop_token_ids(tokenizer):
    values = (tokenizer.eos_token_id, tokenizer.token_to_id("<|im_end|>"))
    return frozenset(int(v) for v in values if v is not None and int(v) >= 0)


def cot_stop_token_ids(tokenizer):
    marker_ids = tokenizer.encode("</think>")
    marker_id = tokenizer.token_to_id("</think>")
    if len(marker_ids) != 1 or marker_id is None or marker_ids[0] != int(marker_id):
        raise ValueError(
            "checkpoint tokenizer must encode </think> as one exact special token: "
            f"encoded={marker_ids} converted={marker_id}"
        )
    return stop_token_ids(tokenizer) | {int(marker_id)}


def extract_cot(text):
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text):
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"CoT YAML must be a mapping, got {type(parsed).__name__}")
    result = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        if key == "timesignature":
            value = str(value)
        result[key] = value
    return result


def code_generation_budget(duration_seconds, *, configured_max=MAX_CODE_NEW_TOKENS):
    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"duration_seconds must be finite and in (0, {MAX_DURATION_SECONDS}]")
    budget = math.floor(duration_seconds * MUSIC_TOKEN_RATE_HZ)
    if budget < 2:
        raise ValueError("duration_seconds must allow at least one music-token pair")
    if budget > configured_max:
        raise ValueError(f"duration requires {budget} tokens, exceeds configured_max={configured_max}")
    return budget


def inferred_duration_seconds(cot_metadata, *, units_per_second=1):
    if units_per_second not in (1, 2):
        raise ValueError("cot_duration_units_per_second must be 1 or 2")
    value = cot_metadata.get("duration")
    if isinstance(value, bool):
        raise TypeError("CoT duration must be a finite number")
    try:
        duration = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("CoT duration must be a finite number") from error
    if not math.isfinite(duration):
        raise ValueError("CoT duration must be a finite number")
    return duration // 2 if units_per_second == 2 else duration


def automatic_code_generation_budget(cot_metadata, *, units_per_second=1, configured_max=DEFAULT_MAX_CODE_NEW_TOKENS):
    duration = inferred_duration_seconds(cot_metadata, units_per_second=units_per_second)
    ceiling = min(MAX_DURATION_SECONDS, configured_max / MUSIC_TOKEN_RATE_HZ)
    resolved = max(MIN_AUTOMATIC_DURATION_SECONDS, min(duration, ceiling))
    return code_generation_budget(ceiling, configured_max=configured_max), resolved


def raw_music_tokens_from_ids(token_ids, *, music_token_id_offset, music_token_id_max):
    return [
        token_id - music_token_id_offset
        for token_id in token_ids
        if music_token_id_offset <= token_id <= music_token_id_max
    ]


PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")


def given_plan_prefix(text, given):
    """Where the plan written so far departs from the given field values (see reference)."""
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


def replace_cot_field(cot_text, key, value):
    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    body = cot_text[start:end]
    try:
        node = yaml.compose(body)
    except yaml.YAMLError as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("CoT YAML must be a mapping")
    matches = [(k, v) for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"CoT YAML has duplicate {key} fields")
    if matches:
        name, field = matches[0]
        begin, finish = start + name.start_mark.index, start + field.end_mark.index
        line_break = "\n" if cot_text[begin:finish].endswith("\n") else ""
        return cot_text[:begin] + f"{key}: {value}{line_break}" + cot_text[finish:]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def replace_cot_caption(cot_text, caption):
    dumped = yaml.safe_dump({"caption": caption}, allow_unicode=True, sort_keys=False)
    return replace_cot_field(cot_text, "caption", dumped[len("caption: "):].rstrip("\n"))


def replace_cot_duration(cot_text, duration_seconds, *, units_per_second=1):
    if units_per_second not in (1, 2):
        raise ValueError("cot_duration_units_per_second must be 1 or 2")
    code_generation_budget(duration_seconds)
    return replace_cot_field(cot_text, "duration", format(duration_seconds * units_per_second, ".15g"))


def score_metas(abc):
    """Key, metre and tempo of an ABC score, written the way the plan writes them."""
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def cot_retry_seed(actual_seed, retry_index):
    if retry_index < 0:
        raise ValueError(f"retry_index must be non-negative, got {retry_index}")
    return actual_seed + retry_index * COT_RETRY_SEED_STRIDE
