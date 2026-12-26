"""Zero-transformers tokenizer & prompt/task contract for Ming-3.0-tts-tiny.

Matches ``ming_tiny/prompt_contract.py`` and ``ming_tiny/task_protocol.py`` token-for-token
for all 10 tasks: ``seed``, ``multilingual``, ``paralinguistic``, ``podcast``, ``basic``,
``emotion``, ``dialect``, ``voice_design``, ``ip``, and ``freeform``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import List, Mapping, Optional, Sequence, Tuple

from tokenizers import Tokenizer


BASE_DESCRIPTION_PREFIX = (
    "<role>HUMAN</role>"
    "Please generate speech based on the following description.\n"
)
BASE_TEXT_PREFIX = "\n Text input:\n"
BASE_TEXT_PREFIX_NO_RML = " Text input:\n"
BASE_ASSISTANT_PREFIX = "<role>ASSISTANT</role>"

_CHINESE_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_INLINE_CTRL_RE = re.compile(r"\[[^\]\n]{1,128}\]|\([A-Za-z][A-Za-z _-]{0,127}\)")
_SPK_LABEL_RE = re.compile(r"(?im)^\s*speaker[_ ]?\d+\s*[:\uff1a]\s*")
_PODCAST_LINE_RE = re.compile(r"^\s*speaker_(\d+)\s*:")

TARGET_LANGUAGE_NAMES = {
    "arabic": "Arabic", "ar": "Arabic",
    "canton": "Canton", "cantonese": "Canton", "zh-hk": "Canton",
    "chinese": "Chinese", "zh": "Chinese", "zh-cn": "Chinese",
    "czech": "Czech", "cs": "Czech",
    "dutch": "Dutch", "nl": "Dutch",
    "english": "English", "en": "English",
    "finnish": "Finnish", "fi": "Finnish",
    "french": "French", "fr": "French",
    "german": "German", "de": "German",
    "greek": "Greek", "el": "Greek",
    "hindi": "Hindi", "hi": "Hindi",
    "indonesian": "Indonesian", "id": "Indonesian",
    "italian": "Italian", "it": "Italian",
    "japanese": "Japanese", "ja": "Japanese",
    "korean": "Korean", "ko": "Korean",
    "polish": "Polish", "pl": "Polish",
    "portuguese": "Portuguese", "pt": "Portuguese",
    "romanian": "Romanian", "ro": "Romanian",
    "russian": "Russian", "ru": "Russian",
    "spanish": "Spanish", "es": "Spanish",
    "thai": "Thai", "th": "Thai",
    "turkish": "Turkish", "tr": "Turkish",
    "ukrainian": "Ukrainian", "uk": "Ukrainian",
    "vietnamese": "Vietnamese", "vi": "Vietnamese",
}

DIALECT_ALIASES = {
    "cantonese": "广粤话", "canton": "广粤话", "粤语": "广粤话", "广州话": "广粤话",
    "sichuan": "川渝话", "sichuanese": "川渝话", "chuanyu": "川渝话", "四川话": "川渝话", "重庆话": "川渝话",
}
EMOTION_ALIASES = {
    "happy": "高兴", "sad": "悲伤", "angry": "愤怒", "neutral": "中性",
    "surprised": "惊讶", "surprise": "惊讶", "fearful": "恐惧", "fear": "恐惧",
    "disgusted": "厌恶", "disgust": "厌恶",
}
BGM_FIELDS = ("Genre", "Mood", "Instrument", "Theme", "ENV", "SNR")
EMOTION_FIELD_ORDER = ("序号", "说话人", "方言", "风格", "语速", "基频", "音量", "情感", "BGM", "IP")

TASK_ALIASES = {
    "tts": "seed", "clone": "seed", "zero_shot": "seed",
    "basic_attributes": "basic", "basic_attribute": "basic",
    "emotion_cv3": "emotion", "emotion_cv3n": "emotion",
    "style": "voice_design", "voice": "voice_design",
    "voice_actor": "ip", "nvbench": "paralinguistic",
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    conditioning: str          # prompt_latent | multi_speaker | speaker_only | masked_speaker
    include_target_language: bool
    instruction_kind: str      # none | basic | emotion | dialect | style | ip | freeform
    reference_count: str       # one | many | none | optional_one
    prompt_text_mode: str      # one | many | none


TASK_SPECS = {
    "seed": TaskSpec("seed", "prompt_latent", True, "none", "one", "one"),
    "multilingual": TaskSpec("multilingual", "prompt_latent", True, "none", "one", "one"),
    "paralinguistic": TaskSpec("paralinguistic", "prompt_latent", True, "none", "one", "one"),
    "podcast": TaskSpec("podcast", "multi_speaker", True, "none", "many", "many"),
    "basic": TaskSpec("basic", "speaker_only", False, "basic", "one", "none"),
    "emotion": TaskSpec("emotion", "speaker_only", False, "emotion", "one", "none"),
    "dialect": TaskSpec("dialect", "speaker_only", False, "dialect", "one", "none"),
    "voice_design": TaskSpec("voice_design", "masked_speaker", False, "style", "none", "none"),
    "ip": TaskSpec("ip", "masked_speaker", False, "ip", "none", "none"),
    "freeform": TaskSpec("freeform", "masked_speaker", False, "freeform", "optional_one", "none"),
}


@dataclass(frozen=True)
class ResolvedRequest:
    task: str
    text: str
    instruction: Optional[str]
    prompt_wav: Optional[str | Tuple[str, ...]]
    prompt_text: Optional[str]
    target_language: Optional[str]
    include_target_language: bool
    conditioning: str


def build_control_json(
    *,
    dialect: Optional[str] = None,
    emotion: Optional[str] = None,
    style: Optional[str] = None,
    speed: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    ip: Optional[str] = None,
    emotion_order: bool = False,
) -> str:
    if dialect is not None:
        dialect = DIALECT_ALIASES.get(dialect.strip().lower(), dialect.strip())
    if emotion is not None:
        emotion = EMOTION_ALIASES.get(emotion.strip().lower(), emotion.strip())
    item = {
        "序号": 1,
        "说话人": "speaker_1",
        "方言": dialect,
        "情感": emotion,
        "风格": style.strip() if style else None,
        "语速": speed,
        "基频": pitch,
        "音量": volume,
        "BGM": {k: None for k in BGM_FIELDS},
        "IP": ip.strip() if ip else None,
    }
    if emotion_order:
        item = {k: item[k] for k in EMOTION_FIELD_ORDER}
    return json.dumps({"audio_sequence": [item]}, ensure_ascii=False)


def resolve_task(
    task: str,
    *,
    text: str,
    prompt_wav: Optional[str | Sequence[str]] = None,
    prompt_text: Optional[str | Sequence[str]] = None,
    target_language: Optional[str] = None,
    instruction: Optional[str] = None,
    dialect: Optional[str] = None,
    emotion: Optional[str] = None,
    style: Optional[str] = None,
    speed: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    ip: Optional[str] = None,
) -> ResolvedRequest:
    tname = TASK_ALIASES.get(task.strip().lower().replace("-", "_"), task.strip().lower().replace("-", "_"))
    if tname not in TASK_SPECS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(TASK_SPECS)}")
    spec = TASK_SPECS[tname]

    resolved_inst: Optional[str] = None
    if spec.instruction_kind == "freeform":
        inst = (instruction or "").strip()
        if not inst:
            raise ValueError("freeform requires non-empty instruction")
        resolved_inst = inst if inst.startswith("Speaking instruction:") else f"Speaking instruction: Speak in this style: {inst}"
    elif spec.instruction_kind == "basic":
        if not (speed and pitch and volume):
            raise ValueError("basic requires speed, pitch, and volume")
        resolved_inst = build_control_json(speed=speed, pitch=pitch, volume=volume)
    elif spec.instruction_kind == "emotion":
        if not emotion:
            raise ValueError("emotion requires emotion")
        resolved_inst = build_control_json(emotion=emotion, emotion_order=True)
    elif spec.instruction_kind == "dialect":
        if not dialect:
            raise ValueError("dialect requires dialect")
        resolved_inst = build_control_json(dialect=dialect)
    elif spec.instruction_kind == "style":
        if not style:
            raise ValueError("voice_design requires style")
        resolved_inst = build_control_json(style=style)
    elif spec.instruction_kind == "ip":
        if not ip:
            raise ValueError("ip requires ip")
        resolved_inst = build_control_json(ip=ip)

    cond = spec.conditioning
    resolved_wav: Optional[str | Tuple[str, ...]] = None
    resolved_ptxt: Optional[str] = None
    target_text = text

    if spec.reference_count == "optional_one":
        if prompt_wav is not None:
            resolved_wav = str(prompt_wav)
            cond = "speaker_only"
    elif spec.reference_count == "one":
        if not prompt_wav:
            raise ValueError(f"task {tname} requires prompt_wav")
        resolved_wav = str(prompt_wav)
        if spec.prompt_text_mode == "one":
            if not prompt_text:
                raise ValueError(f"task {tname} requires prompt_text")
            resolved_ptxt = str(prompt_text).strip()
    elif spec.reference_count == "many":
        assert isinstance(prompt_wav, Sequence) and not isinstance(prompt_wav, str)
        assert isinstance(prompt_text, Sequence) and not isinstance(prompt_text, str)
        resolved_wav = tuple(str(p) for p in prompt_wav)
        resolved_ptxt = "".join(f" speaker_{i}:{t.strip()}\n" for i, t in enumerate(prompt_text, 1))
        turns = []
        for line in text.strip().splitlines():
            if not line.strip():
                continue
            m = _PODCAST_LINE_RE.match(line)
            if not m:
                raise ValueError("Every podcast line must start with speaker_N:")
            turns.append(f" speaker_{int(m.group(1))}:{line[m.end():].strip()}\n")
        target_text = "".join(turns)

    lang = None
    if target_language is not None:
        key = target_language.strip().lower().replace("_", "-")
        lang = TARGET_LANGUAGE_NAMES.get(key)
        if lang is None:
            raise ValueError(f"Unsupported target_language={target_language!r}")

    return ResolvedRequest(
        task=tname,
        text=target_text,
        instruction=resolved_inst,
        prompt_wav=resolved_wav,
        prompt_text=resolved_ptxt,
        target_language=lang,
        include_target_language=spec.include_target_language,
        conditioning=cond,
    )


class MingPromptBuilder:
    """Fast `tokenizers.Tokenizer`-backed prompt builder (zero `transformers` dependency)."""

    def __init__(self, tokenizer_json: str | Path, tts_config: Mapping[str, object]):
        if isinstance(tokenizer_json, str) and tokenizer_json.lstrip().startswith("{"):
            self.tok = Tokenizer.from_str(tokenizer_json)
        else:
            self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.tts_cfg = tts_config
        self.eos_id = int(tts_config.get("prompt_eos_token_id", 156895))
        self.audio_patch_id = int(tts_config["audio_patch_token_id"])  # 157164
        self.audio_start_id = int(tts_config["audio_start_token_id"])  # 157165
        self.spk_start_id = int(tts_config["speaker_start_token_id"])  # 157175
        self.spk_end_id = int(tts_config["speaker_end_token_id"])      # 157176

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def _target_language_line(
        self,
        target_text: str,
        target_language: Optional[str],
        include_target_language: bool,
    ) -> str:
        if not include_target_language or not self.tts_cfg.get("enable_tts_target_language", False):
            return ""
        if target_language is not None:
            return f"Target language: {target_language}.\n"
        lexical = _INLINE_CTRL_RE.sub("", _SPK_LABEL_RE.sub("", target_text))
        lang = "Chinese" if _CHINESE_RE.search(lexical) else "English"
        return f"Target language: {lang}.\n"

    def build(
        self,
        req: ResolvedRequest,
        *,
        prompt_latent_tokens: int = 0,
        assistant_instruction: bool = True,
    ) -> Tuple[List[int], List[int]]:
        """Return ``(token_ids, speaker_positions)`` matching ``ming_tiny/prompt_contract.py``."""
        lang_line = self._target_language_line(req.text, req.target_language, req.include_target_language)
        desc_prefix = BASE_DESCRIPTION_PREFIX + lang_line

        if req.conditioning == "multi_speaker":
            assert isinstance(req.prompt_wav, tuple)
            n_spk = len(req.prompt_wav)
            ids = self.encode(desc_prefix)
            spk_positions: List[int] = []
            for idx in range(1, n_spk + 1):
                prefix = ("" if idx == 1 else "\n") + f"  speaker_{idx}:"
                ids.extend(self.encode(prefix))
                ids.append(self.spk_start_id)
                spk_positions.append(len(ids))
                ids.append(self.audio_patch_id)
                ids.append(self.spk_end_id)
            ids.extend(self.encode(BASE_TEXT_PREFIX))
            if req.prompt_text:
                ids.extend(self.encode(req.prompt_text))
            ids.extend(self.encode(req.text))
            ids.extend(self.encode(BASE_ASSISTANT_PREFIX))
            ids.append(self.audio_start_id)
            ids.extend([self.audio_patch_id] * prompt_latent_tokens)
            return ids, spk_positions

        # Single-speaker / masked-speaker (always keeps 1 RML slot on Ming-3.0-tts-tiny)
        if req.instruction is not None and not assistant_instruction:
            user_prefix = desc_prefix + req.instruction + "\n  speaker_1:"
        else:
            user_prefix = desc_prefix + "  speaker_1:"

        ids = self.encode(user_prefix)
        ids.append(self.spk_start_id)
        spk_pos = len(ids)
        ids.append(self.audio_patch_id)
        ids.append(self.spk_end_id)
        ids.extend(self.encode(BASE_TEXT_PREFIX))
        if req.prompt_text:
            ids.extend(self.encode(req.prompt_text))
        ids.extend(self.encode(req.text))
        ids.extend(self.encode(BASE_ASSISTANT_PREFIX))
        if req.instruction is not None and assistant_instruction:
            ids.extend(self.encode(req.instruction))
            ids.append(self.eos_id)
        ids.append(self.audio_start_id)
        ids.extend([self.audio_patch_id] * prompt_latent_tokens)
        return ids, [spk_pos]
