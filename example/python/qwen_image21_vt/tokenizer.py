"""Pure-Python Qwen2 / Qwen3 Byte-Level BPE tokenizer loaded directly from GGUF metadata."""

from functools import lru_cache
from typing import Dict, List, Tuple
import re

try:
    import regex as _re_mod
    _QWEN2_PAT = _re_mod.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )
except ImportError:
    _re_mod = None
    _QWEN2_PAT = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""",
        re.IGNORECASE,
    )

from ._gguf_meta import read_gguf_kv


SYSTEM_PROMPT = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
T2I_TEMPLATE = SYSTEM_PROMPT + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"

IM_START_ID = 151644
IM_END_ID = 151645
VISION_START_ID = 151652
VISION_END_ID = 151653
IMAGE_PAD_ID = 151655
PAD_ID = 151643


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Qwen3VLTokenizer:
    """Exact Qwen2/Qwen3 Byte-Level BPE tokenizer initialized from GGUF metadata."""

    def __init__(self, gguf_path: str):
        kv = read_gguf_kv(gguf_path, {
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type",
        })
        tokens: List[str] = kv["tokenizer.ggml.tokens"]
        merges: List[str] = kv["tokenizer.ggml.merges"]
        token_types: List[int] = kv.get("tokenizer.ggml.token_type", [])

        self.vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(tokens)}
        self.id_to_token: List[str] = tokens
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            a, b = m.split(" ", 1)
            self.bpe_ranks[(a, b)] = rank

        self.byte_encoder = _bytes_to_unicode()

        # Special tokens (token_type == 3 in GGUF = control token, plus known Qwen3-VL special tokens)
        specials = {}
        for idx, tok in enumerate(tokens):
            if (idx < len(token_types) and token_types[idx] == 3) or (
                tok.startswith("<|") and tok.endswith("|>")
            ):
                specials[tok] = idx
        self.special_tokens: Dict[str, int] = specials
        # Longest-first regex for splitting out special tokens before BPE
        if specials:
            esc = [re.escape(k) for k in sorted(specials.keys(), key=len, reverse=True)]
            self._special_re = re.compile("(" + "|".join(esc) + ")")
        else:
            self._special_re = None

        self._bpe_cache: Dict[str, List[str]] = {}

    def _bpe(self, token: str) -> List[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        ranks = self.bpe_ranks
        while True:
            best_pair = None
            best_rank = 1 << 30
            for i in range(len(word) - 1):
                r = ranks.get((word[i], word[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (word[i], word[i + 1])
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break

        self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        parts = self._special_re.split(text) if self._special_re is not None else [text]
        b2u = self.byte_encoder
        vocab = self.vocab
        specials = self.special_tokens
        for part in parts:
            if not part:
                continue
            sid = specials.get(part)
            if sid is not None:
                ids.append(sid)
                continue
            for piece in _QWEN2_PAT.findall(part):
                encoded = "".join(b2u[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(encoded):
                    tid = vocab.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def format_qwen_image21(self, prompt: str, num_images: int = 0,
                            prevent_empty_text: bool = True) -> List[int]:
        """Apply Qwen-Image 2.1 chat template (exact match to comfy/text_encoders/qwen_image21.py)."""
        if prevent_empty_text and prompt == "":
            prompt = " "
        if prompt.startswith("<|im_start|>"):
            llama_text = prompt
        else:
            if num_images > 0:
                refs = " ".join(f"<image{i + 1}>{VISION_BLOCK}" for i in range(num_images))
                tmpl = T2I_TEMPLATE.replace("{}", refs + "{}", 1)
            else:
                tmpl = T2I_TEMPLATE
            llama_text = tmpl.format(prompt)
        return self.encode(llama_text)
