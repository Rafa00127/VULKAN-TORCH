"""Tokenizer wrapper for the released Qwen tokenizer files.

The checkpoints ship Hugging Face ``tokenizer.json`` files; the ``tokenizers``
package loads them directly with no torch/transformers dependency. Both the
language model checkpoint and the DiT tokenizer are ordinary fast tokenizers
with special tokens such as ``<|im_start|>`` and ``<|00000|>`` already in the
added-token table.
"""
from tokenizers import Tokenizer


class HFTokenizer:
    def __init__(self, path):
        self._tok = Tokenizer.from_file(str(path))
        self.eos_token_id = self.token_to_id("<|im_end|>")

    def token_to_id(self, token):
        i = self._tok.token_to_id(token)
        return None if i is None else int(i)

    def id_to_token(self, i):
        return self._tok.id_to_token(int(i))

    def encode(self, text):
        """Serialize with no extra tokenizer wrapper (add_special_tokens=False)."""
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids):
        """Retain stage delimiters and special tokens when reading model IDs."""
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def __len__(self):
        return self._tok.get_vocab_size()
