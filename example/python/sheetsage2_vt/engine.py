"""SheetSage2 model wrapper: GGUF weights + MERT-v2 encoder + BART decoder."""
import json
from pathlib import Path

import numpy as np

from ._paths import CONFIG_PATH, GGUF_PATH
from .decoder import BARTDecoder
from .generation import FULL_TASK_PROMPTS
from .mert2 import MERT2Encoder
from .tokenization import SheetSage2Tokenizer
from .weights import load_gguf_weights


class SheetSage2Engine:
    """Loads the merged SheetSage2 GGUF once and serves encode / generate / transcribe."""

    def __init__(self, rt, device, gguf_path=None, config_path=None):
        p = Path(gguf_path) if gguf_path is not None else Path(GGUF_PATH)
        cfg_path = Path(config_path) if config_path is not None else p.parent / "sheetsage2.config.json"
        if not cfg_path.is_file():
            cfg_path = Path(CONFIG_PATH)
        if not p.is_file():
            raise FileNotFoundError(
                f"SheetSage2 GGUF weights not found: {p}. "
                "Run tools/convert/convert_sheetsage2_to_gguf.py (see sharing_docs/acemusic.md)."
            )
        self.gguf_path = p
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.rt = rt
        self.device = device
        self.w = load_gguf_weights(device, p, arena_bytes=1_500_000_000)
        self.tokenizer = SheetSage2Tokenizer(
            float(self.config.get("input_audio_length", 300.0)),
            int(self.config.get("time_hz", 100)),
            self.config.get("tokenizer_schema_version", "v1"),
            expected_fingerprint=self.config.get("tokenizer_fingerprint", "5ba3325af0344c7f"),
        )
        self.window_seconds = float(self.config.get("input_audio_length", 300.0))
        self.time_hz = int(self.config.get("time_hz", 100))
        self.max_output_seq_len = int(self.config.get("max_output_seq_len", 5120))
        self.dtype = "fp16" if "f16" in p.name.lower() else "fp32"
        self.encoder = MERT2Encoder(self.w, rt, device)
        self.decoder = BARTDecoder(self.w, rt, device, max_len=self.max_output_seq_len)

    # ---- encoder ----
    def encode(self, waveform, output_hidden_states=False, capture_extras=False):
        """Encode one 300 s padded waveform -> (memory [T, 512], states dict).

        ``capture_extras`` adds input_hidden, mixed_hidden and the last block
        (used by export_embeddings); ``output_hidden_states`` captures all 24
        block outputs as well.
        """
        if output_hidden_states:
            capture = {-1, -2} | set(range(24))
        elif capture_extras:
            capture = {-1, -2, 23}
        else:
            capture = ()
        memory, states, _T = self.encoder.encode_waveform(waveform, capture)
        return memory, states

    # ---- decoder ----
    def generate(self, memory, prompts=FULL_TASK_PROMPTS, prefix_tokens=None,
                 stop_time_seconds=None, max_sequence_length=None,
                 progress_callback=None, step_callback=None):
        prompts = self.tokenizer.normalize_prompts(prompts or FULL_TASK_PROMPTS)
        return self.decoder.generate(
            memory, self.tokenizer, prompts=prompts, prefix_tokens=prefix_tokens,
            max_sequence_length=max_sequence_length or self.max_output_seq_len,
            stop_time_seconds=stop_time_seconds, progress_callback=progress_callback,
            step_callback=step_callback,
        )

    # ---- whole-song pipeline ----
    def transcribe(self, audio, output_dir=None, **kwargs):
        from .pipeline import transcribe
        return transcribe(self, audio, output_dir=output_dir, **kwargs)

    def close(self):
        self.encoder.close()
        self.decoder.close()
        self.w.close()
