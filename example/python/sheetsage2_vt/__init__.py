"""SheetSage2 music transcription ported to vulkantorch.

Pipeline:
  audio (mono 24 kHz) -> MERT-v2-FullSong mel frontend (CPU NumPy/SciPy)
  -> ConvNext subsampling + 24 Conformer layers on vulkantorch (with the
     SheetSage2 attention adapters merged into the encoder projections)
  -> layer-weight mix + encoder_projection (memory [T, 512])
  -> BART decoder (6 layers, KV cache) with the event-grammar constrained
     greedy loop -> timed events -> ABC / MIDI / LAB exports.
"""
from ._paths import setup

setup()

__all__ = ["__version__"]
__version__ = "1.0.0"
