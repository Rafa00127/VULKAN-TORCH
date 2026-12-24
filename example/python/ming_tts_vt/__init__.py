"""VulkanTorch native port of Ming-3.0-tts-tiny (LingV3 MoE + KDA + MLA + Flow-DiT + AudioVAE)."""

from .tts import MingTinyTTS, SynthesisResult

__all__ = ["MingTinyTTS", "SynthesisResult"]
