"""Qwen-Image 2.1 (Text-to-Image & Multi-Image Edit) on VulkanTorch."""

from .vae import QwenImage21VAE, process_latent_in, process_latent_out
from .tokenizer import Qwen3VLTokenizer
from .text_encoder import Qwen3VLEncoder, Qwen3VLVisionTower
from .dit import QwenImage21DiT
from .pipeline import QwenImage21Pipeline, simple_flux_sigmas, resize_ref_image, resolve_default_paths

_TILED_EXPORTS = {
    "TextBlock",
    "TextTile",
    "load_paddleocr_vl",
    "detect_blocks_spotting",
    "cluster_blocks_to_tiles",
    "render_plain_blocks_vector",
    "translate_page_tiled",
}


def __getattr__(name: str):
    if name in _TILED_EXPORTS:
        from . import tiled_edit
        return getattr(tiled_edit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "QwenImage21Pipeline",
    "QwenImage21VAE",
    "Qwen3VLTokenizer",
    "Qwen3VLEncoder",
    "Qwen3VLVisionTower",
    "QwenImage21DiT",
    "process_latent_in",
    "process_latent_out",
    "simple_flux_sigmas",
    "resize_ref_image",
    "resolve_default_paths",
    "TextBlock",
    "TextTile",
    "load_paddleocr_vl",
    "detect_blocks_spotting",
    "cluster_blocks_to_tiles",
    "render_plain_blocks_vector",
    "translate_page_tiled",
]
