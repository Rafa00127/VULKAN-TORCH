"""Paths for acemusic_vt (ACE Music V1 Flash port).

Default model files are the GGUF bundles under ``<repo>/model/acemusic``:

    model/acemusic/lm.f16.gguf, dit.f16.gguf, decoder.f32.gguf
    + sidecars lm.config.json, loop.json, lm.tokenizer.json, dit.config.json,
      dit.tokenizer.json, decoder.config.json
    (built by tools/convert/convert_acemusic_to_gguf.py from the Hugging Face
    safetensors; ACEMUSIC_MODEL_DIR overrides the directory)

The original HF safetensors directories (``移植参考/ACE-Music-V1-Flash/models``)
are still accepted as a legacy path and are the converter's source:

    ACEMUSIC_HF_DIR      models/ root of the release
    ACEMUSIC_LM_DIR      lm/ dir   (ACEMUSIC_DIT_DIR, ACEMUSIC_DECODER_DIR likewise)
"""
import os
import sys


def find_root(start=None):
    p = os.path.abspath(start or os.path.dirname(os.path.abspath(__file__)))
    while True:
        if os.path.exists(os.path.join(p, "CMakeLists.txt")) and os.path.isdir(os.path.join(p, "src")):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            raise RuntimeError("vulkan-torch repo root not found (no CMakeLists.txt + src/)")
        p = parent


ROOT = find_root()
BUILD = os.path.join(ROOT, "build")
EXAMPLE = os.path.join(ROOT, "example", "python")
DATA = os.path.join(ROOT, "data", "acemusic")

# Standard GGUF model dir (produced by tools/convert/convert_acemusic_to_gguf.py)
MODEL_DIR = os.environ.get("ACEMUSIC_MODEL_DIR") or os.path.join(ROOT, "model", "acemusic")
LM_GGUF = os.path.join(MODEL_DIR, "lm.f16.gguf")
DIT_GGUF = os.path.join(MODEL_DIR, "dit.f16.gguf")
DECODER_GGUF = os.path.join(MODEL_DIR, "decoder.f32.gguf")

# Released Hugging Face safetensors (source for the converter; also accepted directly by the
# loaders as a legacy directory path: pass models/lm, models/dit or models/decoder).
HF_DIR = os.environ.get("ACEMUSIC_HF_DIR") or os.path.join(ROOT, "移植参考", "ACE-Music-V1-Flash", "models")
LM_DIR = os.environ.get("ACEMUSIC_LM_DIR") or os.path.join(HF_DIR, "lm")
DIT_DIR = os.environ.get("ACEMUSIC_DIT_DIR") or os.path.join(HF_DIR, "dit")
DECODER_DIR = os.environ.get("ACEMUSIC_DECODER_DIR") or os.path.join(HF_DIR, "decoder")


def setup():
    """Put the repo root (vulkantorch) and example dir on sys.path."""
    for p in (ROOT, EXAMPLE):
        if p not in sys.path:
            sys.path.insert(0, p)
    if sys.platform == "win32":
        bin_ = os.path.join(BUILD, "bin")
        if os.path.isdir(bin_) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(bin_)
