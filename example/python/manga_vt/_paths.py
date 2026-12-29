"""Model / font / config path resolution for the manga translator.

Works both from the repository checkout and from a PyInstaller frozen build:

  dev      models: <repo>/model/manga (or $MANGA_MODEL_DIR)
           fonts : <package>/assets/fonts
  frozen   models: <exe dir>/models
           fonts : <exe dir>/assets/fonts   (fallback: bundled <package>/assets/fonts)

Environment variables override everything: MANGA_MODEL_DIR, MANGA_FONT_DIR.
"""
import os
import sys

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
# example/python/manga_vt -> repo root
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_PKG_DIR)))


def is_frozen():
    return bool(getattr(sys, "frozen", False))


def exe_dir():
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return _REPO_ROOT


def model_dir():
    env = os.environ.get("MANGA_MODEL_DIR")
    if env:
        return env
    if is_frozen():
        return os.path.join(exe_dir(), "models")
    bundled = os.path.join(os.path.dirname(os.path.dirname(_PKG_DIR)), "models", "manga")
    if os.path.isdir(bundled):
        return bundled
    return os.path.join(_REPO_ROOT, "model", "manga")


def font_dir():
    env = os.environ.get("MANGA_FONT_DIR")
    if env:
        return env
    if is_frozen():
        d = os.path.join(exe_dir(), "assets", "fonts")
        if os.path.isdir(d):
            return d
    return os.path.join(_PKG_DIR, "assets", "fonts")


def config_path():
    env = os.environ.get("MANGA_CONFIG")
    if env:
        return env
    if is_frozen():
        return os.path.join(exe_dir(), "config.json")
    return os.path.join(_REPO_ROOT, "manga_translator_config.json")


def model_file(name):
    return os.path.join(model_dir(), name)


DET_GGUF = "manga_det.f32.gguf"
REC_GGUF = "manga_rec.f32.gguf"
DICT_TXT = "ppocrv6_dict.txt"
BUBBLE_GGUF = "bubble.f32.gguf"
LAMA_GGUF = "lama.f32.gguf"
TEXT_MASK_GGUF = "text_mask.f32.gguf"
