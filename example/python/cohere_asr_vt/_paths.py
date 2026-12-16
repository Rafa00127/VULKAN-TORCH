"""Repo path resolution for the cohere_asr_vt example (robust to relocation)."""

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
MODEL_DIR = os.path.join(ROOT, "model", "cohere-transcribe-2.0")
REFS = os.path.join(ROOT, "data", "cohere_asr")
EXAMPLE = os.path.join(ROOT, "example", "python")


def setup():
    for p in (ROOT, EXAMPLE):
        if p not in sys.path:
            sys.path.insert(0, p)
    if sys.platform == "win32":
        bin_ = os.path.join(BUILD, "bin")
        if os.path.isdir(bin_):
            try:
                os.add_dll_directory(bin_)
            except OSError:
                pass
