#!/usr/bin/env python
"""Convert ACE Music V1 Flash weights to GGUF (f16 for matrices, f32 for small tensors).

Source: the released Hugging Face safetensors under
``移植参考/ACE-Music-V1-Flash/models/{lm,dit,decoder}`` (Hugging Face ACE-Music/ACE-Music-V1-Flash;
``--source`` or ACEMUSIC_HF_DIR points at another models/ dir).
Output (default ``model/acemusic``):

    lm.f16.gguf         looped Qwen3.5-2B LM + loop injection + music-row head + initial_state
    dit.f16.gguf        text towers + bidirectional backbone + flow model
    decoder.f32.gguf    spectral decoder (transposed convs already rewritten as plain convs)
    lm.config.json, loop.json, lm.tokenizer.json
    dit.config.json, dit.tokenizer.json
    decoder.config.json

Tensor names are the port's arena keys (``layers.8.self_attn.q_proj.weight``, ``pe.layers.*``,
``model.proj_in.weight`` ...), so the loaders read them straight out of ``vt.GgufFile``.
2-D matrices are F16 (the bf16 -> f16 LUT conversion is bit-identical to torch's float32
detour); norms / biases / conv kernels / A_log / dt_bias / initial_state stay F32.

    python tools/convert/convert_acemusic_to_gguf.py            # all three, into model/acemusic
    python tools/convert/convert_acemusic_to_gguf.py --only dit  # one component
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "example", "python"))

DEFAULT_SOURCE = os.path.join(ROOT, "移植参考", "ACE-Music-V1-Flash", "models")
DEFAULT_OUT = os.path.join(ROOT, "model", "acemusic")


def write_gguf(path, arch, entries, kvs=()):
    """entries: list of (name, shape, 'F16'|'F32', raw bytes)."""
    from gguf import GGUFWriter, GGMLQuantizationType as QT

    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = GGUFWriter(path, arch=arch)
    for k, v in kvs:
        if isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        else:
            w.add_string(k, str(v))
    for name, shape, dtype, raw in entries:
        np_dt = np.float16 if dtype == "F16" else np.float32
        arr = np.frombuffer(raw, np_dt).reshape(shape)
        w.add_tensor(name, np.ascontiguousarray(arr), raw_dtype=QT.F16 if dtype == "F16" else QT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"  wrote {path}  ({os.path.getsize(path) / 2**30:.2f} GiB, {len(entries)} tensors)")


def convert_lm(gpu, src, out, initial_state_path):
    from acemusic_vt import contract
    from acemusic_vt.lm import load_lm_weights
    from acemusic_vt.tokenizer import HFTokenizer

    src = Path(src)
    tok = HFTokenizer(src / "tokenizer.json")
    first, last = contract.validate_music_tokenizer(tok)
    stops = contract.stop_token_ids(tok)
    music_rows = sorted({*range(first, last + 1), *stops})

    t0 = time.time()
    entries = []
    load_lm_weights(gpu, src, music_rows, record=entries)   # records the arena payloads

    # the loop's initial_state table (reference: torch seed-42 randn/sqrt(width))
    if initial_state_path and Path(initial_state_path).is_file():
        table = np.load(initial_state_path)
    else:
        rng = np.random.default_rng(42)
        table = (rng.standard_normal((8192, 2048)) / np.sqrt(2048)).astype(np.float32)
        print("  warning: initial_state fixture not found, wrote a numpy seed-42 table")
    entries.append(("loop.initial_state", list(table.shape), "F32", np.ascontiguousarray(table, np.float32).tobytes()))

    write_gguf(os.path.join(out, "lm.f16.gguf"), "acemusic",
               entries, kvs=[("acemusic.component", "lm"), ("acemusic.quant", "f16")])
    shutil.copyfile(src / "config.json", os.path.join(out, "lm.config.json"))
    shutil.copyfile(src / "loop" / "config.json", os.path.join(out, "loop.json"))
    shutil.copyfile(src / "tokenizer.json", os.path.join(out, "lm.tokenizer.json"))
    print(f"  [lm] converted in {time.time() - t0:.1f}s")


def convert_dit(gpu, src, out):
    from acemusic_vt.dit import load_dit_weights

    src = Path(src)
    t0 = time.time()
    entries = []
    load_dit_weights(gpu, src, record=entries)
    write_gguf(os.path.join(out, "dit.f16.gguf"), "acemusic",
               entries, kvs=[("acemusic.component", "dit"), ("acemusic.quant", "f16")])
    shutil.copyfile(src / "config.json", os.path.join(out, "dit.config.json"))
    shutil.copyfile(src / "tokenizer" / "tokenizer.json", os.path.join(out, "dit.tokenizer.json"))
    print(f"  [dit] converted in {time.time() - t0:.1f}s")


def convert_decoder(gpu, src, out):
    from acemusic_vt.decoder import load_decoder_weights

    src = Path(src)
    t0 = time.time()
    entries = []
    load_decoder_weights(gpu, src, record=entries)
    write_gguf(os.path.join(out, "decoder.f32.gguf"), "acemusic",
               entries, kvs=[("acemusic.component", "decoder"), ("acemusic.quant", "f32")])
    shutil.copyfile(src / "config.json", os.path.join(out, "decoder.config.json"))
    print(f"  [decoder] converted in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="models/ dir of the HF release (lm/ dit/ decoder/)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--initial-state", default=os.path.join(ROOT, "data", "acemusic", "loop_initial_state_f32.npy"))
    parser.add_argument("--only", choices=("lm", "dit", "decoder"), default=None)
    args = parser.parse_args()

    from acemusic_vt._paths import setup
    setup()
    import vulkantorch as vt

    rt = vt.Runtime()
    gpu = rt.gpu()
    src = Path(args.source)
    os.makedirs(args.out, exist_ok=True)
    if args.only in (None, "lm"):
        convert_lm(gpu, src / "lm", args.out, args.initial_state)
    if args.only in (None, "dit"):
        convert_dit(gpu, src / "dit", args.out)
    if args.only in (None, "decoder"):
        convert_decoder(gpu, src / "decoder", args.out)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
