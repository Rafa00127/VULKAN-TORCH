#!/usr/bin/env python
"""Convert SheetSage2 + MERT-v2-FullSong weights into one GGUF bundle.

Source (downloaded Hugging Face snapshots under ``移植参考/sheetsage2``):
  MERT-v2-FullSong/model.safetensors    876 F32 tensors (the encoder parent)
  SheetSage2/model.safetensors          355 F32 tensors (LoRA adapters + decoder)
The SheetSage2 attention adapters are merged into the MERT-v2 attention
projections in float32 before conversion, exactly like ``merge_lora`` in the
reference: ``W += (lora_B @ lora_A) * (lora_alpha / lora_rank) = 2 * B @ A``.

Output (default ``model/sheetsage2``):
  sheetsage2.f32.gguf     merged encoder + adapter-mixed head + BART decoder (F32)
  sheetsage2.config.json  copy of the official SheetSage2 config.json

    python tools/convert/convert_sheetsage2_to_gguf.py
    python tools/convert/convert_sheetsage2_to_gguf.py --dtype f16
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

DEFAULT_MERT = os.path.join(ROOT, "移植参考", "sheetsage2", "MERT-v2-FullSong")
DEFAULT_SHEETSAGE = os.path.join(ROOT, "移植参考", "sheetsage2", "SheetSage2")
DEFAULT_OUT = os.path.join(ROOT, "model", "sheetsage2")

PROJECTIONS = ("query_proj", "key_proj", "value_proj", "out_proj")
LORA_ALPHA = 128.0
LORA_RANK = 64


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


def _is_f16_matrix(name, shape):
    """Only 2-D projection matrices get F16; norms/biases/embeddings stay F32."""
    if len(shape) != 2:
        return False
    if "token_embedding" in name or "embed_positions" in name or "mel_scale" in name:
        return False
    if name.endswith(".weight"):
        return True
    return False


def _store_entry(entries, name, arr, out_dtype):
    # Conv1d(k=1) weights [out, in, 1] become plain 2-D matrices so the graph can
    # call them through vt.linear (vt.conv1d stays for kernel > 1).
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    store = out_dtype if _is_f16_matrix(name, arr.shape) else "F32"
    out = arr.astype(np.float16) if store == "F16" else arr
    entries.append((name, list(out.shape), store, np.ascontiguousarray(out).tobytes()))


def convert(mert_dir, sheetsage_dir, out_dir, dtype="f32"):
    from sheetsage2_vt.weights import SafeTensors

    mert_dir, sheetsage_dir, out_dir = Path(mert_dir), Path(sheetsage_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mert = SafeTensors(mert_dir / "model.safetensors")
    sheet = SafeTensors(sheetsage_dir / "model.safetensors")
    print(f"  MERT: {len(mert.names())} tensors, SheetSage2: {len(sheet.names())} tensors", flush=True)

    out_dtype = "F16" if str(dtype).lower() == "f16" else "F32"
    entries = []
    scale = LORA_ALPHA / LORA_RANK

    # order: MERT tensors first (with adapter-merged attention weights), then decoder/head
    merged_names = set()
    for i in range(24):
        for proj in PROJECTIONS:
            name = f"layers.{i}.attn.{proj}.weight"
            A = sheet.get(f"adapter.layers.{i}.attn.{proj}.lora_A.weight", np.float32)
            B = sheet.get(f"adapter.layers.{i}.attn.{proj}.lora_B.weight", np.float32)
            W = mert.get(name, np.float32)
            W = (W + (B @ A) * np.float32(scale)).astype(np.float32)
            merged_names.add(name)
            _store_entry(entries, name, W, out_dtype)

    for name in mert.names():
        if name in merged_names:
            continue
        _store_entry(entries, name, mert.get(name, np.float32), out_dtype)

    n_adapter = 0
    for name in sheet.names():
        if name.startswith("adapter."):
            n_adapter += 1
            continue
        _store_entry(entries, name, sheet.get(name, np.float32), out_dtype)
    print(f"  merged {len(merged_names)} attention projections from {n_adapter} adapter tensors", flush=True)

    gguf_name = "sheetsage2.f16.gguf" if out_dtype == "F16" else "sheetsage2.f32.gguf"
    write_gguf(
        str(out_dir / gguf_name), "sheetsage2", entries,
        kvs=[("sheetsage2.quant", out_dtype.lower()), ("sheetsage2.vocab_size", 31678),
             ("sheetsage2.time_hz", 100), ("sheetsage2.window_seconds", 300.0)],
    )
    shutil.copyfile(sheetsage_dir / "config.json", out_dir / "sheetsage2.config.json")
    mert.close()
    sheet.close()
    print(f"  [sheetsage2] converted in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mert", default=DEFAULT_MERT)
    ap.add_argument("--sheetsage", default=DEFAULT_SHEETSAGE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--dtype", choices=("f32", "f16"), default="f32")
    args = ap.parse_args()
    convert(args.mert, args.sheetsage, args.out, args.dtype)


if __name__ == "__main__":
    main()
