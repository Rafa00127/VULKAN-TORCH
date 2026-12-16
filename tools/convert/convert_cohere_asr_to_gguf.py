#!/usr/bin/env python
"""Convert Cohere Transcribe 2.0 (model.safetensors, BF16) -> GGUF for vulkan-torch.

    python tools/convert/convert_cohere_asr_to_gguf.py            # f16 (default)
    python tools/convert/convert_cohere_asr_to_gguf.py --dtype f32

Output defaults next to the source: model/cohere-transcribe-2.0/cohere-transcribe-2.0.f16.gguf.
The mapping (NeMo names -> runtime short keys, GLU split of pointwise_conv1,
folded BatchNorm affines) is shared with example/python/cohere_asr_vt/weights.py
(`iter_tensors`), so the GGUF holds exactly the tensors the runtime reads:

  * matrix weights (attention / FFN / conv / embeddings, ndim >= 2) -> F16
  * 1D tensors (norm weights, biases, folded BN scale/shift) -> F32
  * alignment heads (word timestamp CTC + word boundary head) -> always F32,
    mirroring transformers' `_keep_in_fp32_modules_strict = ["alignment_head"]`

At runtime `CohereAsr` picks <model_dir>/cohere-transcribe-2.0.f16.gguf up
automatically for dtype f16 (or pass `gguf=` / `--gguf`), loading tensors
straight from the file into device memory with no host-side BF16 -> F16 pass.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "example", "python"))

from cohere_asr_vt.weights import GGUF_NAME, Safetensors, iter_tensors  # noqa: E402

DEFAULT_DIR = os.path.join(ROOT, "model", "cohere-transcribe-2.0")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=os.path.join(DEFAULT_DIR, "model.safetensors"),
                    help="official BF16 safetensors (default: model/cohere-transcribe-2.0/model.safetensors)")
    ap.add_argument("--out", default=None,
                    help=f"output GGUF (default: next to --src, {GGUF_NAME} for f16)")
    ap.add_argument("--dtype", default="f16", choices=["f16", "f32"],
                    help="f16 stores matrix weights as F16 (1D + alignment heads stay F32); "
                         "f32 stores everything F32")
    a = ap.parse_args()
    if not os.path.isfile(a.src):
        raise SystemExit(f"missing source: {a.src}")
    out = a.out or os.path.join(
        os.path.dirname(a.src),
        GGUF_NAME if a.dtype == "f16" else "cohere-transcribe-2.0.f32.gguf")

    from gguf import GGMLQuantizationType as QT, GGUFWriter

    t0 = time.perf_counter()
    st = Safetensors(a.src)
    w = GGUFWriter(out, arch="cohere_asr")
    w.add_string("cohere_asr.name", "cohere-transcribe-2.0")
    w.add_string("cohere_asr.weights", a.dtype)

    n_f16 = n_f32 = n_tensor = 0
    for name, arr, kind in iter_tensors(st):
        if a.dtype == "f16" and kind == "mat":
            w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float16)), raw_dtype=QT.F16)
            n_f16 += 1
        else:
            w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)), raw_dtype=QT.F32)
            n_f32 += 1
        n_tensor += 1
    st.f.close()

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    dt = time.perf_counter() - t0
    print(f"wrote {out}")
    print(f"  {n_tensor} tensors ({n_f16} F16, {n_f32} F32), {os.path.getsize(out) / (1 << 30):.2f} GiB, "
          f"{dt:.1f} s")


if __name__ == "__main__":
    main()
