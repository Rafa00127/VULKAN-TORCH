"""Write the reference's loop start-state table (optional fixture, needs torch).

The released checkpoint ships no ``initial_state`` table: the reference builds it with
``torch.randn(context, width, generator=Generator("cpu").manual_seed(42)) / sqrt(width)``
(see ``nanovllm/model.py`` and ``lm_transformers.py``).  This port reads its first rows
from ``data/acemusic/loop_initial_state_f32.npy``; without that file it falls back to a
numpy table with the same distribution (self-consistent, different bits).

    python -m acemusic_vt.make_initial_state [--rows 16384]

Official data path comes from ACEMUSIC_MODEL_DIR / 移植参考; output goes to data/acemusic.

The GGUF bundle's ``loop.initial_state`` tensor is this table's first ``rows`` rows: the
LM context cannot exceed it (``lm.INITIAL_STATE_ROWS`` = 16384; rebuild ``lm.f16.gguf``
with ``convert_acemusic_to_gguf.py --initial-state data/acemusic/loop_initial_state_f32.npy``
after changing the row count).
"""
import argparse

import numpy as np

from ._paths import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--context", type=int, default=24576)
    parser.add_argument("--width", type=int, default=2048)
    args = parser.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("torch is required to reproduce the reference table's exact bits") from exc
    gen = torch.Generator(device="cpu").manual_seed(42)
    table = torch.randn(args.context, args.width, generator=gen) / (args.width ** 0.5)
    out = DATA + "/loop_initial_state_f32.npy"
    np.save(out, table[:args.rows].numpy().astype(np.float32))
    print(f"wrote {out}: {args.rows} x {args.width} float32")


if __name__ == "__main__":
    main()
