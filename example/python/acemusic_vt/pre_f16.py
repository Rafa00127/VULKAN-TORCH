"""Pre-convert the released weights into F16 arena bundles (``pre_f16.bin`` + ``pre_f16.json``).

For each model directory this writes exactly the bytes the loader would upload (F16 matrices
converted from bfloat16, F32 small tensors, adjusted norm weights, renamed keys) into one
flat binary file plus a manifest.  With the bundle present the loaders skip safetensors
parsing and the bfloat16 -> float16 conversion entirely: they only slice bytes and upload
them, which cuts the LM load from ~8 s to ~2 s and the DiT load from ~12 s to ~3 s on a
SATA/NVMe Windows box (the conversion was ~3/4 of the load time).

    python -m acemusic_vt.pre_f16            # build both (lm + dit)
    python -m acemusic_vt.pre_f16 --lm       # only one
    python -m acemusic_vt.pre_f16 --remove   # delete the bundles (loaders fall back)

The bundle is invalidated automatically when the source safetensors file's size or mtime
changes.  Set ``ACEMUSIC_NO_PRE_F16=1`` to ignore it at run time.
"""
import argparse
import os
import time
from pathlib import Path

from ._paths import setup, LM_DIR, DIT_DIR


def _unlink(model_dir):
    from .weights import pre_f16_paths
    for p in pre_f16_paths(model_dir):
        if os.path.isfile(p):
            os.remove(p)
            print("removed", p)


def build_lm(device, lm_dir=LM_DIR):
    from . import contract
    from .lm import load_lm_weights
    from .tokenizer import HFTokenizer
    from .weights import save_pre_f16, pre_f16_paths, SafeTensors

    lm_dir = Path(lm_dir)
    tok = HFTokenizer(lm_dir / "tokenizer.json")
    first, last = contract.validate_music_tokenizer(tok)
    stops = contract.stop_token_ids(tok)
    music_rows = sorted({*range(first, last + 1), *stops})
    entries = []
    t0 = time.time()
    load_lm_weights(device, lm_dir, music_rows, record=entries)   # record forces the safetensors path
    n = save_pre_f16(lm_dir, lm_dir / "model.safetensors", entries)
    print(f"[lm] {len(entries)} tensors, {n / 2**30:.2f} GiB -> {pre_f16_paths(lm_dir)[1]} in {time.time() - t0:.1f}s")


def build_dit(device, dit_dir=DIT_DIR):
    from .dit import load_dit_weights
    from .weights import save_pre_f16, pre_f16_paths

    dit_dir = Path(dit_dir)
    entries = []
    t0 = time.time()
    load_dit_weights(device, dit_dir, record=entries)
    n = save_pre_f16(dit_dir, dit_dir / "weights.safetensors", entries)
    print(f"[dit] {len(entries)} tensors, {n / 2**30:.2f} GiB -> {pre_f16_paths(dit_dir)[1]} in {time.time() - t0:.1f}s")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lm", action="store_true", help="build only the LM bundle")
    parser.add_argument("--dit", action="store_true", help="build only the DiT bundle")
    parser.add_argument("--remove", action="store_true", help="delete existing bundles and exit")
    parser.add_argument("--lm-dir", default=LM_DIR)
    parser.add_argument("--dit-dir", default=DIT_DIR)
    args = parser.parse_args(argv)
    if args.remove:
        _unlink(args.lm_dir)
        _unlink(args.dit_dir)
        return
    do_both = not (args.lm or args.dit)
    setup()
    import vulkantorch as vt

    rt = vt.Runtime()
    gpu = rt.gpu()
    if do_both or args.lm:
        build_lm(gpu, args.lm_dir)
    if do_both or args.dit:
        build_dit(gpu, args.dit_dir)


if __name__ == "__main__":
    main()
