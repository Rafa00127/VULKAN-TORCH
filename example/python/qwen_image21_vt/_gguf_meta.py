"""Minimal pure-Python GGUF metadata reader (for tokenizer vocab/merges & model config)."""

import struct
from typing import Any, Dict, Set


def read_gguf_kv(path: str, keys: Set[str] | None = None) -> Dict[str, Any]:
    """Read KV metadata from a GGUF v2/v3 file. If `keys` is given, only keep matching keys."""
    out: Dict[str, Any] = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}: {path}")

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def skip_str() -> None:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)

        _SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        _SCALAR_FMTS = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
        }

        def read_val(t: int, keep: bool) -> Any:
            if t in _SCALAR_FMTS:
                if keep:
                    return struct.unpack(_SCALAR_FMTS[t], f.read(_SCALAR_SIZES[t]))[0]
                f.seek(_SCALAR_SIZES[t], 1)
                return None
            if t == 8:
                return read_str() if keep else (skip_str() or None)
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if not keep:
                    if et in _SCALAR_SIZES:
                        f.seek(_SCALAR_SIZES[et] * cnt, 1)
                    elif et == 8:
                        for _ in range(cnt):
                            skip_str()
                    else:
                        for _ in range(cnt):
                            read_val(et, False)
                    return None
                if et == 8:
                    return [read_str() for _ in range(cnt)]
                if et in _SCALAR_FMTS:
                    sz = _SCALAR_SIZES[et]
                    fmt = _SCALAR_FMTS[et][1]
                    return list(struct.unpack(f"<{cnt}{fmt}", f.read(sz * cnt)))
                return [read_val(et, True) for _ in range(cnt)]
            raise ValueError(f"Unknown GGUF value type {t}")

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            keep = (keys is None) or (k in keys)
            val = read_val(vt, keep)
            if keep:
                out[k] = val
            if keys is not None and len(out) == len(keys):
                break
    return out
