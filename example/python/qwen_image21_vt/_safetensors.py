"""Minimal pure-Python safetensors reader with fast vectorized BF16 -> F32/F16 conversion."""

import json
import os
import struct
from typing import Dict, Tuple

import numpy as np


_DTYPE_MAP = {
    "F32": np.float32,
    "F16": np.float16,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
}


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


class SafetensorsFile:
    """Zero-dependency random-access safetensors reader."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        self.metadata = hdr.pop("__metadata__", {})
        self.header: Dict[str, dict] = hdr
        self.data_offset = 8 + hdr_len

    def keys(self):
        return self.header.keys()

    def has(self, name: str) -> bool:
        return name in self.header

    def shape(self, name: str) -> Tuple[int, ...]:
        return tuple(self.header[name]["shape"])

    def dtype(self, name: str) -> str:
        return self.header[name]["dtype"]

    def load_numpy(self, name: str, as_dtype=np.float32) -> np.ndarray:
        info = self.header[name]
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        dt = info["dtype"]
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + start)
            raw = f.read(end - start)
        if dt == "BF16":
            arr = bf16_bytes_to_f32(raw, shape)
        else:
            arr = np.frombuffer(raw, dtype=_DTYPE_MAP[dt]).reshape(shape).copy()
        if as_dtype is not None and arr.dtype != as_dtype:
            arr = arr.astype(as_dtype, copy=False)
        return np.ascontiguousarray(arr)
