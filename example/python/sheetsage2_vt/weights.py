"""GGUF weight loading and minimal safetensors reading for SheetSage2.

No torch dependency: the runtime reads the single GGUF bundle produced by
``tools/convert/convert_sheetsage2_to_gguf.py`` through ``vt.GgufFile``; the
converter uses :class:`SafeTensors` on the downloaded F32 checkpoints.
"""
import json
import struct

import numpy as np


class DeviceWeights:
    """Name -> device tensor map backed by one or more GGUF device arenas."""

    def __init__(self, device=None):
        self.device = device
        self.t = {}
        self.gguf_file = None

    def __getitem__(self, name):
        return self.t[name]

    def get(self, name, default=None):
        return self.t.get(name, default)

    def __contains__(self, name):
        return name in self.t

    def names(self):
        return list(self.t)

    def close(self):
        self.t = {}
        self.gguf_file = None


def load_gguf_weights(device, path, arena_bytes=1_500_000_000):
    """Load every tensor of a GGUF file into a DeviceWeights map.

    ``vt.GgufFile`` spreads its device arenas automatically (a single Vulkan
    backend buffer is capped at 2 GiB) and keeps each tensor's stored type.
    """
    import vulkantorch as vt

    file = vt.GgufFile(str(path), device, int(arena_bytes))
    w = DeviceWeights(device)
    for name in file.names():
        w.t[name] = file.tensor(name)
    w.gguf_file = file
    return w


class SafeTensors:
    """Read-only view of one .safetensors file (used by the converter only)."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            self._data_start = 8 + struct.unpack("<Q", f.read(8))[0]
            f.seek(8)
            self.header = json.loads(f.read(self._data_start - 8))
            self._buf = f.read()
        self.header.pop("__metadata__", None)

    def close(self):
        self._buf = b""

    def names(self):
        return list(self.header)

    def __contains__(self, name):
        return name in self.header

    def info(self, name):
        return self.header[name]

    def shape(self, name):
        return tuple(self.header[name]["shape"])

    def dtype(self, name):
        return self.header[name]["dtype"]

    def raw(self, name):
        entry = self.header[name]
        begin, end = entry["data_offsets"]
        return self._buf[begin:end]

    def get(self, name, out_dtype=None):
        entry = self.header[name]
        dt = entry["dtype"]
        shape = tuple(entry["shape"])
        raw = self.raw(name)
        if dt == "BF16":
            bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            arr = bits.view(np.float32).reshape(shape)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shape)
        elif dt == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).reshape(shape)
        elif dt == "I32":
            arr = np.frombuffer(raw, dtype=np.int32).reshape(shape)
        elif dt == "U8":
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        else:
            raise ValueError(f"unsupported safetensors dtype {dt} for {name}")
        if out_dtype is not None and arr.dtype != out_dtype:
            arr = arr.astype(out_dtype)
        return arr
