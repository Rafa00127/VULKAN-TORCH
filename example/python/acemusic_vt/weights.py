"""Safetensors reading and device weight storage for acemusic_vt.

The released checkpoints are safetensors, mostly bfloat16 (the decoder is float32).
This port has no torch dependency: tensors are read straight from the file and
uploaded into ``vt.Memory`` as F16 (bfloat16 weights) or F32 (everything else).

``DeviceWeights`` spans several ``vt.Memory`` arenas: on Vulkan a single backend buffer
is capped at 2 GiB (the driver's maxMemoryAllocationSize), so any model larger than
that is kept in chunks and looked up by name as one flat map.

Two speed paths for weights:
  * ``BF16_TO_F16_LUT`` — a 64 Ki table maps every bfloat16 bit pattern to its float16
    bits in one gather (bit-identical to the float32 detour, ~2x faster, no float32
    intermediate). The whole safetensors file is read once, then sliced per tensor.
  * an optional pre-converted F16 bundle (``pre_f16.bin`` + ``pre_f16.json`` in the
    model directory, built by ``python -m acemusic_vt.pre_f16``): the loader then does
    nothing but slice bytes and upload them (no conversion at all).
"""
import json
import struct

import numpy as np

import vulkantorch as vt

ARENA_CAP = 1700 << 20          # bytes per Memory (below the 2 GiB Vulkan cap)


def _build_bf16_f16_lut():
    u = np.arange(65536, dtype=np.uint32) << 16
    f = u.view(np.float32)
    with np.errstate(over="ignore"):
        return f.astype(np.float16).view(np.uint16).copy()


BF16_TO_F16_LUT = _build_bf16_f16_lut()


class SafeTensors:
    """Read-only view of one .safetensors file (no torch; whole file read once)."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            self._data_start = 8 + struct.unpack("<Q", f.read(8))[0]
            f.seek(8)
            self.header = json.loads(f.read(self._data_start - 8))
            self._buf = f.read()              # tensor bytes, kept for the load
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
        """Return the tensor as a numpy array (bfloat16 widened exactly to float32,
        or via the bit-exact LUT straight to float16 when ``out_dtype`` asks for it)."""
        entry = self.header[name]
        dt = entry["dtype"]
        shape = tuple(entry["shape"])
        raw = self.raw(name)
        if dt == "BF16":
            if out_dtype is np.float16:
                return BF16_TO_F16_LUT[np.frombuffer(raw, dtype=np.uint16)].view(np.float16).reshape(shape)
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

    def get_f16_bytes(self, name):
        """Raw float16 payload bytes for a tensor (LUT for bfloat16 sources)."""
        dt = self.dtype(name)
        raw = self.raw(name)
        if dt == "BF16":
            return BF16_TO_F16_LUT[np.frombuffer(raw, dtype=np.uint16)].tobytes()
        if dt == "F16":
            return raw
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).astype(np.float16).tobytes()
        raise ValueError(f"{name}: dtype {dt} has no float16 form")


class DeviceWeights:
    """Device-resident weights: chunked vt.Memory arenas plus a name -> Tensor map.

    Arenas are allocated on demand in blocks of ``ARENA_CAP`` (a single Vulkan buffer is
    capped at 2 GiB). ``put``/``put_bytes`` copy into the arena; ``scratch`` is an optional
    small arena for computed weights. With ``record`` set (a list), every uploaded payload
    is appended as (name, shape, dtype, bytes) so a pre-converted cache can be written.
    """

    def __init__(self, device, bytes_total=None, scratch_bytes=0, record=None):
        self.device = device
        self.arenas = []            # [mem, cap, used]
        self.scratch = vt.Memory(device, max(64, int(scratch_bytes))) if scratch_bytes else None
        self.t = {}
        self.record = record

    @staticmethod
    def _align16(n):
        return (n + 15) & ~15

    def _arena_for(self, nbytes):
        if self.arenas:
            mem, cap, used = self.arenas[-1]
            need_after = self._align16(used) + nbytes
            if need_after <= cap:
                self.arenas[-1][2] = need_after
                return mem
        cap = max(ARENA_CAP, self._align16(nbytes))
        mem = vt.Memory(self.device, cap)
        self.arenas.append([mem, cap, nbytes])
        return mem

    def put_bytes(self, name, shape, dtype, raw, scratch=False):
        """Upload raw little-endian payload bytes as a device tensor under ``name``."""
        shape = [int(s) for s in shape]
        if self.record is not None and not scratch:
            self.record.append((name, shape, "F16" if dtype == vt.F16 else "F32", bytes(raw)))
        if scratch:
            if self.scratch is None:
                raise RuntimeError("DeviceWeights: no scratch arena allocated")
            t = (self.scratch.tensor(shape, vt.F16, raw) if dtype == vt.F16
                 else self.scratch.tensor(shape, raw))
        else:
            mem = self._arena_for(len(raw))
            t = (mem.tensor(shape, vt.F16, raw) if dtype == vt.F16
                 else mem.tensor(shape, raw))
        self.t[name] = t
        return t

    def put(self, name, arr, dtype=vt.F16, scratch=False):
        """Upload a numpy array (PT row-major) as a device tensor under ``name``."""
        arr = np.ascontiguousarray(arr)
        raw = arr.astype(np.float16).tobytes() if dtype == vt.F16 else arr.astype(np.float32).tobytes()
        return self.put_bytes(name, list(arr.shape), dtype, raw, scratch=scratch)

    def put_tensor(self, name, tensor):
        self.t[name] = tensor
        return tensor

    def __getitem__(self, name):
        return self.t[name]

    def __contains__(self, name):
        return name in self.t

    def get(self, name, default=None):
        return self.t.get(name, default)


def load_gguf_weights(device, path, arena_bytes=1_500_000_000, scratch_bytes=0):
    """Load every tensor of a GGUF file into a DeviceWeights map.

    ``vt.GgufFile`` spreads its device arenas automatically (a single Vulkan buffer is
    capped at 2 GiB), keeps each tensor's stored type (F16 / F32) and copies straight from
    the file, so this is the standard load path for the ported models.
    """
    file = vt.GgufFile(str(path), device, int(arena_bytes))
    w = DeviceWeights(device, None, scratch_bytes=scratch_bytes)
    for name in file.names():
        w.put_tensor(name, file.tensor(name))
    w.gguf_file = file
    return w


def bytes_of(shape, dtype=vt.F16):
    n = 1
    for s in shape:
        n *= int(s)
    return n * (2 if dtype == vt.F16 else 4)


# ---------------------------------------------------------------------------
# pre-converted F16 bundle (optional fast path)
# ---------------------------------------------------------------------------

PRE_F16_VERSION = 1


def pre_f16_paths(model_dir):
    d = str(model_dir)
    return d + "/pre_f16.json", d + "/pre_f16.bin"


def load_pre_f16(device, model_dir, source_path, scratch_bytes=64 << 20):
    """Load the arena payloads from a pre-converted bundle, or return None.

    The bundle is only used when its manifest version and source fingerprint match the
    original safetensors file; it holds exactly the bytes the loader would have uploaded.
    """
    import os

    manifest_path, bin_path = pre_f16_paths(model_dir)
    if os.environ.get("ACEMUSIC_NO_PRE_F16") or not (os.path.isfile(manifest_path) and os.path.isfile(bin_path)):
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    src = os.stat(source_path)
    if manifest.get("version") != PRE_F16_VERSION or manifest.get("source_size") != src.st_size \
            or manifest.get("source_mtime_ns") != src.st_mtime_ns:
        return None
    with open(bin_path, "rb") as f:
        blob = f.read()
    w = DeviceWeights(device, None, scratch_bytes=scratch_bytes)
    for entry in manifest["tensors"]:
        name, shape, dtype, off, n = entry["name"], entry["shape"], entry["dtype"], entry["offset"], entry["nbytes"]
        w.put_bytes(name, shape, vt.F16 if dtype == "F16" else vt.F32, blob[off:off + n])
    return w


def save_pre_f16(model_dir, source_path, entries):
    """Write the recorded payloads of a DeviceWeights(record=...) into the bundle."""
    import os

    manifest_path, bin_path = pre_f16_paths(model_dir)
    src = os.stat(source_path)
    offsets = []
    with open(bin_path, "wb") as f:
        for name, shape, dtype, raw in entries:
            off = f.tell()
            f.write(raw)
            offsets.append({"name": name, "shape": list(shape), "dtype": dtype, "offset": off, "nbytes": len(raw)})
    manifest = {
        "version": PRE_F16_VERSION,
        "source_path": str(source_path),
        "source_size": src.st_size,
        "source_mtime_ns": src.st_mtime_ns,
        "tensors": offsets,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return sum(e["nbytes"] for e in offsets)
