"""Load Cohere Transcribe 2.0 weights into vulkantorch device Memory.

The official checkpoint stores BF16 tensors with NeMo-style names (`encoder.*`,
`transf_decoder._decoder.*`, `aux_ctc.*`). `iter_tensors` maps only what the
encoder + decoder + alignment path needs to short keys, applying:

  * matrix weights (ndim >= 2) are tagged "mat": the device loader stores them
    F16 (default) or F32 (`dtype=`); 1D tensors (norm weights, biases, ...) are
    tagged "f32" so elementwise ops/broadcast stay exact;
  * `pointwise_conv1` is split into its two GLU halves (a, b) so the runtime
    GLU needs no channel slicing;
  * BatchNorm1d eval stats are folded into (scale, shift):
        scale = weight / sqrt(running_var + 1e-5)
        shift = bias - running_mean * scale
  * `aux_ctc.*` (word timestamp / boundary heads) are always F32 (transformers
    keeps `alignment_head` in fp32 even for bf16 checkpoints);
    `preprocessor.featurizer.*` is skipped.

The same mapping feeds `tools/convert/convert_cohere_asr_to_gguf.py`, which
writes a GGUF with these exact keys/types; `CohereAsrWeights.from_gguf` loads
that file through `mt.GgufFile` without any host-side BF16 -> F16 conversion.
"""

from __future__ import annotations

import json
import struct

import numpy as np

import vulkantorch as mt

BN_EPS = 1e-5
GGUF_NAME = "cohere-transcribe-2.0.f16.gguf"


class Safetensors:
    """Minimal read-only safetensors reader (BF16-aware, no torch needed)."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n).decode("utf-8"))
        self.data_start = 8 + n
        self._mm = np.memmap(path, dtype=np.uint8, mode="r")

    def info(self, name):
        e = self.header[name]
        return e["dtype"], e["shape"], e["data_offsets"]

    def names(self):
        return [k for k in self.header if k != "__metadata__"]

    def raw(self, name):
        e = self.header[name]
        a, b = e["data_offsets"]
        return memoryview(self._mm)[self.data_start + a:self.data_start + b], e["dtype"], e["shape"]

    def f32(self, name):
        raw, dt, shape = self.raw(name)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype="<f4")
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        return arr.reshape(shape)


def iter_tensors(st):
    """Yield (name, f32_array, kind) for every runtime weight.

    kind is "mat" (matrix weight: F16/F32 per loader dtype) or "f32" (norms,
    biases, folded BatchNorm affines, alignment heads: always F32).
    """
    src_names = set(st.names())

    def need(src):
        if src not in src_names:
            raise KeyError(f"missing checkpoint tensor: {src}")
        return st.f32(src)

    def emit_mat(name, src):
        return (name, need(src), "mat")

    def emit_1d(name, src):
        return (name, need(src), "f32")

    def emit_f32(name, arr):
        return (name, np.asarray(arr, dtype=np.float32), "f32")

    P = "encoder.pre_encode."
    # subsampler conv stack: layers 0,2,3,5,6
    for i in (0, 2, 3, 5, 6):
        yield emit_mat(f"pre.{i}.w", f"{P}conv.{i}.weight")
        yield emit_1d(f"pre.{i}.b", f"{P}conv.{i}.bias")
    yield emit_mat("pre.out.w", f"{P}out.weight")
    yield emit_1d("pre.out.b", f"{P}out.bias")

    for L in range(48):
        src = f"encoder.layers.{L}."
        d = f"e{L}."
        # --- self attention
        yield emit_mat(d + "attn.q.w", src + "self_attn.linear_q.weight")
        yield emit_mat(d + "attn.k.w", src + "self_attn.linear_k.weight")
        yield emit_mat(d + "attn.v.w", src + "self_attn.linear_v.weight")
        yield emit_mat(d + "attn.o.w", src + "self_attn.linear_out.weight")
        yield emit_1d(d + "attn.o.b", src + "self_attn.linear_out.bias")
        yield emit_1d(d + "attn.qn", src + "self_attn.q_norm.weight")
        yield emit_1d(d + "attn.kn", src + "self_attn.k_norm.weight")
        # --- conformer conv module
        pw1w = need(src + "conv.pointwise_conv1.weight")   # [2560,1280,1]
        pw1b = need(src + "conv.pointwise_conv1.bias")     # [2560]
        C = pw1w.shape[0] // 2
        yield (d + "conv.pw1a.w", pw1w[:C], "mat")
        yield (d + "conv.pw1a.b", pw1b[:C], "f32")
        yield (d + "conv.pw1b.w", pw1w[C:], "mat")
        yield (d + "conv.pw1b.b", pw1b[C:], "f32")
        yield emit_mat(d + "conv.pw2.w", src + "conv.pointwise_conv2.weight")
        yield emit_1d(d + "conv.pw2.b", src + "conv.pointwise_conv2.bias")
        yield emit_mat(d + "conv.dw.w", src + "conv.depthwise_conv.weight")
        yield emit_1d(d + "conv.dw.b", src + "conv.depthwise_conv.bias")
        # BatchNorm1d eval -> affine (scale, shift)
        bn = src + "conv.batch_norm."
        gamma = need(bn + "weight")
        beta = need(bn + "bias")
        mean = need(bn + "running_mean")
        var = need(bn + "running_var")
        scale = gamma / np.sqrt(var + BN_EPS)
        shift = beta - mean * scale
        yield emit_f32(d + "conv.bn.scale", scale)
        yield emit_f32(d + "conv.bn.shift", shift)
        # --- feed forwards (SwiGLU, all biased)
        for k in (1, 2):
            fp = src + f"feed_forward{k}."
            dp = d + f"ff{k}."
            yield emit_mat(dp + "gate.w", fp + "gate_proj.weight")
            yield emit_1d(dp + "gate.b", fp + "gate_proj.bias")
            yield emit_mat(dp + "up.w", fp + "up_proj.weight")
            yield emit_1d(dp + "up.b", fp + "up_proj.bias")
            yield emit_mat(dp + "down.w", fp + "down_proj.weight")
            yield emit_1d(dp + "down.b", fp + "down_proj.bias")
        # --- RMSNorms
        yield emit_1d(d + "n.ff1", src + "norm_feed_forward1.weight")
        yield emit_1d(d + "n.att", src + "norm_self_att.weight")
        yield emit_1d(d + "n.conv", src + "norm_conv.weight")
        yield emit_1d(d + "n.ff2", src + "norm_feed_forward2.weight")

    yield emit_1d("enc.norm", "encoder.final_norm.weight")

    # ------------------------------------------------------------- decoder
    D = "transf_decoder._decoder."
    yield emit_mat("d.embed", D + "embedding.token_embedding.weight")
    yield emit_mat("d.bridge", D + "encoder_bridge.weight")
    yield emit_1d("d.norm", D + "final_norm.weight")
    for L in range(8):
        src = D + f"layers.{L}."
        d = f"d{L}."
        # self-attention (causal GQA; 8 q heads, 4 kv heads)
        sa = src + "self_attention."
        for proj, tag in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
            yield emit_mat(d + f"sa.{tag}.w", sa + proj + ".weight")
        yield emit_1d(d + "sa.qn", sa + "q_norm.weight")
        yield emit_1d(d + "sa.kn", sa + "k_norm.weight")
        # cross-attention (8/8 heads, no rope)
        ca = src + "cross_attention."
        for proj, tag in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
            yield emit_mat(d + f"ca.{tag}.w", ca + proj + ".weight")
        yield emit_1d(d + "ca.qn", ca + "q_norm.weight")
        yield emit_1d(d + "ca.kn", ca + "k_norm.weight")
        # swiglu ffn (no biases)
        ff = src + "ffn."
        yield emit_mat(d + "ff.gate.w", ff + "gate_proj.weight")
        yield emit_mat(d + "ff.up.w", ff + "up_proj.weight")
        yield emit_mat(d + "ff.down.w", ff + "down_proj.weight")
        # norms
        yield emit_1d(d + "n.self", src + "self_norm.weight")
        yield emit_1d(d + "n.cross", src + "cross_norm.weight")
        yield emit_1d(d + "n.ff", src + "ffn_norm.weight")

    # ------------------------------------------------------ alignment heads
    # Kept in F32: transformers' _keep_in_fp32_modules_strict = ["alignment_head"].
    A = "aux_ctc."
    ts_w = need(A + "heads.8.net.1.weight")     # [14965,1280,1] Conv1d k=1
    yield emit_f32("align.ts.w", ts_w.reshape(ts_w.shape[0], ts_w.shape[1]))
    yield emit_f32("align.ts.b", need(A + "heads.8.net.1.bias"))
    yield emit_f32("align.enc_proj.w", need(A + "boundary_head.enc_proj.weight"))
    yield emit_f32("align.enc_proj.b", need(A + "boundary_head.enc_proj.bias"))
    yield emit_f32("align.sub", need(A + "boundary_head.sub"))
    yield emit_f32("align.mel_proj.w", need(A + "boundary_head.mel_proj.weight"))
    yield emit_f32("align.mel_proj.b", need(A + "boundary_head.mel_proj.bias"))
    for i in range(4):
        b = A + f"boundary_head.blocks.{i}."
        p = f"align.blk{i}."
        yield emit_f32(p + "norm.w", need(b + "norm.weight"))
        yield emit_f32(p + "norm.b", need(b + "norm.bias"))
        yield emit_f32(p + "conv.w", need(b + "conv.weight"))
        yield emit_f32(p + "conv.b", need(b + "conv.bias"))
        yield emit_f32(p + "pw.w", need(b + "pw.weight"))
        yield emit_f32(p + "pw.b", need(b + "pw.bias"))
    yield emit_f32("align.out.w", need(A + "boundary_head.out.weight"))
    yield emit_f32("align.out.b", need(A + "boundary_head.out.bias"))


class _DeviceArena:
    """Upload tensors into device Memory blocks, starting a new block before one fills.

    A single ggml backend buffer is limited by the Vulkan driver's
    maxMemoryAllocationSize (~2 GiB on the RX 7900 XTX), so the ~4.3 GB (f16) /
    ~8.6 GB (f32) weight set must be spread over several Memory objects.
    """

    CHUNK = 1 << 30  # 1 GiB per block (well under the ~2 GiB allocation limit)

    def __init__(self, device):
        self.device = device
        self.mems = []
        self.mem = None
        self.cap = 0
        self.used = 0

    def put(self, arr, ggml_type, fmt):
        a = np.ascontiguousarray(arr, dtype=fmt)
        nbytes = a.nbytes
        need = (nbytes + 15) & ~15
        if self.mem is None or self.used + need > self.cap:
            size = max(self.CHUNK, ((need + (1 << 20) + 15) & ~15))
            self.mem = mt.Memory(self.device, size)
            self.mems.append(self.mem)
            self.cap = size
            self.used = 0
        self.used += need
        return self.mem.tensor(list(a.shape), ggml_type, a.tobytes())


class CohereAsrWeights:
    def __init__(self, path, device, dtype="f16", verbose: bool = False):
        """Load the official model.safetensors (BF16 checkpoint)."""
        if dtype not in ("f16", "f32"):
            raise ValueError(f"dtype must be 'f16' or 'f32', got {dtype!r}")
        self.dtype = dtype
        self.mat_fmt = np.float16 if dtype == "f16" else np.float32
        self.mat_ggml = mt.F16 if dtype == "f16" else mt.F32
        self.file = None

        st = Safetensors(path)
        self.arena = _DeviceArena(device)
        self.w = {}
        self._load(st)
        st.f.close()
        if verbose:
            self._print_info(device, dtype)

    @classmethod
    def from_gguf(cls, path, device, verbose: bool = False):
        """Load a converted GGUF (see tools/convert/convert_cohere_asr_to_gguf.py).

        Tensor names, shapes and dtypes (F16 matrices, F32 1D + alignment
        heads) are the ones `iter_tensors` produces, so the runtime sees the
        exact same weights as the f16 safetensors path -- but tensors are
        copied straight from the file into device memory (no per-tensor
        host-side BF16 -> F16 conversion).
        """
        self = cls.__new__(cls)
        self.dtype = "f16"
        self.mat_fmt = np.float16
        self.mat_ggml = mt.F16
        self.arena = None
        self.file = mt.GgufFile(path, device, _DeviceArena.CHUNK)
        self.w = {name: self.file.tensor(name) for name in self.file.names()}
        if verbose:
            self._print_info(device, "f16 gguf")
        return self

    def _print_info(self, device, label):
        tot = sum(t.numel * (2 if t.dtype == mt.F16 else 4) for t in self.w.values())
        nblocks = len(self.arena.mems) if self.arena is not None else "gguf"
        print(f"[weights] {len(self.w)} tensors, {tot / (1 << 30):.2f} GiB on device ({label}, "
              f"{nblocks} blocks)")

    # ---------------------------------------------------------------- loading
    def _put(self, name, arr, ggml_type=None, fmt=None):
        if ggml_type is None:
            ggml_type = self.mat_ggml
        if fmt is None:
            fmt = self.mat_fmt
        self.w[name] = self.arena.put(arr, ggml_type, fmt)

    def _put1d(self, name, arr):
        self._put(name, arr, mt.F32, np.float32)

    def _put_mat(self, name, arr):
        self._put(name, arr, self.mat_ggml, self.mat_fmt)

    def _put_f32(self, name, arr):
        self._put(name, arr, mt.F32, np.float32)

    def _load(self, st):
        for name, arr, kind in iter_tensors(st):
            if kind == "f32":
                self._put_f32(name, arr)
            else:
                self._put_mat(name, arr)

    def __getitem__(self, name):
        return self.w[name]

    def __len__(self):
        return len(self.w)
