"""Load Cohere Transcribe 2.0 safetensors weights into vulkantorch device Memory.

The checkpoint stores BF16 tensors with NeMo-style names (`encoder.*`,
`transf_decoder._decoder.*`, `aux_ctc.*`). We keep only what the encoder +
decoder transcription path needs, remap names to short keys, and:

  * matrix weights (ndim >= 2) -> F16 (default) or F32 (`dtype=`); 1D tensors
    (norm weights, biases, ...) stay F32 so elementwise ops/broadcast are exact;
  * `pointwise_conv1` is split into its two GLU halves (a, b) at load time so
    the runtime GLU needs no channel slicing;
  * BatchNorm1d eval stats are folded into (scale, shift) at load time:
        scale = weight / sqrt(running_var + 1e-5)
        shift = bias - running_mean * scale
  * `aux_ctc.*` (word timestamp / boundary heads) are loaded in F32 for the
    word-timestamps feature (transformers keeps `alignment_head` in fp32 even
    for bf16 checkpoints); `preprocessor.featurizer.*` is skipped.
"""

from __future__ import annotations

import json
import struct

import numpy as np

import vulkantorch as mt

BN_EPS = 1e-5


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
        if dtype not in ("f16", "f32"):
            raise ValueError(f"dtype must be 'f16' or 'f32', got {dtype!r}")
        self.dtype = dtype
        self.mat_fmt = np.float16 if dtype == "f16" else np.float32
        self.mat_ggml = mt.F16 if dtype == "f16" else mt.F32

        st = Safetensors(path)
        self.src_names = set(st.names())

        self.arena = _DeviceArena(device)
        self.w = {}
        self._load(st)
        st.f.close()
        if verbose:
            tot = sum(t.numel * (2 if t.dtype == mt.F16 else 4) for t in self.w.values())
            print(f"[weights] {len(self.w)} tensors, {tot / (1 << 30):.2f} GiB on device ({dtype}, "
                  f"{len(self.arena.mems)} blocks)")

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

    def _need(self, st, src):
        if src not in self.src_names:
            raise KeyError(f"missing checkpoint tensor: {src}")
        return st.f32(src)

    def _load(self, st):
        P = "encoder.pre_encode."
        # subsampler conv stack: layers 0,2,3,5,6
        for i in (0, 2, 3, 5, 6):
            self._put_mat(f"pre.{i}.w", self._need(st, f"{P}conv.{i}.weight"))
            self._put1d(f"pre.{i}.b", self._need(st, f"{P}conv.{i}.bias"))
        self._put_mat("pre.out.w", self._need(st, f"{P}out.weight"))
        self._put1d("pre.out.b", self._need(st, f"{P}out.bias"))

        for L in range(48):
            src = f"encoder.layers.{L}."
            d = f"e{L}."
            # --- self attention
            self._put_mat(d + "attn.q.w", self._need(st, src + "self_attn.linear_q.weight"))
            self._put_mat(d + "attn.k.w", self._need(st, src + "self_attn.linear_k.weight"))
            self._put_mat(d + "attn.v.w", self._need(st, src + "self_attn.linear_v.weight"))
            self._put_mat(d + "attn.o.w", self._need(st, src + "self_attn.linear_out.weight"))
            self._put1d(d + "attn.o.b", self._need(st, src + "self_attn.linear_out.bias"))
            self._put1d(d + "attn.qn", self._need(st, src + "self_attn.q_norm.weight"))
            self._put1d(d + "attn.kn", self._need(st, src + "self_attn.k_norm.weight"))
            # --- conformer conv module
            pw1w = self._need(st, src + "conv.pointwise_conv1.weight")   # [2560,1280,1]
            pw1b = self._need(st, src + "conv.pointwise_conv1.bias")     # [2560]
            C = pw1w.shape[0] // 2
            self._put_mat(d + "conv.pw1a.w", pw1w[:C])
            self._put1d(d + "conv.pw1a.b", pw1b[:C])
            self._put_mat(d + "conv.pw1b.w", pw1w[C:])
            self._put1d(d + "conv.pw1b.b", pw1b[C:])
            self._put_mat(d + "conv.pw2.w", self._need(st, src + "conv.pointwise_conv2.weight"))
            self._put1d(d + "conv.pw2.b", self._need(st, src + "conv.pointwise_conv2.bias"))
            self._put_mat(d + "conv.dw.w", self._need(st, src + "conv.depthwise_conv.weight"))
            self._put1d(d + "conv.dw.b", self._need(st, src + "conv.depthwise_conv.bias"))
            # BatchNorm1d eval -> affine (scale, shift)
            bn = src + "conv.batch_norm."
            gamma = self._need(st, bn + "weight")
            beta = self._need(st, bn + "bias")
            mean = self._need(st, bn + "running_mean")
            var = self._need(st, bn + "running_var")
            scale = gamma / np.sqrt(var + BN_EPS)
            shift = beta - mean * scale
            self._put1d(d + "conv.bn.scale", scale)
            self._put1d(d + "conv.bn.shift", shift)
            # --- feed forwards (SwiGLU, all biased)
            for k in (1, 2):
                fp = src + f"feed_forward{k}."
                dp = d + f"ff{k}."
                self._put_mat(dp + "gate.w", self._need(st, fp + "gate_proj.weight"))
                self._put1d(dp + "gate.b", self._need(st, fp + "gate_proj.bias"))
                self._put_mat(dp + "up.w", self._need(st, fp + "up_proj.weight"))
                self._put1d(dp + "up.b", self._need(st, fp + "up_proj.bias"))
                self._put_mat(dp + "down.w", self._need(st, fp + "down_proj.weight"))
                self._put1d(dp + "down.b", self._need(st, fp + "down_proj.bias"))
            # --- RMSNorms
            self._put1d(d + "n.ff1", self._need(st, src + "norm_feed_forward1.weight"))
            self._put1d(d + "n.att", self._need(st, src + "norm_self_att.weight"))
            self._put1d(d + "n.conv", self._need(st, src + "norm_conv.weight"))
            self._put1d(d + "n.ff2", self._need(st, src + "norm_feed_forward2.weight"))

        self._put1d("enc.norm", self._need(st, "encoder.final_norm.weight"))

        # ------------------------------------------------------------- decoder
        D = "transf_decoder._decoder."
        self._put_mat("d.embed", self._need(st, D + "embedding.token_embedding.weight"))
        self._put_mat("d.bridge", self._need(st, D + "encoder_bridge.weight"))
        self._put1d("d.norm", self._need(st, D + "final_norm.weight"))
        for L in range(8):
            src = D + f"layers.{L}."
            d = f"d{L}."
            # self-attention (causal GQA; 8 q heads, 4 kv heads)
            sa = src + "self_attention."
            for proj, tag in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
                self._put_mat(d + f"sa.{tag}.w", self._need(st, sa + proj + ".weight"))
            self._put1d(d + "sa.qn", self._need(st, sa + "q_norm.weight"))
            self._put1d(d + "sa.kn", self._need(st, sa + "k_norm.weight"))
            # cross-attention (8/8 heads, no rope)
            ca = src + "cross_attention."
            for proj, tag in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
                self._put_mat(d + f"ca.{tag}.w", self._need(st, ca + proj + ".weight"))
            self._put1d(d + "ca.qn", self._need(st, ca + "q_norm.weight"))
            self._put1d(d + "ca.kn", self._need(st, ca + "k_norm.weight"))
            # swiglu ffn (no biases)
            ff = src + "ffn."
            self._put_mat(d + "ff.gate.w", self._need(st, ff + "gate_proj.weight"))
            self._put_mat(d + "ff.up.w", self._need(st, ff + "up_proj.weight"))
            self._put_mat(d + "ff.down.w", self._need(st, ff + "down_proj.weight"))
            # norms
            self._put1d(d + "n.self", self._need(st, src + "self_norm.weight"))
            self._put1d(d + "n.cross", self._need(st, src + "cross_norm.weight"))
            self._put1d(d + "n.ff", self._need(st, src + "ffn_norm.weight"))

        # ------------------------------------------------------ alignment heads
        # Kept in F32: transformers' _keep_in_fp32_modules_strict = ["alignment_head"].
        A = "aux_ctc."
        ts_w = self._need(st, A + "heads.8.net.1.weight")     # [14965,1280,1] Conv1d k=1
        self._put_f32("align.ts.w", ts_w.reshape(ts_w.shape[0], ts_w.shape[1]))
        self._put_f32("align.ts.b", self._need(st, A + "heads.8.net.1.bias"))
        self._put_f32("align.enc_proj.w", self._need(st, A + "boundary_head.enc_proj.weight"))
        self._put_f32("align.enc_proj.b", self._need(st, A + "boundary_head.enc_proj.bias"))
        self._put_f32("align.sub", self._need(st, A + "boundary_head.sub"))
        self._put_f32("align.mel_proj.w", self._need(st, A + "boundary_head.mel_proj.weight"))
        self._put_f32("align.mel_proj.b", self._need(st, A + "boundary_head.mel_proj.bias"))
        for i in range(4):
            b = A + f"boundary_head.blocks.{i}."
            p = f"align.blk{i}."
            self._put_f32(p + "norm.w", self._need(st, b + "norm.weight"))
            self._put_f32(p + "norm.b", self._need(st, b + "norm.bias"))
            self._put_f32(p + "conv.w", self._need(st, b + "conv.weight"))
            self._put_f32(p + "conv.b", self._need(st, b + "conv.bias"))
            self._put_f32(p + "pw.w", self._need(st, b + "pw.weight"))
            self._put_f32(p + "pw.b", self._need(st, b + "pw.bias"))
        self._put_f32("align.out.w", self._need(st, A + "boundary_head.out.weight"))
        self._put_f32("align.out.b", self._need(st, A + "boundary_head.out.bias"))

    def __getitem__(self, name):
        return self.w[name]

    def __len__(self):
        return len(self.w)
