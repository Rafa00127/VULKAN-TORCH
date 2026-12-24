"""Streaming safetensors + CAM++ -> single-file self-contained GGUF converter for Ming-3.0-tts-tiny.

Packs:
  - Full ``config.json`` (``ming3_tts.config_json``) and ``tokenizer.json`` (``ming3_tts.tokenizer_json``) in GGUF metadata
  - Native VulkanTorch CAM++ speaker encoder weights (``campplus.*``, extracted directly from ``campplus.onnx``)
  - Packed 3D MoE experts ``[128, out, in]`` ready for ``vt.mul_mat_id``
  - Strict F32 for norms, biases, router gates, KDA states, short convs, and tiny heads
  - Drops unused text ``model.lm_head.weight`` by default (optional ``--keep-lm-head``)

Streams directly to disk (< 1 GB peak RAM). Zero ``--model-dir`` or ``onnxruntime`` needed at inference!

Presets:
  - ``q8_0``     (default): Q8_0 backbone + F16 small modules (Flow/Aggregator/AudioVAE/CAM++)
  - ``q8_0_all``: Q8_0 everywhere divisible by 32 (incl. Flow-DiT & Aggregator; F16 fallback for non-32 dims)
  - ``q6_k``    : Q6_K MoE experts + Q8_0 rest of backbone + F16 small modules
  - ``q4_k``    : Q4_K MoE experts + Q8_0 rest of backbone + F16 small modules
  - ``f16``     : F16 all matrices + F32 norms/biases/gates/KDA states
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import gguf
from gguf import GGMLQuantizationType, GGUFWriter, quantize
import numpy as np
from safetensors import safe_open


_EXPERT_RE = re.compile(
    r"^(model\.model\.layers\.(\d+)\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)

_PRESETS = {
    "q8_0": {
        "expert": GGMLQuantizationType.Q8_0,
        "backbone": GGMLQuantizationType.Q8_0,
        "small": GGMLQuantizationType.F16,
    },
    "q8_0_all": {
        "expert": GGMLQuantizationType.Q8_0,
        "backbone": GGMLQuantizationType.Q8_0,
        "small": GGMLQuantizationType.Q8_0,
    },
    "q6_k": {
        "expert": GGMLQuantizationType.Q6_K,
        "backbone": GGMLQuantizationType.Q8_0,
        "small": GGMLQuantizationType.F16,
    },
    "q4_k": {
        "expert": GGMLQuantizationType.Q4_K,
        "backbone": GGMLQuantizationType.Q8_0,
        "small": GGMLQuantizationType.F16,
    },
    "f16": {
        "expert": GGMLQuantizationType.F16,
        "backbone": GGMLQuantizationType.F16,
        "small": GGMLQuantizationType.F16,
    },
}

_BLOCK_ALIGN = {
    GGMLQuantizationType.Q8_0: 32,
    GGMLQuantizationType.Q6_K: 256,
    GGMLQuantizationType.Q4_K: 256,
    GGMLQuantizationType.F16: 1,
    GGMLQuantizationType.F32: 1,
}


# ---- Pure-Python ONNX protobuf reader for campplus.onnx (zero `onnx` dependency) ----

def _pb_varint(buf: bytes, i: int) -> Tuple[int, int]:
    r, s = 0, 0
    while True:
        v = buf[i]
        i += 1
        r |= (v & 0x7F) << s
        if not (v & 0x80):
            return r, i
        s += 7


def _pb_fields(buf: bytes):
    i, n = 0, len(buf)
    while i < n:
        tag, i = _pb_varint(buf, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _pb_varint(buf, i)
        elif wt == 2:
            l, i = _pb_varint(buf, i)
            v = buf[i : i + l]
            i += l
        elif wt == 5:
            v = buf[i : i + 4]
            i += 4
        elif wt == 1:
            v = buf[i : i + 8]
            i += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        yield fn, wt, v


def _pb_tensor_proto(buf: bytes) -> Tuple[str, np.ndarray]:
    dims: List[int] = []
    dtype = 0
    name = ""
    raw_data = b""
    float_data: List[float] = []
    for fn, wt, v in _pb_fields(buf):
        if fn == 1 and wt == 0:
            dims.append(v)
        elif fn == 1 and wt == 2:
            j = 0
            while j < len(v):
                d, j = _pb_varint(v, j)
                dims.append(d)
        elif fn == 2:
            dtype = v
        elif fn == 4:
            if wt == 2:
                float_data.extend(np.frombuffer(v, dtype=np.float32).tolist())
            elif wt == 5:
                float_data.append(struct.unpack("<f", v)[0])
        elif fn == 8:
            name = v.decode("utf-8")
        elif fn == 9:
            raw_data = v
    if dtype == 1:  # FLOAT
        arr = np.frombuffer(raw_data, dtype=np.float32).copy() if raw_data else np.array(float_data, dtype=np.float32)
    elif dtype == 7:  # INT64
        arr = np.frombuffer(raw_data, dtype=np.int64).copy() if raw_data else np.array([], dtype=np.int64)
    else:
        arr = np.frombuffer(raw_data, dtype=np.uint8).copy()
    if dims and arr.size == int(np.prod(dims)):
        arr = arr.reshape(dims)
    return name, arr


def _canonical_campplus_node(node_name: str) -> str:
    """Convert ONNX node name like '/head/layer1/layer1.0/conv1/Conv' -> 'head.layer1.0.conv1'."""
    parts = [p for p in node_name.strip("/").split("/") if p]
    if parts and parts[-1] in ("Conv", "BatchNormalization"):
        parts = parts[:-1]
    out: List[str] = []
    for p in parts:
        # Collapse duplicate parent prefix e.g. ['layer1', 'layer1.0'] -> ['layer1.0']
        if out and p.startswith(out[-1] + "."):
            out[-1] = p
        else:
            out.append(p)
    return ".".join(out)


def _extract_campplus_tensors(onnx_path: Path) -> Dict[str, Tuple[np.ndarray, GGMLQuantizationType]]:
    """Parse ``campplus.onnx`` and return canonical ``campplus.*`` tensors ready for GGUF."""
    data = onnx_path.read_bytes()
    graph_buf = next(v for fn, wt, v in _pb_fields(data) if fn == 7)

    inits: Dict[str, np.ndarray] = {}
    nodes: List[Tuple[str, str, List[str]]] = []
    for fn, wt, v in _pb_fields(graph_buf):
        if fn == 5:  # initializer
            name, arr = _pb_tensor_proto(v)
            inits[name] = arr
        elif fn == 1:  # node
            op, nname, ins = "", "", []
            for f2, w2, v2 in _pb_fields(v):
                if f2 == 1:
                    ins.append(v2.decode("utf-8"))
                elif f2 == 3:
                    nname = v2.decode("utf-8")
                elif f2 == 4:
                    op = v2.decode("utf-8")
            if op in ("Conv", "BatchNormalization"):
                nodes.append((op, nname, ins))

    out: Dict[str, Tuple[np.ndarray, GGMLQuantizationType]] = {}
    for op, nname, ins in nodes:
        cname = _canonical_campplus_node(nname)
        if op == "Conv":
            w = inits[ins[1]].astype(np.float32)
            b = inits[ins[2]].astype(np.float32) if len(ins) > 2 else None
            if cname == "xvector.dense.linear":
                # Pre-split [192, 1024, 1] -> weight_mean [192, 512] + weight_std [192, 512] F32
                w2d = w.reshape(w.shape[0], w.shape[1])
                half = w2d.shape[1] // 2
                out["campplus.xvector.dense.weight_mean"] = (np.ascontiguousarray(w2d[:, :half]), GGMLQuantizationType.F32)
                out["campplus.xvector.dense.weight_std"] = (np.ascontiguousarray(w2d[:, half:]), GGMLQuantizationType.F32)
            else:
                out[f"campplus.{cname}.weight"] = (w, GGMLQuantizationType.F16)
                if b is not None:
                    # 4D [1, C, 1, 1] for head Conv2d, 2D [1, C] for xvector Conv1d
                    b_shaped = b.reshape(1, -1, 1, 1) if w.ndim == 4 else b.reshape(1, -1)
                    out[f"campplus.{cname}.bias"] = (b_shaped, GGMLQuantizationType.F32)
        elif op == "BatchNormalization":
            # ins = [x, scale, B, input_mean, input_var]
            mu = inits[ins[3]].astype(np.float64)
            var = inits[ins[4]].astype(np.float64)
            gamma = inits[ins[1]].astype(np.float64) if ins[1] in inits else np.ones_like(mu)
            beta = inits[ins[2]].astype(np.float64) if ins[2] in inits else np.zeros_like(mu)
            scale = (gamma / np.sqrt(var + 1e-5)).astype(np.float32).reshape(1, -1)
            shift = (beta - mu * scale.reshape(-1)).astype(np.float32).reshape(1, -1)
            out[f"campplus.{cname}.scale"] = (scale, GGMLQuantizationType.F32)
            out[f"campplus.{cname}.shift"] = (shift, GGMLQuantizationType.F32)

    return out


# ---- Quantization policy ----

def _choose_qtype(name: str, shape: Tuple[int, ...], preset: Dict[str, GGMLQuantizationType]) -> GGMLQuantizationType:
    if len(shape) <= 1:
        return GGMLQuantizationType.F32
    if (
        name.endswith(".mlp.gate.weight")
        or name.endswith("_conv1d.weight")
        or name.startswith("stop_head.")
        or name.startswith("spk_head.")
        or name.endswith(".cls_embed")
        or name.endswith(".word_embedder.weight")
        or name.endswith(".embed_tokens.weight")
    ):
        return GGMLQuantizationType.F32

    if ".mlp.experts." in name:
        want = preset["expert"]
    elif name.startswith("model."):
        want = preset["backbone"]
    else:
        want = preset["small"]

    align = _BLOCK_ALIGN[want]
    if shape[-1] % align != 0:
        return GGMLQuantizationType.F16
    return want


def _quantized_byte_shape(shape: Tuple[int, ...], qtype: GGMLQuantizationType) -> Tuple[Tuple[int, ...], np.dtype, int]:
    if qtype == GGMLQuantizationType.F32:
        nbytes = int(np.prod(shape)) * 4
        return shape, np.dtype(np.float32), nbytes
    if qtype == GGMLQuantizationType.F16:
        nbytes = int(np.prod(shape)) * 2
        return shape, np.dtype(np.float16), nbytes
    blk, tsize = gguf.GGML_QUANT_SIZES[qtype]
    assert shape[-1] % blk == 0, f"shape {shape} not divisible by {blk} for {qtype}"
    bshape = (*shape[:-1], (shape[-1] // blk) * tsize)
    nbytes = int(np.prod(bshape))
    return bshape, np.dtype(np.uint8), nbytes


def _encode_array(arr_f32: np.ndarray, qtype: GGMLQuantizationType) -> np.ndarray:
    arr_f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if qtype == GGMLQuantizationType.F32:
        return arr_f32
    if qtype == GGMLQuantizationType.F16:
        return np.ascontiguousarray(arr_f32.astype(np.float16))
    return np.ascontiguousarray(quantize(arr_f32, qtype))


def convert(model_dir: Path, out_path: Path, preset_name: str = "q8_0", keep_lm_head: bool = False) -> None:
    t0 = time.perf_counter()
    preset = _PRESETS[preset_name]
    config_path = model_dir / "config.json"
    tokenizer_path = model_dir / "tokenizer.json"
    campplus_path = model_dir / "campplus.onnx"
    index_path = model_dir / "model.safetensors.index.json"

    config_text = config_path.read_text(encoding="utf-8")
    config = json.loads(config_text)
    tokenizer_text = tokenizer_path.read_text(encoding="utf-8")
    weight_map: Dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    num_experts = int(config["llm_config"]["num_experts"])

    # Pass 1: inspect shapes from safetensors headers (0 weight I/O) and plan output tensors.
    raw_shapes: Dict[str, Tuple[int, ...]] = {}
    shard_keys: Dict[str, List[str]] = defaultdict(list)
    for k, sh in weight_map.items():
        shard_keys[sh].append(k)

    for sh, ks in sorted(shard_keys.items()):
        with safe_open(str(model_dir / sh), framework="pt") as f:
            for k in ks:
                raw_shapes[k] = tuple(f.get_slice(k).get_shape())

    expert_groups: Dict[Tuple[str, str], Dict[int, str]] = defaultdict(dict)
    regular_keys: List[str] = []
    skipped_keys: List[str] = []

    for k in sorted(weight_map.keys()):
        if k == "model.lm_head.weight" and not keep_lm_head:
            skipped_keys.append(k)
            continue
        m = _EXPERT_RE.match(k)
        if m:
            mlp_prefix, _layer_s, exp_idx_s, proj = m.groups()
            expert_groups[(mlp_prefix, proj)][int(exp_idx_s)] = k
        else:
            regular_keys.append(k)

    # Extract CAM++ speaker encoder weights from campplus.onnx if present
    camp_tensors: Dict[str, Tuple[np.ndarray, GGMLQuantizationType]] = {}
    if campplus_path.is_file():
        camp_tensors = _extract_campplus_tensors(campplus_path)

    # Plan ordered list of output entries: (out_name, shape, qtype, kind, meta)
    plan: List[Tuple[str, Tuple[int, ...], GGMLQuantizationType, str, object]] = []

    for k in regular_keys:
        shape = raw_shapes[k]
        out_shape = (1, shape[-1]) if k == "audio.encoder.cls_embed" else shape
        qtype = _choose_qtype(k, out_shape, preset)
        plan.append((k, out_shape, qtype, "regular", k))

    for (mlp_prefix, proj), idx_map in sorted(expert_groups.items()):
        assert len(idx_map) == num_experts, f"{mlp_prefix}.{proj}: got {len(idx_map)} experts, expected {num_experts}"
        first_shape = raw_shapes[idx_map[0]]
        packed_shape = (num_experts, *first_shape)
        out_name = f"{mlp_prefix}.experts.{proj}.weight"
        qtype = _choose_qtype(out_name, packed_shape, preset)
        plan.append((out_name, packed_shape, qtype, "experts", [idx_map[i] for i in range(num_experts)]))

    for ck in sorted(camp_tensors.keys()):
        arr, qt = camp_tensors[ck]
        plan.append((ck, tuple(arr.shape), qt, "inline", arr))

    print(
        f"[convert] preset={preset_name} keep_lm_head={keep_lm_head} "
        f"tensors={len(plan)} (packed {len(expert_groups)}x{num_experts} experts, "
        f"campplus={len(camp_tensors)}, skipped={len(skipped_keys)})",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), arch="ming3_tts")
    writer.add_string("ming3_tts.preset", preset_name)
    writer.add_string("ming3_tts.config_json", json.dumps(config, separators=(",", ":")))
    writer.add_string("ming3_tts.tokenizer_json", tokenizer_text)

    type_counts: Dict[str, int] = defaultdict(int)
    type_bytes: Dict[str, int] = defaultdict(int)
    for out_name, out_shape, qtype, _kind, _meta in plan:
        bshape, np_dt, nbytes = _quantized_byte_shape(out_shape, qtype)
        writer.add_tensor_info(
            out_name,
            bshape,
            np_dt,
            nbytes,
            raw_dtype=qtype if qtype not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16) else None,
        )
        type_counts[qtype.name] += 1
        type_bytes[qtype.name] += nbytes

    total_bytes = sum(type_bytes.values())
    print(f"[convert] planned total weight bytes: {total_bytes / 1e9:.3f} GB (+ ~{len(tokenizer_text)/1e6:.1f} MB tokenizer metadata)", flush=True)
    for qt in sorted(type_counts):
        print(f"  {qt:6s}: {type_counts[qt]:4d} tensors, {type_bytes[qt] / 1e6:8.1f} MB", flush=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    assert writer.fout is not None
    writer.write_padding(writer.fout[0], writer.fout[0].tell())

    open_shards = {sh: safe_open(str(model_dir / sh), framework="pt") for sh in sorted(shard_keys.keys())}
    try:
        done = 0
        for out_name, out_shape, qtype, kind, meta in plan:
            if kind == "regular":
                k = str(meta)
                t = open_shards[weight_map[k]].get_tensor(k)
                arr = t.float().numpy()
                if arr.shape != out_shape:
                    arr = arr.reshape(out_shape)
                enc = _encode_array(arr, qtype)
            elif kind == "experts":
                keys_list: List[str] = meta  # type: ignore[assignment]
                bshape, np_dt, _ = _quantized_byte_shape(out_shape, qtype)
                enc = np.empty(bshape, dtype=np_dt)
                for ei, ek in enumerate(keys_list):
                    t = open_shards[weight_map[ek]].get_tensor(ek)
                    enc[ei] = _encode_array(t.float().numpy(), qtype)
            else:
                enc = _encode_array(meta, qtype)  # type: ignore[arg-type]
            writer.write_tensor_data(enc)
            done += 1
            if done % 200 == 0 or done == len(plan):
                elapsed = time.perf_counter() - t0
                print(f"  [{done:4d}/{len(plan)}] {elapsed:5.1f}s  last={out_name} ({qtype.name})", flush=True)
    finally:
        writer.close()

    elapsed = time.perf_counter() - t0
    fsize = out_path.stat().st_size
    print(f"[convert] DONE: {out_path} ({fsize / 1e9:.3f} GB) in {elapsed:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Ming-3.0-tts-tiny to self-contained single-file GGUF")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"D:\ProgrammingStuff\TensorLibrary\model\ming-tiny\Ming-3.0-tts-tiny"),
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--preset", choices=sorted(_PRESETS.keys()), default="q8_0")
    ap.add_argument("--keep-lm-head", action="store_true")
    args = ap.parse_args()

    out = args.out or (args.model_dir.parent / f"ming-3.0-tts-tiny-{args.preset}.gguf")
    convert(args.model_dir, out, preset_name=args.preset, keep_lm_head=args.keep_lm_head)


if __name__ == "__main__":
    main()
