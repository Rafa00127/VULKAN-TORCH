"""DiT: text encoders, bidirectional backbone, flow model and sampler.

Ported from the released PyTorch reference (``acemusic/backend/pytorch/dit.py``,
``dit_model.py``, ``dit_tower.py``, ``dit_sampling.py``, ``dit_noise.py``) and the
``format_condition`` text contract.

Pipeline for one song:
  condition (caption + lyrics) -> two causal Qwen3.5 text towers (hidden 1024)
  -> packed [prompt | lyric | vocal-null | time | audio] sequence through a 24-layer
     bidirectional Qwen3.5 tower (hidden 2048; odd GDN layers scan backwards;
     layers 18-23 read a 16-row learned refiner with each audio row's query)
  -> flow-match ODE (AB3, 16 forwards) on the 128-channel latent
  -> audio decoder (decoder.py) -> 48 kHz stereo.

The ggml graph node budget (16384) is smaller than a whole-song forward needs, so the
backbone is split into layer groups, each one an allocated-once graph replayed with
kernels from the PyTorch reference (``compute_static``); the host carries the hidden
state between groups.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import vulkantorch as vt

from . import qwen35 as Q
from .conditions import TRAINING_LANGUAGES, Condition, format_condition
from .tokenizer import HFTokenizer
from .weights import DeviceWeights, SafeTensors, load_pre_f16, load_gguf_weights

WINDOW_FRAMES = 768
CONTEXT_FRAMES = 256
CHUNK = 128                   # GDN chunk size used by every full-sequence tower
FRAME_RATE = 25

B1 = 4
B2 = 2


def _groups(layers, T, budget=13000):
    """Split layers into consecutive groups whose node count fits one ggml graph (16384).

    Calibrated against a vt-op counter: one chunked GDN layer costs
    ``Nc * (8 * log2(C) + 84) + 50`` nodes, an attention layer ~60.
    """
    per_gdn = _gdn_nodes(T)
    groups, start, nodes = [], 0, 0
    for i, lt in enumerate(layers):
        n = per_gdn if lt == "linear_attention" else 60
        if nodes + n > budget and i > start:
            groups.append((start, i))
            start, nodes = i, 0
        nodes += n
    groups.append((start, len(layers)))
    return groups


def _gdn_nodes(T, C=CHUNK):
    nc = (T + C - 1) // C
    return nc * (8 * int(math.ceil(math.log2(C))) + 84) + 50


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------

def _cfg_text_tower(spec):
    lt = spec.get("layer_types")
    if lt is None:
        interval = spec.get("full_attention_interval", 4)
        lt = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(int(spec["num_hidden_layers"]))]
    rope = spec.get("rope_parameters") or {}
    return Q.Cfg(
        hidden=int(spec["hidden_size"]), intermediate=int(spec["intermediate_size"]),
        heads=int(spec["num_attention_heads"]), kv_heads=int(spec["num_key_value_heads"]),
        head_dim=int(spec.get("head_dim") or int(spec["hidden_size"]) // int(spec["num_attention_heads"])),
        layer_types=tuple(lt), eps=float(spec.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope.get("rope_theta", spec.get("rope_theta", 1e7))),
        partial_rotary=float(rope.get("partial_rotary_factor", spec.get("partial_rotary_factor", 0.25))),
        lin_k_heads=int(spec.get("linear_num_key_heads", 16)), lin_v_heads=int(spec.get("linear_num_value_heads", 16)),
        lin_k_dim=int(spec.get("linear_key_head_dim", 128)), lin_v_dim=int(spec.get("linear_value_head_dim", 128)),
        conv_k=int(spec.get("linear_conv_kernel_dim", 4)), chunk=CHUNK,
    )


def _is_f16(name):
    if "refiner_key" in name or "refiner_value" in name or "refiner_scale" in name:
        return False
    return name.endswith(".weight") and "silence" not in name


def load_dit_weights(device, dit_dir, record=None):
    """Load every DiT tensor into DeviceWeights (F16 2-D matrices via LUT, F32 small).

    Uses the pre-converted F16 bundle when present; passing ``record`` rebuilds it.
    """
    dit_dir = Path(dit_dir)
    config = json.loads((dit_dir / "config.json").read_text())
    text_cfg = _cfg_text_tower(config["text_tower"])
    back_cfg = _cfg_text_tower(config["tower"])
    source = dit_dir / "weights.safetensors"
    if record is None:
        cached = load_pre_f16(device, dit_dir, source, scratch_bytes=16 << 20)
        if cached is not None:
            return cached, config, text_cfg, back_cfg
    st = SafeTensors(source)
    w = DeviceWeights(device, None, scratch_bytes=16 << 20, record=record)

    for name in st.names():
        if name in ("prompt_null_emb", "lyrics_null_emb"):
            continue
        shape = st.shape(name)
        if name == "silence_latents":
            w.put("silence", st.get(name, np.float32), vt.F32)
            continue
        if name.startswith("prompt_encoder.") or name.startswith("lyrics_encoder."):
            enc = "pe." if name.startswith("prompt_encoder.") else "le."
            rest = name.split(".", 1)[1]
            if rest.startswith("transformer.layers."):
                rest = rest[len("transformer."):]
                key = enc + rest
            elif rest in ("embed_tokens.weight", "norm.weight"):
                key = enc + rest
            else:
                raise ValueError(f"unexpected encoder tensor {name}")
            if rest.endswith(".weight") and len(shape) == 2 and not rest.endswith("norm.weight"):
                w.put_bytes(key, shape, vt.F16, st.get_f16_bytes(name))
            else:
                w.put(key, _encoder_transform(rest, st.get(name, np.float32)), vt.F32)
            continue
        if name.startswith("model.transformer.layers."):
            rest = name[len("model.transformer."):]
            li = int(rest.split(".")[1])
            ltype = back_cfg.layer_types[li]
            if rest.endswith(".refiner_key") or rest.endswith(".refiner_value"):
                heads = back_cfg.heads if ltype == "full_attention" else back_cfg.lin_v_heads
                width = back_cfg.head_dim if ltype == "full_attention" else back_cfg.lin_v_dim
                arr = np.ascontiguousarray(st.get(name, np.float32).reshape(16, heads, width).transpose(1, 0, 2))
                w.put(rest, arr, vt.F32)
            elif rest.endswith(".refiner_scale"):
                arr = st.get(name, np.float32)
                w.put(rest + ".scalar", np.asarray([float(arr.reshape(-1)[0])], np.float32), vt.F32)
            elif rest.endswith(".weight") and len(shape) == 2:
                w.put_bytes(rest, shape, vt.F16, st.get_f16_bytes(name))
            else:
                w.put(rest, _encoder_transform(rest, st.get(name, np.float32)), vt.F32)
            continue
        if name.startswith("model."):
            rest = name[len("model."):]
            if rest == "proj_in.weight":
                w.put_bytes("model.proj_in.weight", [shape[0], shape[1]], vt.F16, st.get_f16_bytes(name))
            elif rest == "proj_out.weight":
                arr = np.ascontiguousarray(st.get(name, np.float16)[:, :, 0].T)
                w.put_bytes("model.proj_out.weight", list(arr.shape), vt.F16, arr.tobytes())
            elif rest == "vocal_ref_encoder.null_token":
                w.put("model.vocal_ref_encoder.null_token",
                      np.ascontiguousarray(st.get(name, np.float32).reshape(1, -1)), vt.F32)
            elif rest == "final_norm.weight":
                w.put("model.final_norm.weight", (st.get(name, np.float32) + 1.0).astype(np.float32), vt.F32)
            elif rest.endswith(".weight") and len(shape) == 2:
                w.put_bytes("model." + rest, shape, vt.F16, st.get_f16_bytes(name))
            else:
                arr = st.get(name, np.float32)
                w.put("model." + rest, arr, vt.F16 if _is_f16(name) else vt.F32)
            continue
    st.close()
    return w, config, text_cfg, back_cfg


def _encoder_transform(rest, arr):
    """Zero-centred RMSNorm weights get +1 folded; everything else is unchanged."""
    if rest.endswith("norm.weight") or rest.endswith("input_layernorm.weight") \
            or rest.endswith("post_attention_layernorm.weight") \
            or rest.endswith("q_norm.weight") or rest.endswith("k_norm.weight"):
        if rest.endswith("linear_attn.norm.weight"):
            return arr.astype(np.float32)          # Qwen3_5RMSNormGated: plain weight
        return (arr + 1.0).astype(np.float32)
    return arr


# ---------------------------------------------------------------------------
# threefry noise (matches MLX's seeded normal; ported from dit_noise.py)
# ---------------------------------------------------------------------------

def seeded_noise(frames, seed):
    """Threefry2x32-20 uniform -> normal, float32 [frames, 128] (matches MLX/reference)."""
    from scipy.special import erfinv

    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left = left + right
            right = left ^ ((right << np.uint32(shift)) | (right >> np.uint32(32 - shift)))
        left = left + np.uint32(keys[(block + 1) % 3])
        right = right + np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0 ** -32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform = uniform * np.float32(2.0) - upper
    normal = erfinv(uniform).astype(np.float32) * np.float32(2 ** 0.5)
    return normal.reshape(frames, 128)


# ---------------------------------------------------------------------------
# flow sampler (dit_sampling.py)
# ---------------------------------------------------------------------------

def euler_times(steps, shift):
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    return (shift * u / (1 + (shift - 1) * u)).astype(np.float32)


def adams_bashforth_weights(nodes, start, end):
    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(index, x):
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2 for index in range(len(nodes))]


def ab3_sample(predict, noise, times):
    x0 = np.zeros_like(noise)
    eps = noise
    history = []
    for index in range(len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1 - time) * x0 + time * eps
        velocity = predict(x0, eps, time).astype(np.float32)
        history = [(time, velocity)] + history[:2]
        if index == 0:
            half = (state - time * velocity, state + (1 - time) * velocity)
            increment = predict(*half, time - step / 2).astype(np.float32)
        else:
            weights = adams_bashforth_weights([node for node, _ in history], time, time - step)
            increment = sum(w * v for w, (_, v) in zip(weights, history)).astype(np.float32)
        x0 = state - time * increment
        eps = state + (1 - time) * increment
    return x0


def euler_sample(predict, noise, times):
    x0 = np.zeros_like(noise)
    eps = noise
    for index in range(len(times) - 1):
        time = float(times[index])
        velocity = predict(x0, eps, time)
        state = (1 - time) * x0 + time * eps
        x0 = state - time * velocity
        eps = state + (1 - time) * velocity
    return x0


FLOW_SAMPLERS = ("euler", "ab3", "midpoint")


def default_steps(sampler):
    """Reference defaults: ab3 15 intervals, euler50 50, everything else 16."""
    return {"ab3": 15, "euler50": 50}.get(sampler, 16)


def evaluations(sampler, steps):
    """Model forwards the solver makes for ``steps`` intervals (midpoint doubles)."""
    return 2 * steps if sampler == "midpoint" else steps + int(sampler == "ab3")


def midpoint_sample(predict, noise, times):
    """Explicit second-order midpoint on the descending flow grid (reference ``flow_sample``)."""
    x0 = np.zeros_like(noise)
    eps = noise
    for start, end in zip(times, times[1:]):
        state = (1 - start) * x0 + start * eps
        first = predict(x0, eps, start).astype(np.float32)
        middle = predict(state - start * first, state + (1 - start) * first,
                         (start + end) / 2).astype(np.float32)
        x0 = state - start * middle
        eps = state + (1 - start) * middle
    return x0


def flow_sample(sampler, predict, noise, steps, shift):
    """Integrate the flow ODE with exactly ``steps`` network forwards (reference semantics)."""
    if sampler not in FLOW_SAMPLERS:
        raise ValueError(f"unknown flow sampler {sampler!r}, expected one of {FLOW_SAMPLERS}")
    if sampler == "midpoint":
        if steps % 2:
            raise ValueError("midpoint requires an even number of forward passes")
        return midpoint_sample(predict, noise, euler_times(steps // 2, shift).tolist())
    if sampler == "euler":
        return euler_sample(predict, noise, euler_times(steps, shift))
    if steps < 2:
        raise ValueError("the ab3 sampler needs steps >= 2")
    return ab3_sample(predict, noise, euler_times(steps - 1, shift))


# ---------------------------------------------------------------------------
# text towers + backbone
# ---------------------------------------------------------------------------

class _Tower:
    """A Qwen3.5 stack run over a whole sequence (causal or bidirectional)."""

    def __init__(self, w, prefix, cfg, device, causal, has_refiner=False, bidirectional=False):
        self.w = w
        self.prefix = prefix
        self.cfg = cfg
        self.device = device
        self.causal = causal
        self.has_refiner = has_refiner
        self.bidirectional = bidirectional

    def _mask(self, g, T):
        if not self.causal:
            return None
        m = np.where(np.arange(T)[None, :] <= np.arange(T)[:, None], 0.0, -np.inf).astype(np.float32)
        return vt.cast(g.input([T, T], m.tobytes()), vt.F16)

    def _layer_range(self, g, x, pos, lo, hi, T, consts, P, audio_start, mask):
        cfg = self.cfg
        w = self.w
        p = self.prefix
        for li in range(lo, hi):
            ltype = cfg.layer_types[li]
            lp = f"{p}layers.{li}."
            reverse = (self.bidirectional and li % 2 == 1 and ltype == "linear_attention")
            if not self.has_refiner or li < 18:
                if ltype == "linear_attention":
                    residual = x
                    h = Q.rmsnorm(x, w[lp + "input_layernorm.weight"], cfg.eps)
                    if reverse:
                        h = Q.gdn_seq(w, lp, vt.matmul(P, h), cfg, consts, T)
                        h = vt.matmul(P, h)
                    else:
                        h = Q.gdn_seq(w, lp, h, cfg, consts, T)
                    x = vt.add(residual, h)
                    residual = x
                    h = Q.rmsnorm(x, w[lp + "post_attention_layernorm.weight"], cfg.eps)
                    h = vt.linear(Q.silu_mul(vt.linear(h, w[lp + "mlp.gate_proj.weight"]),
                                             vt.linear(h, w[lp + "mlp.up_proj.weight"])),
                                  w[lp + "mlp.down_proj.weight"])
                    x = vt.add(residual, h)
                else:
                    x = Q.layer_seq(w, p, li, x, cfg, pos, mask, T, consts)
                continue
            # refiner layer (18..23): mixer, refiner read on the audio rows, residual, MLP
            residual = x
            h = Q.rmsnorm(x, w[lp + "input_layernorm.weight"], cfg.eps)
            if ltype == "linear_attention":
                h_scan = vt.matmul(P, h) if reverse else h
                mixed, q_raw = Q.gdn_seq(w, lp, h_scan, cfg, consts, T, return_query=True)
                heads, width = cfg.lin_v_heads, cfg.lin_v_dim
                query = vt.contiguous(q_raw.transpose(0, 1))       # [T, H, K]
                if reverse:
                    mixed = vt.matmul(P, mixed)
                    qf = vt.matmul(P, vt.contiguous(vt.reshape(query, [T, heads * width])))
                    query = vt.reshape(qf, [T, heads, width])
            else:
                mixed, query = Q.attn_seq(w, lp, h, cfg, pos, mask, T, return_query=True)
                heads, width = cfg.heads, cfg.head_dim
            keys = w[lp + "refiner_key"]      # [heads, 16, width]
            values = w[lp + "refiner_value"]
            scale = float(np.frombuffer(w[lp + "refiner_scale.scalar"].to_bytes(), np.float32)[0])
            L = T - audio_start
            if audio_start > 0:
                pre = vt.contiguous(vt.view_2d(mixed, cfg.hidden, audio_start, cfg.hidden * 4, 0))
                post = vt.contiguous(vt.view_2d(mixed, cfg.hidden, L, cfg.hidden * 4, audio_start * cfg.hidden * 4))
            else:
                pre = None
                post = mixed
            qa = query
            if audio_start > 0:
                qa = vt.contiguous(vt.view_2d(vt.reshape(query, [T, heads * width]), heads * width, L,
                                              heads * width * 4, audio_start * heads * width * 4))
            else:
                qa = vt.reshape(query, [T, heads * width])
            qh = vt.contiguous(vt.reshape(qa, [L, heads, width]).transpose(0, 1))   # [H, L, width]
            scores = vt.scale(Q.mm_nt(qh, keys), 1.0 / math.sqrt(width))            # [H, L, 16]
            scores = vt.soft_max(scores)
            upd = vt.scale(Q.mm_nn(scores, values), scale)                           # [H, L, width]
            upd = vt.reshape(vt.contiguous(upd.transpose(0, 1)), [L, heads * width])
            audio = vt.add(post, upd)
            if pre is not None:
                mixed = vt.concat(pre, audio, 0)
            else:
                mixed = audio
            x = vt.add(residual, mixed)
            residual = x
            h = Q.rmsnorm(x, w[lp + "post_attention_layernorm.weight"], cfg.eps)
            h = vt.linear(Q.silu_mul(vt.linear(h, w[lp + "mlp.gate_proj.weight"]),
                                     vt.linear(h, w[lp + "mlp.up_proj.weight"])),
                          w[lp + "mlp.down_proj.weight"])
            x = vt.add(residual, h)
        return x


class DiT:
    def __init__(self, rt, device, dit_path=None):
        from ._paths import DIT_GGUF

        p = Path(dit_path) if dit_path is not None else Path(DIT_GGUF)
        self.rt = rt
        self.device = device
        if p.suffix.lower() == ".gguf":
            self.dit_dir = p.parent
            cfg_path = p.parent / "dit.config.json"
            tok_path = p.parent / "dit.tokenizer.json"
            self.config = json.loads(cfg_path.read_text())
            self.text_cfg = _cfg_text_tower(self.config["text_tower"])
            self.back_cfg = _cfg_text_tower(self.config["tower"])
            self.w = load_gguf_weights(device, p, arena_bytes=1_500_000_000)
        else:
            self.dit_dir = p
            self.config = json.loads((p / "config.json").read_text())
            tok_path = p / "tokenizer" / "tokenizer.json"
            self.w, self.config, self.text_cfg, self.back_cfg = load_dit_weights(device, p)
        self.tokenizer = HFTokenizer(tok_path)
        self.sampler_settings = self.config["sampler"]
        self.consts = Q.make_consts(device, CHUNK)
        self._const_cache = {CHUNK: self.consts}
        self._encoder_cache = {}
        self._perm_cache = {}
        # Cached streaming-window flow graphs (same condition + window size).
        self._flow_cache = {}
        self._flow_cond_digest = None
        # sinusoidal frequencies for the DiT timestep token (constant, device resident)
        freqs = np.exp(-math.log(10000.0) * np.arange(128, dtype=np.float64) / 128).astype(np.float32)
        self._freq_mem = vt.Memory(device, freqs.nbytes + 64)
        self._freqs_t = self._freq_mem.tensor([128], freqs.tobytes())

    # ---- helpers ----
    def _perm(self, T):
        """P [T, T] row-reversal matrix as a device tensor (cached)."""
        key = T
        t = self._perm_cache.get(key)
        if t is None:
            P = np.fliplr(np.eye(T, dtype=np.float32))
            mem = vt.Memory(self.device, P.nbytes + 64)
            t = mem.tensor([T, T], np.ascontiguousarray(P).tobytes())
            self._perm_cache[key] = t
        return t

    def _read(self, t):
        return np.frombuffer(t.to_bytes(), np.float32).reshape(t.shape).copy()

    # ---- text encoders ----
    def encode_text(self, tower_key, text, limit):
        """Run one causal text tower over ``text`` -> hidden [T, 1024] f32 (numpy)."""
        cache_key = (tower_key, text)
        hit = self._encoder_cache.get(cache_key)
        if hit is not None:
            return hit
        ids = self.tokenizer.encode(text)[:limit]
        if not ids:
            ids = [self.tokenizer.token_eos if hasattr(self.tokenizer, "token_eos") else 0]
        T = len(ids)
        prefix = "pe." if tower_key == "prompt" else "le."
        cfg = self.text_cfg
        w = self.w
        P = self._perm(T)
        groups = _groups(cfg.layer_types, T)
        hidden = None
        for gi, (lo, hi) in enumerate(groups):
            g = vt.Graph(self.rt, self.device)
            g.enter()
            Q.set_acc(g)
            if gi == 0:
                ids_t = g.input_i32([T], np.asarray(ids, np.int32).tobytes())
                x = vt.get_rows(w[prefix + "embed_tokens.weight"], ids_t)
            else:
                x = g.input([T, cfg.hidden], hidden.tobytes())
            has_attn = any(cfg.layer_types[i] == "full_attention" for i in range(lo, hi))
            pos = g.input_i32([T], np.arange(T, dtype=np.int32).tobytes()) if has_attn else None
            tower = _Tower(w, prefix, cfg, self.device, causal=True)
            mask = tower._mask(g, T) if has_attn else None
            x = tower._layer_range(g, x, pos, lo, hi, T, self.consts, P, None, mask)
            if gi == len(groups) - 1:
                x = Q.rmsnorm(x, w[prefix + "norm.weight"], cfg.eps)
            g.exit()
            x.mark_output()
            hidden = self._read(x)
        self._encoder_cache[cache_key] = hidden
        if len(self._encoder_cache) > 8:
            self._encoder_cache.pop(next(iter(self._encoder_cache)))
        return hidden

    def encode_condition(self, condition):
        """Format a condition and run both text encoders; returns (prompt_h, lyric_h)."""
        if isinstance(condition, dict):
            condition = Condition(**condition)
        prompt_text, lyric_text = format_condition(condition)
        return self.encode_text("prompt", prompt_text, 512), self.encode_text("lyric", lyric_text, 2048)

    # ---- flow model / backbone ----
    def _build_flow_graphs(self, S, prompt, lyric, source, mask, codes, seed_noise):
        """Build (and allocate) the forward graphs for one latent shape.

        Inputs that change per ODE step (value, time) stay settable; the rest is fixed.
        Returns a closure ``forward(value, t) -> velocity [S, 128]``.
        """
        cfg = self.back_cfg
        w = self.w
        Tp, Tl = prompt.shape[0], lyric.shape[0]
        T = Tp + Tl + 1 + 1 + S
        audio_start = T - S
        P = self._perm(T)
        groups = _groups(cfg.layer_types, T)
        pos_bytes = np.arange(T, dtype=np.int32).tobytes()
        tower = _Tower(w, "", cfg, self.device, causal=False, has_refiner=True, bidirectional=True)
        graphs = []           # list of dicts: graph + inputs + output

        def add_flow_prefix(g):
            """Inputs -> packed [T, 2048] (prompt/lyric projections, audio embeddings, timestep token)."""
            v = g.input([S, 128], np.zeros((S, 128), np.float32).tobytes())        # "value": settable
            t_in = g.input([1], np.zeros(1, np.float32).tobytes())                 # "time": settable
            prompt_in = g.input([Tp, 1024], np.ascontiguousarray(prompt, np.float32).tobytes())
            lyric_in = g.input([Tl, 1024], np.ascontiguousarray(lyric, np.float32).tobytes())
            source_in = g.input([S, 128], np.ascontiguousarray(source, np.float32).tobytes())
            mask_in = g.input_i32([S], np.asarray(mask, np.int32).tobytes())
            codes_in = g.input_i32([S], np.asarray(codes, np.int32).tobytes())
            # project text
            prompt_h = vt.add(vt.linear(prompt_in, w["model.prompt_proj.weight"]), w["model.prompt_proj.bias"])
            lyric_h = vt.add(vt.linear(lyric_in, w["model.lyric_proj.weight"]), w["model.lyric_proj.bias"])
            vocal = vt.reshape(w["model.vocal_ref_encoder.null_token"], [1, 2048])
            prefix_h = vt.concat(vt.concat(prompt_h, lyric_h, 0), vocal, 0)        # [Tp+Tl+1, 2048]
            # audio embeddings
            src_emb = vt.add(vt.linear(source_in, w["model.src_proj.weight"]), w["model.src_proj.bias"])
            mask_emb = vt.get_rows(w["model.embeddings.mask_embed.weight"], mask_in)
            pos_np = np.arange(S, dtype=np.int64)
            marks = np.where(pos_np % 5 == 0, np.minimum(pos_np // 5 + 1, 4095), 0).astype(np.int32)
            marks_in = g.input_i32([S], marks.tobytes())
            time_emb = vt.get_rows(w["model.embeddings.time_embed.weight"], marks_in)
            static_tail = vt.concat(vt.concat(src_emb, mask_emb, 1), time_emb, 1)  # [S, 6144]
            music_emb = vt.get_rows(w["model.embeddings.ace_music_token_embed.weight"], codes_in)
            music_h = vt.linear(music_emb, w["model.embeddings.ace_music_token_proj.weight"])
            target_emb = vt.add(vt.linear(v, w["model.target_proj.weight"]), w["model.target_proj.bias"])
            audio_flat = vt.concat(target_emb, static_tail, 1)                      # [S, 8192]
            audio_h = vt.add(vt.linear(audio_flat, w["model.proj_in.weight"]), w["model.proj_in.bias"])
            audio_h = vt.add(audio_h, music_h)
            # timestep token t_embed(time): sinusoidal -> MLP(256->2048->2048)
            t_row = vt.repeat(vt.reshape(t_in, [1, 1]), [1, 128])   # [1, 128]
            args = vt.mul(t_row, self._freqs_t)                      # [1, 128]
            emb = vt.concat(vt.reshape(vt.cos(args), [128]), vt.reshape(vt.sin(args), [128]), 0)
            emb = vt.reshape(emb, [1, 256])                          # [1, 256]
            th = vt.add(vt.linear(emb, w["model.t_embed.mlp.0.weight"]), w["model.t_embed.mlp.0.bias"])
            th = vt.add(vt.linear(vt.silu(th), w["model.t_embed.mlp.2.weight"]), w["model.t_embed.mlp.2.bias"])
            packed = vt.concat(vt.concat(prefix_h, th, 0), audio_h, 0)   # [T, 2048]
            return v, t_in, packed, codes_in

        first = True
        for gi, (lo, hi) in enumerate(groups):
            g = vt.Graph(self.rt, self.device)
            g.enter()
            Q.set_acc(g)
            entry = {"g": g}
            if gi == 0:
                v, t_in, packed, codes_in = add_flow_prefix(g)
                entry["v"] = v
                entry["t"] = t_in
                entry["codes"] = codes_in
                x = packed
            else:
                x = g.input([T, cfg.hidden], np.zeros((T, cfg.hidden), np.float32).tobytes())
                entry["x"] = x
            has_attn = any(cfg.layer_types[i] == "full_attention" for i in range(lo, hi))
            pos_in = g.input_i32([T], pos_bytes) if has_attn else None
            x = tower._layer_range(g, x, pos_in, lo, hi, T, self.consts, P, audio_start, None)
            if gi < len(groups) - 1:
                out = x
            else:
                out = Q.rmsnorm(x, w["model.final_norm.weight"], cfg.eps)
                # audio rows -> depatch -> flow_head
                audio_out = vt.contiguous(vt.view_2d(out, cfg.hidden, S, cfg.hidden * 4,
                                                     audio_start * cfg.hidden * 4))
                depatched = vt.add(vt.linear(audio_out, w["model.proj_out.weight"]), w["model.proj_out.bias"])
                out = vt.add(vt.linear(depatched, w["model.flow_head.weight"]), w["model.flow_head.bias"])
            out.mark_output()
            g.exit()
            g.alloc_static()
            entry["out"] = out
            graphs.append(entry)

        def set_codes(new_codes):
            """Replace the window's music-token input (for cached window graphs)."""
            codes_arr = np.ascontiguousarray(new_codes, np.int32)
            graphs[0]["g"].set_input(graphs[0]["codes"], codes_arr.tobytes())

        def forward(value, t):
            v = np.ascontiguousarray(value, np.float32)
            tt = np.asarray([float(t)], np.float32)
            hid = None
            for gi, entry in enumerate(graphs):
                g = entry["g"]
                if gi == 0:
                    g.set_input(entry["v"], v.tobytes())
                    g.set_input(entry["t"], tt.tobytes())
                else:
                    g.set_input(entry["x"], hid.tobytes())
                g.compute_static()
                res = self._read(entry["out"])
                if gi < len(graphs) - 1:
                    hid = res
                else:
                    return res
            raise RuntimeError("unreachable")

        forward.set_codes = set_codes
        return forward

    def generate(self, music_tokens, condition, seed=None, *, steps=None, sampler="midpoint",
                 reference=None, redo=0, full_context=True, noise=None):
        """Denoise one song (or one streaming window) to a 128-channel latent.

        ``sampler`` / ``steps`` follow the reference (``options.py`` / ``solver.py``):
        the default is midpoint with 16 intervals (32 forwards); ``ab3`` uses 15
        intervals (16 forwards); ``euler16`` / ``euler50`` are Euler with 16 / 50.
        """
        frames = len(music_tokens)
        if reference is None:
            reference = np.zeros((0, 128), np.float32)
        reference = np.asarray(reference, np.float32)
        if not full_context and frames > WINDOW_FRAMES:
            raise ValueError("music-token input exceeds one streaming window")
        prompt, lyric = self.encode_condition(condition)

        padded = frames + (frames % 2 if full_context else 0)
        silence = self._read(self.w["silence"])      # [10000, 128]
        reps = int(math.ceil(padded / len(silence)))
        source = np.tile(silence, (reps, 1))[:padded].astype(np.float32)
        codes = np.asarray(music_tokens, np.int64)
        if padded > frames:
            codes = np.concatenate([codes, np.full(padded - frames, codes[-1], np.int64)])
        if noise is None:
            if seed is None:
                rows = frames if full_context else WINDOW_FRAMES
                noise = np.random.randn(rows, 128).astype(np.float32)[:frames]
            else:
                rows = frames if full_context else WINDOW_FRAMES
                noise = seeded_noise(rows, seed)[:frames]
        else:
            noise = np.asarray(noise, np.float32)
            if not full_context and noise.shape == (WINDOW_FRAMES, 128):
                noise = noise[:frames]
            if noise.shape != (frames, 128):
                raise ValueError("Expected one row of noise per music-token frame")
        initial = np.concatenate([noise, source[frames:]], 0).astype(np.float32)
        mask = (np.arange(padded) < frames).astype(np.int32)
        locked = len(reference) - redo
        # Streaming windows reuse the same condition and window size across the song;
        # keep their static graphs (prompt/lyric/mask/source are fixed, only the music
        # tokens and the ODE state change per window). Whole-song graphs are one-off
        # and stay uncached so their large buffers are released with the call.
        flow_key = None
        forward = None
        if not full_context:
            cond_digest = hashlib.blake2b(
                np.ascontiguousarray(prompt, np.float32).tobytes()
                + np.ascontiguousarray(lyric, np.float32).tobytes(),
                digest_size=12,
            ).digest()
            flow_key = (padded, cond_digest)
            if self._flow_cond_digest != cond_digest:
                # A new song/condition: drop the previous song's window graphs.
                self._flow_cache.clear()
                self._flow_cond_digest = cond_digest
            forward = self._flow_cache.get(flow_key)
        if forward is None:
            forward = self._build_flow_graphs(padded, prompt, lyric, source, mask, codes, noise)
            if flow_key is not None:
                self._flow_cache[flow_key] = forward
                if len(self._flow_cache) > 4:
                    self._flow_cache.pop(next(iter(self._flow_cache)))
        elif flow_key is not None:
            forward.set_codes(codes)

        def predict(x0, eps, raw_t):
            state = (1 - raw_t) * x0 + raw_t * eps
            if locked:
                state = state.copy()
                state[:locked] = (1 - raw_t) * reference[:locked] + raw_t * noise[:locked]
            value = np.where((np.arange(padded) < frames)[:, None], state, source).astype(np.float32)
            return forward(value, raw_t).astype(np.float32)

        if sampler not in ("euler", "ab3", "midpoint", "euler16", "euler50"):
            raise ValueError(f"unknown sampler {sampler!r}")
        if steps is None:
            steps = default_steps(sampler)
        if not 1 <= int(steps) <= 100:
            raise ValueError("DiT steps must be an integer from 1 to 100")
        steps = int(steps)
        native = "euler" if sampler in ("euler16", "euler50") else sampler
        nfe = evaluations(sampler, steps)
        result = flow_sample(native, predict, initial, nfe,
                             float(self.sampler_settings.get("shift", 1.0)))[:frames]
        result = result.astype(np.float32)
        result[:locked] = reference[:locked]
        if redo:
            blend = np.linspace(0, 1, redo, dtype=np.float32)[:, None]
            result[locked:len(reference)] = reference[locked:] * (1 - blend) + result[locked:len(reference)] * blend
        return result

    def close(self):
        self._encoder_cache.clear()
        self._perm_cache.clear()
        self._flow_cache.clear()
        self._flow_cond_digest = None
        self.w = None
