"""ACE Music V1 Flash language model: looped Qwen3.5-2B, sampling and stage protocol.

Ported from the released PyTorch reference:
  * ``acemusic/backend/pytorch/nanovllm/model.py`` — loop layout, loop-boundary injection,
    per-visit KV / GDN cache slots (``lm/loop/weights.safetensors``: projection, log_a,
    dt_bias; the start table is the reference's seed-42 table, see ``initial_state``).
  * ``acemusic/backend/pytorch/lm_transformers.py`` — the sampling recipe (window
    repetition penalty, top-k with ties by id, top-p) and the stage masks.
  * ``acemusic/lm/stages.py`` — plan / ABC score / music-token stages.

The released checkpoint is bfold16; here the 2D matrices are uploaded as F16 with F32
accumulation (``Graph.set_matmul_f32acc``) and everything else stays F32.  A decode step
is one captured static graph per attention-window bucket, replayed with ``compute_static``.
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np

import vulkantorch as vt

from . import contract
from . import qwen35 as Q
from .tokenizer import HFTokenizer
from .weights import DeviceWeights, SafeTensors, load_pre_f16, load_gguf_weights

PREFIX = 8
CORE_START, CORE_END = 8, 16
SUFFIX_START = 16
CORE_LEN = CORE_END - CORE_START

SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}
SAMPLING_RANGES = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}


def validate_sampling(values=None):
    """Per-stage sampling: the request's nested overrides ``{"music": {...}}`` on top of the defaults."""
    values = values or {}
    out = {}
    for stage, defaults in SAMPLING_DEFAULTS.items():
        out[stage] = {}
        for name, default in defaults.items():
            value = (values.get(stage) or {}).get(name, default)
            value = default if value is None or value == "" else float(value)
            low, high = SAMPLING_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"sampling {name} must be between {low} and {high}")
            if isinstance(default, int):
                if not float(value).is_integer():
                    raise ValueError(f"sampling {name} must be a whole number")
                value = int(value)
            out[stage][name] = value
    return out


STEP_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576)
REPEAT_LIMIT = 16
REPEAT_LIMIT_UNPENALIZED = 10 * contract.MUSIC_TOKEN_RATE_HZ
REPEAT_RECOVERIES = 3


def repeat_limit(music_sampling):
    """The run of one id that stops a music stage with the given sampling settings."""
    return REPEAT_LIMIT if music_sampling["penalty"] > 1 and music_sampling["window"] > 0 else REPEAT_LIMIT_UNPENALIZED


def validate_plan_caption(plan_caption, plan_caption_prompt=False, lyrics=""):
    """Normalize and validate plan_caption / plan_caption_prompt (matches acemusic/options.py)."""
    if plan_caption_prompt is None:
        plan_caption_prompt = False
    if not isinstance(plan_caption_prompt, bool):
        raise ValueError("plan_caption_prompt must be true or false")
    normalized = " ".join(str(plan_caption or "").split())
    if normalized:
        if len(normalized) > 2048:
            raise ValueError("plan_caption must fit 2048 characters")
        if contract.usable_caption(normalized) is None:
            raise ValueError("plan_caption must be a description, not a placeholder such as N/A")
        if re.search(r"</?think>|<\|[^|]*\|>", normalized):
            raise ValueError("plan_caption cannot contain model markers such as </think>")
        if plan_caption_prompt:
            contract.prepare_user_prompt(normalized, lyrics, strict=True)
        return normalized, plan_caption_prompt
    if plan_caption_prompt:
        raise ValueError("plan_caption_prompt needs plan_caption")
    return None, False


class RepeatGuard:
    """Hold back a music stage's trailing run of one id and trip if the run stalls.

    Port of ``acemusic/lm/stages.py:RepeatGuard``: while the trailing run is held,
    it is not added to ``state['music_tokens']`` or passed to ``on_music_token``, so
    a tripped run leaves no rendered streaming audio past the rewind point.
    """

    def __init__(self, *, limit, first, last, emitted):
        self.limit = int(limit)
        self.first = int(first)
        self.last = int(last)
        self.emitted = int(emitted)
        self.held = []
        self.tripped = False

    def push(self, token, state, on_music_token=None):
        """Buffer one generated token; release any completed prior run."""
        if self.tripped:
            return
        release = []
        if self.held and token != self.held[-1]:
            release = self.held
            self.held = []
        self.held.append(token)
        if len(self.held) >= self.limit:
            self.tripped = True
        if release:
            self._release(release, state, on_music_token)

    def _release(self, ids, state, on_music_token=None):
        self.emitted += len(ids)
        codes = contract.raw_music_tokens_from_ids(
            ids, music_token_id_offset=self.first, music_token_id_max=self.last
        )
        if codes:
            state["music_tokens"].extend(codes)
            if on_music_token is not None:
                on_music_token(state)

    def flush(self, state, on_music_token=None):
        """Release held tokens when a stage finishes normally."""
        if self.held:
            held, self.held = self.held, []
            self._release(held, state, on_music_token)

    def rewind(self, state):
        """Cut ``state['ids']`` back to the emitted cursor; return ``(token, run_len)``."""
        del state["ids"][self.emitted:]
        return self.held[-1], len(self.held)


def _to_flash_heads(x):
    """PT [1, h, hd] (ggml ne=[hd, h, 1, 1]) -> PT [h, 1, hd] (ggml ne=[hd, 1, h, 1])."""
    return vt.contiguous(vt.permute_pt(x, 0, 2, 1, 3))


def logical_layout(depth):
    return (*range(PREFIX), *(tuple(range(CORE_START, CORE_END)) * depth), *range(SUFFIX_START, 24))


def _softplus_np(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))).astype(np.float32)


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------

def _norm_adjust(rest, arr):
    if rest.endswith("linear_attn.norm.weight"):
        return arr.astype(np.float32)            # plain weight (RMSNormGated)
    if rest.endswith("norm.weight") or rest.endswith("input_layernorm.weight") \
            or rest.endswith("post_attention_layernorm.weight"):
        return (arr + 1.0).astype(np.float32)    # zero-centred RMSNorm
    return arr


def _is_f16(name):
    return name.endswith(".weight")


def _loop_ortho_eps(loop_path):
    """ortho_eps from the loop config (accepts the loop/ dir or the loop config file)."""
    p = Path(loop_path)
    if p.is_dir():
        p = p / "config.json"
    loop_cfg = json.loads(p.read_text())
    return float(loop_cfg["ortho_eps"]) if loop_cfg.get("injection") == "orthoinj" else None


def load_lm_weights(device, lm_dir, head_music_ids=None, record=None):
    """Load the LM tensors: F16 2-D matrices via the bf16->f16 LUT, F32 everything else.

    Uses the pre-converted F16 bundle (``pre_f16.bin/json`` in the model dir, built by
    ``python -m acemusic_vt.pre_f16``) when present; passing ``record`` rebuilds it.
    Returns ``(DeviceWeights, ortho_eps)``.
    """
    lm_dir = Path(lm_dir)
    source = lm_dir / "model.safetensors"
    if record is None:
        cached = load_pre_f16(device, lm_dir, source, scratch_bytes=64 << 20)
        if cached is not None:
            return cached, _loop_ortho_eps(lm_dir / "loop")
    st = SafeTensors(source)
    w = DeviceWeights(device, None, scratch_bytes=64 << 20, record=record)
    src_prefix = "model.language_model."
    embed_f16 = None
    for name in st.names():
        if not name.startswith(src_prefix):
            continue
        rest = name[len(src_prefix):]
        shape = st.shape(name)
        if rest not in ("norm.weight", "embed_tokens.weight") and not rest.startswith("layers."):
            raise ValueError(f"unexpected LM tensor {name}")
        if rest == "embed_tokens.weight":
            embed_f16 = st.get(name, np.float16)          # LUT straight to float16
            w.put_bytes(rest, shape, vt.F16, embed_f16.tobytes())
        elif rest.endswith(".weight") and len(shape) == 2:
            w.put_bytes(rest, shape, vt.F16, st.get_f16_bytes(name))
        else:
            arr = _norm_adjust(rest, st.get(name, np.float32))
            w.put(rest, arr, vt.F32)
    st.close()

    # loop injection weights (tiny)
    loop_st = SafeTensors(lm_dir / "loop" / "weights.safetensors")
    proj = loop_st.get("projection.weight", np.float16)
    log_a = loop_st.get("log_a", np.float32)
    dt_bias = loop_st.get("dt_bias", np.float32)
    step = _softplus_np(dt_bias.astype(np.float32))
    decay = np.exp(-step * np.exp(log_a.astype(np.float32))).astype(np.float32)
    w.put_bytes("loop.projection.weight", list(proj.shape), vt.F16, proj.tobytes())
    w.put("loop.scale", step, vt.F32)
    w.put("loop.decay", decay, vt.F32)
    loop_st.close()
    ortho_eps = _loop_ortho_eps(lm_dir / "loop")

    # music stage head slice (rows: music ids + stop tokens), avoids scoring the text vocabulary
    if head_music_ids is not None and embed_f16 is not None:
        rows = np.ascontiguousarray(embed_f16[np.asarray(head_music_ids, np.int64)])
        w.put_bytes("head_music.weight", [len(head_music_ids), embed_f16.shape[1]], vt.F16, rows.tobytes())
    del embed_f16
    return w, ortho_eps


INITIAL_STATE_ROWS = 16384


def load_initial_state(device, width, context):
    """The loop's initial_state table (reference: randn(context, width, seed 42)/sqrt(width)).

    The released checkpoint ships no table; the reference builds it with torch's CPU
    generator.  ``data/acemusic/loop_initial_state_f32.npy`` holds the reference rows
    (generated by ``make_initial_state.py`` with torch); without it a numpy table with
    the same distribution is used (self-consistent but different bits).
    """
    from ._paths import DATA

    path = Path(DATA) / "loop_initial_state_f32.npy"
    if path.is_file():
        table = np.load(path)
        if table.shape[1] != width or table.shape[0] < min(context, INITIAL_STATE_ROWS):
            raise ValueError(f"initial state table {path} has shape {table.shape}, need [{context}, {width}]")
        rows = table[:context]
    else:
        rng = np.random.default_rng(42)
        rows = (rng.standard_normal((context, width)) / math.sqrt(width)).astype(np.float32)
    return np.ascontiguousarray(rows, np.float32)


# ---------------------------------------------------------------------------
# sampling (lm_transformers.penalize / truncate, numpy)
# ---------------------------------------------------------------------------

def penalize(logits, history, penalty, window):
    """Window repetition penalty: negative logits * factor, positive / factor."""
    if not window or penalty == 1 or not history:
        return logits
    counts = {}
    for token in history[-window:]:
        counts[token] = counts.get(token, 0) + 1
    out = logits.astype(np.float64, copy=True)
    for token, count in counts.items():
        if 0 <= token < out.size:
            v = out[token]
            factor = float(penalty) ** count
            out[token] = v * factor if v < 0 else v / factor
    return out.astype(np.float32)


def truncate_support(probs, top_p=1.0, top_k=0):
    """Support of :func:`truncate`: ``(indices, float32 values)``, or ``None`` for no cut.

    The vocabulary is ~280k rows, so a full stable argsort per sampled token was the
    single most expensive host-side step of the plan / ABC stages (~20 ms).  When
    ``top_k`` cuts the tail off, the same result is produced from a partition (the
    ``top_k`` candidates), a stable sort of just those and a cumulative sum over them;
    a tie at the cut-off (more tokens share the threshold value than there are slots)
    is the only case that needs the full sort, because the id tie-break looks beyond
    the candidates.  Returning the support instead of a dense array lets the sampler
    work on a few dozen rows (an empty support entry would just be a zero).
    """
    size = probs.size
    top_p = 1.0 if top_p is None else float(top_p)
    top_k = int(top_k or 0)
    limit = min(top_k, size) if top_k > 0 else size
    if limit == size and top_p >= 1.0:
        return None
    if limit < size:
        sel = np.argpartition(probs, size - limit)[size - limit:]
        cut = probs[sel].min()
        if np.count_nonzero(probs >= cut) == limit:
            sel.sort()                                    # ascending ids
            sel = sel[np.argsort(-probs[sel], kind="stable")]
            values = probs[sel]
            keep = np.ones(limit, bool)
            if top_p < 1.0:
                before = np.cumsum(values) - values
                keep &= before < top_p * probs.sum()
                keep[0] = True
            kept = np.where(keep, values, 0.0)
            total = kept.sum()
            if total > 0:
                return sel, (kept / total).astype(np.float32)
    order = np.argsort(-probs, kind="stable")
    values = probs[order]
    keep = np.zeros(size, bool)
    keep[:limit] = True
    if top_p < 1.0:
        before = np.cumsum(values) - values
        keep &= (before < top_p * values.sum())
        keep[0] = True
    kept = np.where(keep, values, 0.0)
    total = kept.sum()
    if total <= 0:
        kept = values.copy()
        total = kept.sum()
    return order, (kept / total).astype(np.float32)


def truncate(probs, top_p=1.0, top_k=0):
    """Top-k then top-p, ties kept by lowest id (stable descending sort), dense float32."""
    support = truncate_support(probs, top_p=top_p, top_k=top_k)
    if support is None:
        return probs
    sel, vals = support
    out = np.zeros(probs.size, np.float32)
    out[sel] = vals
    return out


# ---------------------------------------------------------------------------
# 协议：stage text helpers
# ---------------------------------------------------------------------------

def completed_abc_prefix(text):
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end():]
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda m: " " * len(m.group(0)), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[:header.end() + boundary]


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------

class LMEngine:
    def __init__(self, rt, device, lm_path=None, context=4096, depth=2):
        from ._paths import LM_GGUF

        path = Path(lm_path) if lm_path is not None else Path(LM_GGUF)
        if path.suffix.lower() == ".gguf":
            gguf_path = path
            meta_dir = path.parent
            cfg_path = meta_dir / "lm.config.json"
            tok_path = meta_dir / "lm.tokenizer.json"
            loop_cfg_path = meta_dir / "loop.json"
        else:
            gguf_path = None
            meta_dir = path
            cfg_path = path / "config.json"
            tok_path = path / "tokenizer.json"
            loop_cfg_path = path / "loop" / "config.json"
        self.rt = rt
        self.device = device
        self.lm_dir = meta_dir
        self.depth = depth
        self.context = min(int(context), INITIAL_STATE_ROWS)
        self.tokenizer = HFTokenizer(tok_path)
        self.first, self.last = contract.validate_music_tokenizer(self.tokenizer)
        self.think_id = self.tokenizer.token_to_id("</think>")
        self.text_limit = self.tokenizer.token_to_id("<|endoftext|>")
        self.stops = contract.stop_token_ids(self.tokenizer)
        self.cot_stops = contract.cot_stop_token_ids(self.tokenizer)

        raw = json.loads(cfg_path.read_text())
        spec = dict(raw.get("text_config") or raw)
        rope = spec.get("rope_parameters") or {}
        self.cfg = Q.Cfg(
            hidden=int(spec["hidden_size"]), intermediate=int(spec["intermediate_size"]),
            heads=int(spec["num_attention_heads"]), kv_heads=int(spec["num_key_value_heads"]),
            head_dim=int(spec.get("head_dim") or int(spec["hidden_size"]) // int(spec["num_attention_heads"])),
            layer_types=tuple(spec["layer_types"]), eps=float(spec.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope.get("rope_theta", 1e7)),
            partial_rotary=float(rope.get("partial_rotary_factor", 0.25)),
            lin_k_heads=int(spec.get("linear_num_key_heads", 16)),
            lin_v_heads=int(spec.get("linear_num_value_heads", 16)),
            lin_k_dim=int(spec.get("linear_key_head_dim", 128)),
            lin_v_dim=int(spec.get("linear_value_head_dim", 128)),
            conv_k=int(spec.get("linear_conv_kernel_dim", 4)),
            chunk=128,
        )
        cfg = self.cfg
        self.layout = logical_layout(depth)
        # sorted music head rows (music tokens + stop tokens)
        self.music_rows = sorted({*range(self.first, self.last + 1), *self.stops})
        self.row_of = {tok: i for i, tok in enumerate(self.music_rows)}
        if gguf_path is not None:
            self.w = load_gguf_weights(device, gguf_path, arena_bytes=1_500_000_000)
            self.ortho_eps = _loop_ortho_eps(loop_cfg_path)
        else:
            self.w, self.ortho_eps = load_lm_weights(device, path, self.music_rows)
        self.vocab = int(spec["vocab_size"])
        self.vocab_size_cfg = self.vocab
        # The loop start-state table carries one row per position, so its size caps the
        # context (old GGUF bundles only ship 8192 rows; newer ones 16384).  The decode
        # graphs view the KV cache in STEP_BUCKETS-wide slices, so a position needs the
        # bucket above it to fit the context: round the usable context up to the next
        # bucket, otherwise e.g. 13312 could decode only up to position 8191.
        table = self.w.get("loop.initial_state")
        rows = int(table.shape[0]) if table is not None else INITIAL_STATE_ROWS
        limit = min(self.context, rows)
        self.context = min(next((b for b in STEP_BUCKETS if b >= limit), limit), rows)

        # slot tables per visit
        kv_slots, gdn_slots = [], []
        n_kv = n_gdn = 0
        for physical in self.layout:
            if cfg.layer_types[physical] == "full_attention":
                kv_slots.append(n_kv); gdn_slots.append(-1); n_kv += 1
            else:
                kv_slots.append(-1); gdn_slots.append(n_gdn); n_gdn += 1
        self.kv_slots, self.gdn_slots = kv_slots, gdn_slots
        self.n_kv = n_kv
        self.n_gdn = n_gdn
        self.boundary_visits = frozenset(CORE_START + visit * CORE_LEN for visit in range(depth))

        # device caches (allocate before any graph capture)
        hd = cfg.head_dim
        ctx = self.context
        # KV cache stored in F16 (halves KV bandwidth & VRAM; flash_attn accumulates in F32)
        self.cache_mem = vt.Memory(device, (self.n_kv * 2 * ctx * cfg.kv_heads * hd * 2) + (256 << 20))
        # KV: [n_kv slots, kv_heads, ctx, hd] F16  (ne=[hd, ctx, kvh, slots])
        self.kv_k = self._cache_tensor("kv_k", [self.n_kv, cfg.kv_heads, ctx, hd],
                                       np.zeros(self.n_kv * cfg.kv_heads * ctx * hd, np.float16), dtype=vt.F16)
        self.kv_v = self._cache_tensor("kv_v", [self.n_kv, cfg.kv_heads, ctx, hd],
                                       np.zeros(self.n_kv * cfg.kv_heads * ctx * hd, np.float16), dtype=vt.F16)
        # GDN conv state: [n_gdn, K-1, conv_dim]; recurrent state [n_gdn, H, V, K] F32
        self.conv_state = self._cache_tensor("conv_state", [self.n_gdn, cfg.conv_k - 1, cfg.conv_dim],
                                             np.zeros(self.n_gdn * (cfg.conv_k - 1) * cfg.conv_dim, np.float32))
        self.rec_state = self._cache_tensor("rec_state", [self.n_gdn, cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim],
                                            np.zeros(self.n_gdn * cfg.lin_v_heads * cfg.lin_v_dim * cfg.lin_k_dim, np.float32))
        # loop start-state table (a GGUF tensor; the legacy safetensors path uploads it here)
        if self.w.get("loop.initial_state") is None:
            table = load_initial_state(device, cfg.hidden, ctx)
            self.state_mem = vt.Memory(device, table.nbytes + 64)
            self.w.put_tensor("loop.initial_state", self.state_mem.tensor([ctx, cfg.hidden], table.tobytes()))
        # batches for the batched causal prefill, largest first: whole cfg.chunk chunks,
        # then 32- and 8-token chunks so at most 7 tokens fall back to the one-token step
        self.prefill_sizes = (cfg.chunk, 32, 8)

        self.graphs = {}          # (bucket, head_kind) -> dict of graph + input handles
        self.prefill_graphs = {}  # (T, bucket, head_kind) -> dict of prefill graph
        self._step_masks = {}     # bucket -> reusable float32 causal mask buffer
        self._zero_needed = True
        self._reset_entry = None
        self._zero_cache = None   # device zeros copied into the caches by reset_caches

    def _cache_tensor(self, name, shape, zeros, dtype=vt.F32):
        if dtype == vt.F32:
            t = self.cache_mem.tensor(shape, zeros.astype(np.float32).tobytes())
        else:
            t = self.cache_mem.tensor(shape, dtype, zeros.tobytes())
        self.w.put_tensor(name, t)
        return t

    # ---- cache reset ----
    def _cache_zeros(self):
        """Device-resident zero tensors for ``reset_caches`` (allocated once).

        Copying zeros that already live on the device keeps every stage reset a pure
        device-to-device copy.  The earlier reset graph took the zeros as F32 graph
        inputs (twice the F16 KV size) and re-uploaded them on every replay, which
        cost ~55 ms per stage at context 16384; this costs < 1 ms.
        """
        if self._zero_cache is None:
            cfg = self.cfg
            kv_shape = [self.n_kv, cfg.kv_heads, self.context, cfg.head_dim]
            rec_shape = [self.n_gdn, cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim]
            conv_shape = [self.n_gdn, cfg.conv_k - 1, cfg.conv_dim]
            n_kv = int(np.prod(kv_shape))
            n_rec = int(np.prod(rec_shape))
            n_conv = int(np.prod(conv_shape))
            mem = vt.Memory(self.device, (n_kv + n_rec) * 2 + n_conv * 4 + 3 * 64)
            z_kv = mem.tensor(kv_shape, vt.F16, bytes(n_kv * 2))
            z_rec = mem.tensor(rec_shape, vt.F16, bytes(n_rec * 2))   # F16 zero casts to an F32 zero
            z_conv = mem.tensor(conv_shape, vt.F32, bytes(n_conv * 4))
            self._zero_cache = (mem, z_kv, z_rec, z_conv)
        return self._zero_cache

    def reset_caches(self):
        """Zero the GDN states and the KV caches before a stage.

        One small static copy graph is allocated once and replayed before every stage;
        the source zeros are device-resident, so the replay uploads nothing.

        The KV caches are zeroed as well.  Masked KV rows are ignored by
        flash_attn, except the row right at the causal boundary, which the
        Vulkan kernel still folds in at the ~1e-4 logit level: with stale rows
        from an earlier stage or an earlier run, the same seed sampled a
        different (equally valid) token stream on the second run.  Zeroing the
        whole cache makes every stage -- and repeated runs with the same seed --
        reproduce bit-for-bit.
        """
        if self._reset_entry is None:
            _, z_kv, z_rec, z_conv = self._cache_zeros()
            g = vt.Graph(self.rt, self.device)
            g.enter()
            vt.cpy(z_kv, self.kv_k)
            vt.cpy(z_kv, self.kv_v)
            vt.cpy(z_rec, self.rec_state)
            vt.cpy(z_conv, self.conv_state)
            g.exit()
            g.alloc_static()
            self._reset_entry = g
        self._reset_entry.compute_static()

    # ---- one decode step (bucketed static graph replay) ----
    def _build_step_graph(self, bucket, head_kind):
        cfg = self.cfg
        w = self.w
        hd = cfg.head_dim
        ctx = self.context
        g = vt.Graph(self.rt, self.device)
        g.enter()
        Q.set_acc(g)
        ids = g.input_i32([1], np.zeros(1, np.int32).tobytes())
        row = g.input_i32([1], np.zeros(1, np.int32).tobytes())
        mask_in = g.input([1, bucket], np.zeros(bucket, np.float32).tobytes())
        mask = vt.cast(mask_in, vt.F16)
        x = vt.get_rows(w["embed_tokens.weight"], ids)          # [1, hidden] f32
        write = None
        for visit, physical in enumerate(self.layout):
            if visit in self.boundary_visits:
                if write is None:
                    write = vt.mul(vt.linear(x, w["loop.projection.weight"]), w["loop.scale"])
                    state = vt.get_rows(w["loop.initial_state"], row)      # [1, hidden]
                else:
                    state = x
                retained = vt.mul(state, w["loop.decay"])
                if self.ortho_eps is not None:
                    dot = vt.sum_rows(vt.mul(retained, write))
                    denom = vt.scale_bias(vt.sum_rows(vt.sqr(write)), 1.0, float(self.ortho_eps))
                    coef = vt.div(dot, denom)
                    retained = vt.sub(retained, vt.mul(write, coef))
                x = vt.add(retained, write)
            lp = f"layers.{physical}."
            residual = x
            h = Q.rmsnorm(x, w[lp + "input_layernorm.weight"], cfg.eps)
            ltype = cfg.layer_types[physical]
            if ltype == "linear_attention":
                s = self.gdn_slots[visit]
                # views per slot
                conv_v = vt.view_3d(self.conv_state, cfg.conv_dim, cfg.conv_k - 1, 1,
                                    cfg.conv_dim * 4, (cfg.conv_k - 1) * cfg.conv_dim * 4,
                                    s * (cfg.conv_k - 1) * cfg.conv_dim * 4)
                rec_v = vt.view_3d(self.rec_state, cfg.lin_k_dim, cfg.lin_v_dim, cfg.lin_v_heads,
                                   cfg.lin_k_dim * 4, cfg.lin_k_dim * cfg.lin_v_dim * 4,
                                   s * cfg.lin_v_heads * cfg.lin_v_dim * cfg.lin_k_dim * 4)
                h = Q.gdn_step(w, lp, h, cfg, conv_v, rec_v)
            else:
                s = self.kv_slots[visit]
                h = self._attn_step(g, w, lp, h, cfg, row, mask, s, bucket)
            x = vt.add(residual, h)
            residual = x
            h = Q.rmsnorm(x, w[lp + "post_attention_layernorm.weight"], cfg.eps)
            h = Q.mlp_block(w, lp, h)
            x = vt.add(residual, h)
        hn = Q.rmsnorm(x, w["norm.weight"], cfg.eps)
        if head_kind == "music":
            logits = vt.linear(hn, w["head_music.weight"])
        else:
            logits = vt.linear(hn, w["embed_tokens.weight"])
        logits.mark_output()
        g.exit()
        g.alloc_static()
        return {"g": g, "ids": ids, "row": row, "mask": mask_in, "logits": logits, "bucket": bucket,
                "head": head_kind}

    def _attn_step(self, g, w, lp, h, cfg, row, mask, slot, bucket):
        hd = cfg.head_dim
        heads, kvh = cfg.heads, cfg.kv_heads
        ctx = self.context
        qg = vt.linear(h, w[lp + "self_attn.q_proj.weight"])       # [1, heads*2*hd]
        kp = vt.linear(h, w[lp + "self_attn.k_proj.weight"])
        vp = vt.linear(h, w[lp + "self_attn.v_proj.weight"])
        q_stride = heads * 2 * hd
        q = vt.contiguous(vt.view_3d(qg, hd, heads, 1, 2 * hd * 4, q_stride * 4, 0))
        gate = vt.contiguous(vt.view_3d(qg, hd, heads, 1, 2 * hd * 4, q_stride * 4, hd * 4))
        q = Q.rmsnorm(q, w[lp + "self_attn.q_norm.weight"], cfg.eps)
        q = vt.rope(q, row, cfg.rotary_dim, 2, 0, cfg.rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
        k = vt.view_3d(kp, hd, kvh, 1, hd * 4, kvh * hd * 4, 0)
        k = Q.rmsnorm(k, w[lp + "self_attn.k_norm.weight"], cfg.eps)
        k = vt.rope(k, row, cfg.rotary_dim, 2, 0, cfg.rope_theta, 1.0, 0.0, 1.0, 32.0, 1.0)
        v = vt.view_3d(vp, hd, kvh, 1, hd * 4, kvh * hd * 4, 0)
        kf_new = _to_flash_heads(k)                               # ne=[hd, 1, kvh]
        vf_new = _to_flash_heads(v)
        # write this row into the F16 cache slot (set_rows converts F32 -> F16)
        nb1, nb2, nb3 = hd * 2, ctx * hd * 2, kvh * ctx * hd * 2
        kdst = vt.view_3d(self.kv_k, hd, ctx, kvh, nb1, nb2, slot * nb3)
        vdst = vt.view_3d(self.kv_v, hd, ctx, kvh, nb1, nb2, slot * nb3)
        vt.set_rows(kdst, kf_new, row)
        vt.set_rows(vdst, vf_new, row)
        kf = vt.view_3d(self.kv_k, hd, bucket, kvh, nb1, nb2, slot * nb3)
        vf = vt.view_3d(self.kv_v, hd, bucket, kvh, nb1, nb2, slot * nb3)
        qf = _to_flash_heads(q)                                   # ne=[hd, 1, heads]
        attn = vt.flash_attn(qf, kf, vf, mask, float(hd) ** -0.5, 0.0, 0.0)
        y = vt.mul(attn, vt.sigmoid(gate))
        y = vt.reshape(vt.contiguous(y), [1, heads * hd])
        return vt.linear(y, w[lp + "self_attn.o_proj.weight"])

    # ---- batched causal prefill: one cfg.chunk-token chunk per graph replay ----
    def _attn_chunk(self, w, lp, h, cfg, pos, mask, slot, bucket, T):
        """Full attention for a T-token chunk: query PT [T, hidden] -> [T, hidden].

        The chunk's keys/values are appended to the KV cache slot at rows ``pos`` and
        attention runs over the first ``bucket`` cache rows with the per-query causal
        ``mask`` F16 PT [T, bucket].
        """
        hd = cfg.head_dim
        heads, kvh = cfg.heads, cfg.kv_heads
        ctx = self.context
        qg = vt.linear(h, w[lp + "self_attn.q_proj.weight"])
        kp = vt.linear(h, w[lp + "self_attn.k_proj.weight"])
        vp = vt.linear(h, w[lp + "self_attn.v_proj.weight"])
        q, gate = Q._qk_rope(qg, w, lp, cfg, pos, T, heads)       # q PT [T, heads, hd]
        k = Q._kv_rope(kp, w, lp, cfg, pos, T, kvh)               # k PT [T, kvh, hd]
        # vp PT [T, kvh*hd] -> contiguous PT [kvh, T, hd] (ne=[hd, T, kvh])
        v = vt.contiguous(vt.view_3d(vp, hd, T, kvh, kvh * hd * 4, hd * 4, 0))
        qf = vt.contiguous(q.transpose(0, 1))                     # PT [heads, T, hd]
        knew = vt.contiguous(k.transpose(0, 1))                   # PT [kvh, T, hd]
        nb1, nb2, nb3 = hd * 2, ctx * hd * 2, kvh * ctx * hd * 2
        vt.set_rows(vt.view_3d(self.kv_k, hd, ctx, kvh, nb1, nb2, slot * nb3), knew, pos)
        vt.set_rows(vt.view_3d(self.kv_v, hd, ctx, kvh, nb1, nb2, slot * nb3), v, pos)
        kf = vt.view_3d(self.kv_k, hd, bucket, kvh, nb1, nb2, slot * nb3)
        vf = vt.view_3d(self.kv_v, hd, bucket, kvh, nb1, nb2, slot * nb3)
        attn = vt.flash_attn(qf, kf, vf, mask, float(hd) ** -0.5, 0.0, 0.0)   # PT [T, heads, hd]
        y = vt.mul(attn, vt.sigmoid(gate))
        y = vt.reshape(vt.contiguous(y), [T, heads * hd])
        return vt.linear(y, w[lp + "self_attn.o_proj.weight"])

    def _build_prefill_graph(self, bucket, head_kind, T):
        """Static graph: a T-token chunk of the looped LM -> last row's logits.

        Inputs: ``ids`` i32 [T], ``pos`` i32 [T] (absolute rows = positions), ``mask``
        f32 [T, bucket] (host-built causal mask, cast to F16 here).  The GDN / KV state
        updates happen in the persistent cache tensors, exactly as in ``step``.
        """
        cfg = self.cfg
        w = self.w
        g = vt.Graph(self.rt, self.device)
        g.enter()
        Q.set_acc(g)
        ids = g.input_i32([T], np.zeros(T, np.int32).tobytes())
        pos = g.input_i32([T], np.zeros(T, np.int32).tobytes())
        mask_in = g.input([T, bucket], np.zeros(T * bucket, np.float32).tobytes())
        mask = vt.cast(mask_in, vt.F16)
        x = vt.get_rows(w["embed_tokens.weight"], ids)          # [T, hidden] f32
        write = None
        for visit, physical in enumerate(self.layout):
            if visit in self.boundary_visits:
                if write is None:
                    write = vt.mul(vt.linear(x, w["loop.projection.weight"]), w["loop.scale"])
                    state = vt.get_rows(w["loop.initial_state"], pos)      # [T, hidden]
                else:
                    state = x
                retained = vt.mul(state, w["loop.decay"])
                if self.ortho_eps is not None:
                    dot = vt.sum_rows(vt.mul(retained, write))             # [T, 1]
                    denom = vt.scale_bias(vt.sum_rows(vt.sqr(write)), 1.0, float(self.ortho_eps))
                    coef = vt.div(dot, denom)
                    retained = vt.sub(retained, vt.mul(write, coef))
                x = vt.add(retained, write)
            lp = f"layers.{physical}."
            residual = x
            h = Q.rmsnorm(x, w[lp + "input_layernorm.weight"], cfg.eps)
            if cfg.layer_types[physical] == "linear_attention":
                s = self.gdn_slots[visit]
                conv_v = vt.view_3d(self.conv_state, cfg.conv_dim, cfg.conv_k - 1, 1,
                                    cfg.conv_dim * 4, (cfg.conv_k - 1) * cfg.conv_dim * 4,
                                    s * (cfg.conv_k - 1) * cfg.conv_dim * 4)
                rec_v = vt.view_3d(self.rec_state, cfg.lin_k_dim, cfg.lin_v_dim, cfg.lin_v_heads,
                                   cfg.lin_k_dim * 4, cfg.lin_k_dim * cfg.lin_v_dim * 4,
                                   s * cfg.lin_v_heads * cfg.lin_v_dim * cfg.lin_k_dim * 4)
                h = Q.gdn_chunk(w, lp, h, cfg, T, conv_v, rec_v)
            else:
                h = self._attn_chunk(w, lp, h, cfg, pos, mask, self.kv_slots[visit], bucket, T)
            x = vt.add(residual, h)
            residual = x
            h = Q.rmsnorm(x, w[lp + "post_attention_layernorm.weight"], cfg.eps)
            h = Q.mlp_block(w, lp, h)
            x = vt.add(residual, h)
        hn = Q.rmsnorm(x, w["norm.weight"], cfg.eps)
        last = vt.contiguous(vt.view_2d(hn, cfg.hidden, 1, cfg.hidden * 4, (T - 1) * cfg.hidden * 4))
        if head_kind == "music":
            logits = vt.linear(last, w["head_music.weight"])
        else:
            logits = vt.linear(last, w["embed_tokens.weight"])
        logits.mark_output()
        g.exit()
        g.alloc_static()
        return {"g": g, "ids": ids, "pos": pos, "mask": mask_in, "logits": logits, "bucket": bucket,
                "head": head_kind, "T": T}

    def _prefill_chunk(self, toks, start, head_kind, T):
        end = start + T
        bucket = next((b for b in STEP_BUCKETS if b >= end), None)
        if bucket is None or bucket > self.context:
            raise ValueError(f"context overflow: prefill to {end} exceeds context {self.context}")
        key = (T, bucket, head_kind)
        ent = self.prefill_graphs.get(key)
        if ent is None:
            ent = self.prefill_graphs[key] = self._build_prefill_graph(bucket, head_kind, T)
        g = ent["g"]
        g.set_input(ent["ids"], np.asarray(toks, np.int32).tobytes())
        g.set_input(ent["pos"], np.arange(start, end, dtype=np.int32).tobytes())
        cols = np.arange(bucket, dtype=np.int32)[None, :]
        rows = np.arange(start, end, dtype=np.int32)[:, None]
        m = np.where(cols <= rows, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
        g.set_input(ent["mask"], np.ascontiguousarray(m).tobytes())
        g.compute_static()
        return np.frombuffer(ent["logits"].to_bytes(), np.float32).reshape(-1).copy()

    def prefill(self, prefix, head_kind, force_steps=False):
        """Feed the prefix (list of token ids) and return the logits after its last token.

        Batched causal prefill in whole chunks (``prefill_sizes``: cfg.chunk, then 32- and
        8-token chunks for the tail); fewer than 8 leftover tokens, ``force_steps`` or
        ``ACEMUSIC_LM_PREFILL=0`` go through the one-token ``step`` graph.  Caches must be
        reset by the caller (``sample_stage`` does).
        """
        n = len(prefix)
        pos = 0
        logits = None
        enabled = os.environ.get("ACEMUSIC_LM_PREFILL", "1").strip().lower() not in ("0", "false", "no", "off")
        if enabled and not force_steps:
            for size in self.prefill_sizes:
                while pos + size <= n:
                    logits = self._prefill_chunk(prefix[pos:pos + size], pos, head_kind, size)
                    pos += size
        for i in range(pos, n):
            logits = self.step(int(prefix[i]), i, head_kind)
        return logits

    # ---- one token through the model ----
    def step(self, token_id, row, head_kind):
        lk = row + 1
        bucket = next((b for b in STEP_BUCKETS if b >= lk), None)
        if bucket is None or bucket > self.context:
            raise ValueError(f"context overflow: position {row} exceeds context {self.context}")
        key = (bucket, head_kind)
        ent = self.graphs.get(key)
        if ent is None:
            ent = self.graphs[key] = self._build_step_graph(bucket, head_kind)
        ent["g"].set_input(ent["ids"], np.array([token_id], np.int32).tobytes())
        ent["g"].set_input(ent["row"], np.array([row], np.int32).tobytes())
        m = self._step_masks.get(bucket)
        if m is None:
            m = self._step_masks[bucket] = np.empty(bucket, np.float32)
        m[:lk] = 0.0
        m[lk:] = -np.inf
        ent["g"].set_input(ent["mask"], m.tobytes())
        ent["g"].compute_static()
        return np.frombuffer(ent["logits"].to_bytes(), np.float32).reshape(-1).copy()

    # ---- logit processing + sampling ----
    def _mask_for(self, stage, logits, head_kind):
        if head_kind == "music":
            return logits, None
        out = logits.astype(np.float32, copy=True)
        if stage == "plan":
            out[self.first:self.last + 1] = -np.inf
        elif stage == "abc":
            out[self.text_limit:] = -np.inf
        return out, None

    def pick(self, logits, stage, recipe, history, rng):
        head_kind = "music" if stage == "music" else "full"
        if head_kind == "music":
            ids = self.music_rows
            rowmap = self.row_of
        else:
            ids = None
            rowmap = None
        work = self._mask_for(stage, logits, head_kind)[0]
        if work.dtype != np.float32:
            work = work.astype(np.float32)
        if recipe["penalty"] != 1 and recipe["window"] > 0 and history:
            work = work.copy()
            counts = {}
            for tok in history[-recipe["window"]:]:
                row = tok if rowmap is None else rowmap.get(tok, -1)
                if row >= 0:
                    counts[row] = counts.get(row, 0) + 1
            for row, cnt in counts.items():
                factor = float(recipe["penalty"]) ** cnt
                v = work[row]
                work[row] = v * factor if v < 0 else v / factor
        work = (work / max(float(recipe["temperature"]), 1e-5)).astype(np.float64)
        peak = work.max()
        if not np.isfinite(peak):
            raise RuntimeError("sampler: all logits are -inf")
        probs = np.exp(work - peak)
        support = truncate_support(probs, top_p=recipe["top_p"], top_k=recipe["top_k"])
        if support is None:
            sel = None
            kept = probs
        else:
            sel, vals = support
            kept = np.clip(vals.astype(np.float64), 0.0, None)
            order = np.argsort(sel)                       # ascending ids, as in the dense cdf
            sel = sel[order]
            kept = kept[order]
        total = kept.sum()
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError("sampler: empty distribution")
        kept /= total
        # Draw like np.random.Generator.choice(..., p=p): cumulative over ascending ids and
        # one uniform draw; only the (few hundred at most) support rows are touched.
        cdf = np.cumsum(kept)
        cdf /= cdf[-1]
        idx = int(np.searchsorted(cdf, rng.random(), side="right"))
        if idx >= kept.size:
            idx = kept.size - 1
        row = idx if sel is None else int(sel[idx])
        return row if ids is None else ids[row]

    # ---- stages ----
    def run_stages(self, caption, lyrics, *, seed, abc=False, duration=None, max_duration=None,
                   bpm=None, keyscale=None, timesignature=None, language=None, score=None, sampling=None,
                   score_semitones=0, score_octaves=0, plan_caption=None, plan_caption_prompt=False,
                   on_music_token=None, log_fn=None):
        """Plan -> (optional ABC or given score) -> music tokens.

        Request controls follow the reference options: ``duration`` / ``max_duration`` (s),
        ``bpm`` / ``keyscale`` / ``timesignature`` / ``language`` are written into the plan
        as given values, ``plan_caption`` replaces the plan's caption (and with
        ``plan_caption_prompt`` also replaces the caption in post-plan prompts), ``abc`` asks
        the model to write a score, ``score`` (ABC text) makes the plan and then uses that
        score instead of the model-written one (a cover), ``score_semitones`` /
        ``score_octaves`` transpose the score then move the vocal voice, and ``sampling``
        overrides any of the per-stage sampling fields.
        """
        sampling = validate_sampling(sampling)
        plan_caption, plan_caption_prompt = validate_plan_caption(plan_caption, plan_caption_prompt, lyrics)
        maximum = contract.MAX_DURATION_SECONDS if max_duration is None else min(float(max_duration),
                                                                                contract.MAX_DURATION_SECONDS)
        # a given score stands in for the model's own; its key/metre/tempo are given values too
        if score is not None:
            score_text = str(score).strip()
            if score_text:
                if score_semitones or score_octaves:
                    from .transpose import apply_score_transform
                    score_text = apply_score_transform(score_text, score_semitones, score_octaves)
                complete = completed_abc_prefix(score_text + "\n")
                if not complete:
                    raise ValueError("The musical score needs a K: header and at least one complete bar")
                score_text = complete
                metas = contract.score_metas(score_text)
                if bpm is None:
                    bpm = metas.get("bpm")
                if keyscale is None:
                    keyscale = metas.get("keyscale")
                if timesignature is None:
                    timesignature = metas.get("timesignature")
                abc = True
            else:
                score_text = None
        else:
            score_text = None

        user = contract.prepare_user_prompt(caption, lyrics)
        chat = contract.build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(abc).lower()}")
        later_user = contract.prepare_user_prompt(plan_caption, lyrics) if (plan_caption_prompt and plan_caption) else user
        later_chat = contract.build_chat_prompt(later_user + f"\n\n# Reference\nnone\nuse_abc: {str(abc).lower()}")
        state = {"prefix": self.tokenizer.encode(chat), "ids": [], "stage": "plan", "music_tokens": []}
        music_limit = contract.code_generation_budget(duration or maximum)
        given = {}
        for key, value in (("bpm", bpm), ("keyscale", keyscale), ("timesignature", timesignature),
                           ("language", language)):
            if value is None or value == "":
                continue
            if key == "language":
                given[key] = contract.plan_language_text(value)
            elif key == "bpm":
                v = float(value)
                given[key] = str(int(v) if v.is_integer() else v)
            else:
                given[key] = str(value)
        if duration:
            given["duration"] = format(min(float(duration), maximum), ".15g")
        plan_corrections = 0
        while True:
            stage = state["stage"]
            if stage == "plan" and not state["ids"] and "bpm" in given:
                state["ids"] = self.tokenizer.encode(f"<think>\nbpm: {given['bpm']}\n")
            limit = {"plan": 1024, "abc": 8192, "music": music_limit}[stage]
            recoveries = state.get("repeat_recoveries", 0)
            seed_stage = contract.cot_retry_seed(seed, state.get("attempt", 0)) if stage == "plan" else \
                seed + int(stage == "music") + recoveries
            guard = RepeatGuard(
                limit=repeat_limit(sampling["music"]),
                first=self.first,
                last=self.last,
                emitted=len(state["ids"]),
            ) if stage == "music" else None
            reason, stop = self.sample_stage(
                state, stage=stage, seed=seed_stage, limit=limit, sampling=sampling,
                on_music_token=on_music_token if stage == "music" else None,
                guard=guard,
            )
            if guard is not None and guard.tripped:
                token, count = guard.rewind(state)
                message = (
                    f"The language model wrote token {token} {count} times in a row after "
                    f"{len(state['ids'])} music-stage tokens"
                )
                if recoveries >= REPEAT_RECOVERIES:
                    raise RuntimeError(
                        f"{message}, {recoveries + 1} times in this song. Restarting the music stage "
                        "did not help; try another seed or sampling settings"
                    )
                state["repeat_recoveries"] = recoveries + 1
                if log_fn is not None:
                    log_fn(f"[lm] warning: {message}; continuing from before that run (retry {recoveries + 1}/{REPEAT_RECOVERIES})")
                continue
            if guard is not None:
                guard.flush(state, on_music_token)
            if stage == "plan":
                if stop == self.think_id and (not state["ids"] or state["ids"][-1] != self.think_id):
                    state["ids"].append(self.think_id)
                try:
                    plan, complete = contract.extract_cot(self.tokenizer.decode(state["ids"]))
                    if not complete:
                        raise ValueError("The language model did not close the plan")
                    forced = contract.given_plan_prefix(plan, given)
                    if forced is not None:
                        plan_corrections += 1
                        if plan_corrections > len(given):
                            raise ValueError("The model did not retain the requested plan fields")
                        state["ids"] = self.tokenizer.encode(forced)
                        continue
                    if plan_caption:
                        plan = contract.replace_cot_caption(plan, plan_caption)
                    meta = contract.parse_cot_metadata(plan)
                    if "duration" in given:
                        dur = contract.inferred_duration_seconds(meta, units_per_second=1)
                    else:
                        _, dur = contract.automatic_code_generation_budget(meta, units_per_second=1)
                except (ValueError, TypeError):
                    attempt = state.get("attempt", 0) + 1
                    if attempt >= 5:
                        raise
                    plan_corrections = 0
                    state.update(ids=[], attempt=attempt)
                    continue
                dur = min(dur, maximum)
                if dur != contract.inferred_duration_seconds(meta, units_per_second=1):
                    plan = contract.replace_cot_duration(plan, dur, units_per_second=1)
                    meta = contract.parse_cot_metadata(plan)
                condition = {
                    "caption": meta.get("caption") or caption,
                    "lyrics": lyrics,
                    "duration_seconds": dur,
                    "bpm": meta.get("bpm"),
                    "timesignature": meta.get("timesignature"),
                    "keyscale": meta.get("keyscale"),
                    "vocal_language": meta.get("language"),
                    "caption_source": (
                        "given" if plan_caption else "cot" if meta.get("caption") else "user_input"
                    ),
                }
                state.update(plan=plan, metadata=meta, condition=condition)
                if score_text is not None:
                    # A cover: the given score stands where the model would write its own,
                    # in the training layout "\n<abc>\n" + score + "\n</abc>".
                    full_score = score_text + "\n</abc>"
                    state["abc"] = score_text + "\n"
                    state.update(stage="music",
                                 prefix=self.tokenizer.encode(later_chat + plan + "\n<abc>\n" + full_score + "\n\n"),
                                 ids=[])
                    continue
                if not abc:
                    state.update(stage="music", prefix=self.tokenizer.encode(later_chat + plan + "\n\n"), ids=[])
                    continue
                state.update(stage="abc", prefix=self.tokenizer.encode(later_chat + plan + "\n<abc>\n"), ids=[])
            elif stage == "abc":
                score_out = self.tokenizer.decode(state["ids"])
                if stop == "</abc>" and "</abc>" in score_out and not score_out.endswith("</abc>"):
                    score_out = score_out[:score_out.index("</abc>") + len("</abc>")]
                    state["ids"] = self.tokenizer.encode(score_out)
                if stop != "</abc>" or not score_out.endswith("</abc>"):
                    complete = completed_abc_prefix(score_out)
                    if not complete:
                        without_abc = contract.build_chat_prompt(later_user + "\n\n# Reference\nnone\nuse_abc: false")
                        state.update(stage="music",
                                     prefix=self.tokenizer.encode(without_abc + state["plan"] + "\n\n"), ids=[])
                        continue
                    score_out = complete + "\n</abc>"
                    state["ids"] = self.tokenizer.encode(score_out)
                state["abc"] = score_out.removesuffix("</abc>")
                if score_text is None and (score_semitones or score_octaves):
                    from .transpose import apply_score_transform
                    transformed = apply_score_transform(state["abc"], score_semitones, score_octaves)
                    state["abc"] = transformed
                    score_out = transformed.rstrip("\n") + "\n</abc>"
                state.update(stage="music",
                             prefix=self.tokenizer.encode(later_chat + state["plan"] + "\n<abc>\n" + score_out
                                                          + "\n\n"),
                             ids=[])
            else:
                if not state["music_tokens"]:
                    raise ValueError("The language model emitted no music tokens")
                break
        return {
            "music_tokens": state["music_tokens"],
            "condition": state["condition"],
            "plan": state["plan"],
            "metadata": state["metadata"],
            "abc": state.get("abc"),
            "repeat_recoveries": state.get("repeat_recoveries", 0),
        }

    def sample_stage(self, state, *, stage, seed, limit, sampling, on_music_token=None, guard=None):
        """Sample one stage into ``state['ids']`` / ``state['music_tokens']``.

        ``on_music_token(state)`` is called after every released music token so a
        streaming scheduler can render audio windows while the LM keeps writing.
        When ``guard`` (:class:`RepeatGuard`) is supplied for the music stage,
        trailing runs of one token id are held back until another token follows or
        the stage ends; if the run hits ``guard.limit`` sampling stops immediately.
        """
        prefix = state["prefix"] + state["ids"]
        remaining = min(limit - len(state["ids"]), self.context - len(prefix))
        reason, stop = "length", None
        if remaining <= 0:
            return reason, stop
        recipe = sampling[stage]
        history = list(state["ids"])
        rng = np.random.default_rng(int(seed))
        head_kind = "music" if stage == "music" else "full"
        self.reset_caches()
        logits = self.prefill(prefix, head_kind)
        if logits is None:
            raise ValueError("empty prompt prefix")
        pos = len(prefix)
        for index in range(remaining):
            token = self.pick(logits, stage, recipe, history, rng)
            history.append(token)
            state["ids"].append(token)
            if stage == "music":
                if guard is not None:
                    guard.push(token, state, on_music_token)
                    if guard.tripped:
                        return "repeat", token
                else:
                    codes = contract.raw_music_tokens_from_ids([token], music_token_id_offset=self.first,
                                                               music_token_id_max=self.last)
                    state["music_tokens"].extend(codes)
                    if on_music_token is not None:
                        on_music_token(state)
                if token in self.stops:
                    return "stop", token
            else:
                text = self.tokenizer.decode(state["ids"])
                if stage == "abc":
                    if "</abc>" in text:
                        return "stop", "</abc>"
                    if token in self.cot_stops:
                        return "stop", token
                else:
                    if token in self.cot_stops:
                        return "stop", token
            if index + 1 < remaining:
                logits = self.step(int(token), pos, head_kind)
                pos += 1
        return reason, stop

    def close(self):
        self.graphs.clear()
        self.prefill_graphs.clear()
        self._reset_entry = None
        self._zero_cache = None
        self.w = None
