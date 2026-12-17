"""BART decoder + grammar-constrained greedy loop for SheetSage2 in vulkantorch.

The released model uses Hugging Face's BART decoder (6 layers, d_model 512,
8 heads x 64, FFN 2048 GELU, learned positional embeddings with offset 2,
``layernorm_embedding``, post-norm decoder layers) with the output projection
tied to the token embedding. Generation is greedy with the event-grammar mask
from :mod:`sheetsage2_vt.generation`.

Each decode step is one static graph per KV-bucket, like the ACE Music LM port:
the self-attention K/V cache is a persistent f32 buffer written row by row with
``set_rows``, the cross-attention K/V projections of the encoder memory are
computed once per window (``prepare_cross``) and read by every step.
"""
import numpy as np

import vulkantorch as vt

from .generation import FIELD_TO_INDEX, PromptGrammarState
from .mert2 import set_acc

D_MODEL = 512
HEADS = 8
HEAD_DIM = 64
FFN = 2048
NUM_LAYERS = 6
MAX_POSITIONS = 5122
SCALE = float(HEAD_DIM) ** -0.5
STEP_BUCKETS = (64, 128, 256, 512, 1024, 2048, 3072, 4096, 5120)


def _linear_bias(x, w, name):
    return vt.add(vt.linear(x, w[name + ".weight"]), w[name + ".bias"])


def _affine_ln(x, w, name):
    y = vt.layer_norm(x, 1e-5)
    return vt.add(vt.mul(y, w[name + ".weight"]), w[name + ".bias"])


class BARTDecoder:
    def __init__(self, w, rt, device, max_len=5120):
        self.w = w
        self.rt = rt
        self.device = device
        self.max_len = int(max_len)
        # self-attention KV cache: PT [layers, heads, max_len, head_dim] f32
        self.k_cache = vt.zeros([NUM_LAYERS, HEADS, self.max_len, HEAD_DIM], dtype=vt.F32)
        self.v_cache = vt.zeros([NUM_LAYERS, HEADS, self.max_len, HEAD_DIM], dtype=vt.F32)
        self.graphs = {}
        self.cross = None
        self._cross_zeros = None
        self._cache_layer_bytes = HEADS * self.max_len * HEAD_DIM * 4

    # ---- cross-attention K/V projection (once per encoder window) ----
    def _allocate_cross(self, T):
        """Persistent device leaves holding the projected encoder memory K/V.

        They live in their own vt.Memory allocations rather than in the
        projection graph's static arena, so every decode-step graph reads them
        as ordinary device tensors.
        """
        self.cross_k = [vt.zeros([HEADS, T, HEAD_DIM], dtype=vt.F32, device=self.device)
                        for _ in range(NUM_LAYERS)]
        self.cross_v = [vt.zeros([HEADS, T, HEAD_DIM], dtype=vt.F32, device=self.device)
                        for _ in range(NUM_LAYERS)]

    def _build_cross(self, T):
        w = self.w
        self._allocate_cross(T)
        g = vt.Graph(self.rt, self.device)
        g.enter()
        set_acc(g)
        mem_in = g.input([T, D_MODEL], np.zeros((T, D_MODEL), np.float32).tobytes())
        for l in range(NUM_LAYERS):
            p = f"decoder.layers.{l}.encoder_attn."
            k = _linear_bias(mem_in, w, p + "k_proj")
            v = _linear_bias(mem_in, w, p + "v_proj")
            # PT [T, 512] -> [T, 8, 64] -> [8, T, 64] (ne=[64, T, 8]) for flash_attn
            k = vt.contiguous(vt.reshape(k, [T, HEADS, HEAD_DIM]).transpose(0, 1))
            v = vt.contiguous(vt.reshape(v, [T, HEADS, HEAD_DIM]).transpose(0, 1))
            vt.cpy(k, self.cross_k[l])
            vt.cpy(v, self.cross_v[l])
        g.exit()
        g.alloc_static()
        return {"g": g, "mem": mem_in, "k": self.cross_k, "v": self.cross_v, "T": int(T)}

    def prepare_cross(self, memory):
        """Project encoder memory [T, 512] into per-layer cross-attention K/V."""
        memory = np.ascontiguousarray(memory, np.float32)
        T = int(memory.shape[0])
        if self.cross is None or self.cross["T"] != T:
            self.cross = self._build_cross(T)
        ent = self.cross
        ent["g"].set_input(ent["mem"], memory.tobytes())
        ent["g"].compute_static()

    # ---- one decoder step ----
    def _build_step_graph(self, bucket):
        w = self.w
        max_len = self.max_len
        g = vt.Graph(self.rt, self.device)
        g.enter()
        set_acc(g)
        tok = g.input_i32([1], np.zeros(1, np.int32).tobytes())
        pos = g.input_i32([1], np.zeros(1, np.int32).tobytes())
        mask_in = g.input([1, bucket], np.zeros((1, bucket), np.float32).tobytes())
        mask = vt.cast(mask_in, vt.F16)
        row = g.input_i32([1], np.zeros(1, np.int32).tobytes())

        x = vt.get_rows(w["token_embedding.weight"], tok)          # [1, 512] f32
        x = vt.add(x, vt.get_rows(w["decoder.embed_positions.weight"], pos))
        x = _affine_ln(x, w, "decoder.layernorm_embedding")

        nb1, nb2 = HEAD_DIM * 4, max_len * HEAD_DIM * 4
        for l in range(NUM_LAYERS):
            p = f"decoder.layers.{l}."
            # ---- self attention (post-norm layer) ----
            residual = x
            q = _linear_bias(x, w, p + "self_attn.q_proj")
            k = _linear_bias(x, w, p + "self_attn.k_proj")
            v = _linear_bias(x, w, p + "self_attn.v_proj")
            # [1, 512] -> [8, 1, 64] (ne=[64, 1, 8])
            q3 = vt.reshape(q, [HEADS, 1, HEAD_DIM])
            k3 = vt.reshape(k, [HEADS, 1, HEAD_DIM])
            v3 = vt.reshape(v, [HEADS, 1, HEAD_DIM])
            slot = l * self._cache_layer_bytes
            kdst = vt.view_3d(self.k_cache, HEAD_DIM, max_len, HEADS, nb1, nb2, slot)
            vdst = vt.view_3d(self.v_cache, HEAD_DIM, max_len, HEADS, nb1, nb2, slot)
            vt.set_rows(kdst, k3, row)
            vt.set_rows(vdst, v3, row)
            kf = vt.view_3d(self.k_cache, HEAD_DIM, bucket, HEADS, nb1, nb2, slot)
            vf = vt.view_3d(self.v_cache, HEAD_DIM, bucket, HEADS, nb1, nb2, slot)
            attn = vt.flash_attn(q3, kf, vf, mask, SCALE, 0.0, 0.0)
            y = vt.reshape(vt.contiguous(attn), [1, D_MODEL])
            y = _linear_bias(y, w, p + "self_attn.out_proj")
            x = _affine_ln(vt.add(residual, y), w, p + "self_attn_layer_norm")

            # ---- cross attention ----
            residual = x
            q = _linear_bias(x, w, p + "encoder_attn.q_proj")
            q3 = vt.reshape(q, [HEADS, 1, HEAD_DIM])
            ck, cv = self.cross["k"][l], self.cross["v"][l]
            y = vt.flash_attn(q3, ck, cv, None, SCALE, 0.0, 0.0)
            y = vt.reshape(vt.contiguous(y), [1, D_MODEL])
            y = _linear_bias(y, w, p + "encoder_attn.out_proj")
            x = _affine_ln(vt.add(residual, y), w, p + "encoder_attn_layer_norm")

            # ---- FFN ----
            residual = x
            h = vt.add(vt.linear(x, w[p + "fc1.weight"]), w[p + "fc1.bias"])
            h = vt.gelu_erf(h)
            h = vt.add(vt.linear(h, w[p + "fc2.weight"]), w[p + "fc2.bias"])
            x = _affine_ln(vt.add(residual, h), w, p + "final_layer_norm")

        logits = vt.linear(x, w["token_embedding.weight"])
        logits.mark_output()
        g.exit()
        g.alloc_static()
        return {"g": g, "tok": tok, "pos": pos, "row": row, "mask": mask_in,
                "logits": logits, "bucket": bucket}

    def reset(self):
        self.graphs = {}

    def step(self, token_id, row):
        lk = row + 1
        bucket = next((b for b in STEP_BUCKETS if b >= lk), None)
        if bucket is None or bucket > self.max_len:
            raise ValueError(f"decoder position {row} exceeds the context ({self.max_len})")
        ent = self.graphs.get(bucket)
        if ent is None:
            ent = self.graphs[bucket] = self._build_step_graph(bucket)
        g = ent["g"]
        g.set_input(ent["tok"], np.array([token_id], np.int32).tobytes())
        g.set_input(ent["pos"], np.array([row + 2], np.int32).tobytes())
        g.set_input(ent["row"], np.array([row], np.int32).tobytes())
        m = np.full((1, bucket), -np.inf, np.float32)
        m[0, :lk] = 0.0
        g.set_input(ent["mask"], m.tobytes())
        g.compute_static()
        return np.frombuffer(ent["logits"].to_bytes(), dtype=np.float32).reshape(-1).copy()

    # ---- grammar-constrained greedy generation ----
    def generate(self, memory, tokenizer, prompts=None, prefix_tokens=None,
                 max_sequence_length=None, stop_time_seconds=None,
                 progress_callback=None, step_callback=None):
        """Greedy decode one sequence; returns (tokens list, dtypes).

        ``memory`` is the encoder output [T, 512] (already in host memory).
        """
        max_len = int(max_sequence_length or self.max_len)
        if prefix_tokens is not None:
            prefix = [int(t) for t in prefix_tokens]
        else:
            prefix = tokenizer.prompt_prefix(prompts)
        if not prefix or prefix[0] != tokenizer.sos_token:
            raise ValueError("generation prefix must begin with <|sos|>")
        if prefix[-1] == tokenizer.eos_token:
            prefix = prefix[:-1]
        if len(prefix) >= max_len:
            raise ValueError("generation prefix exceeds the token limit")

        self.prepare_cross(memory)
        state = PromptGrammarState(tokenizer)
        out_index = prefix.index(tokenizer.out_token)
        for token in prefix[out_index + 1:]:
            state.update(token)
        tokens = list(prefix)
        pos = 0
        logits = None
        for tok in prefix:
            logits = self.step(tok, pos)
            pos += 1

        stop_time = None if stop_time_seconds is None else float(stop_time_seconds)
        pending = None  # token chosen at the previous step, fed on the next one
        while True:
            if pending is not None:
                if pos >= max_len:
                    break
                logits = self.step(pending, pos)
                pos += 1
                pending = None
            allowed = state.allowed()
            work = np.where(allowed, logits, -np.inf)
            if step_callback is not None:
                step_callback(len(tokens), logits, work)
            next_token = int(np.argmax(work))
            tokens.append(next_token)
            if progress_callback is not None and len(tokens) % 64 == 0:
                progress_callback(len(tokens))
            finished = state.update(next_token)
            if not finished and stop_time is not None and \
                    tokenizer.time_token_start <= next_token < tokenizer.time_token_end and \
                    tokenizer.token_to_time_id(next_token) / tokenizer.time_hz >= stop_time:
                tokens.append(tokenizer.eos_token)
                finished = True
            if finished:
                break
            if len(tokens) >= max_len:
                break
            pending = next_token
        if tokens[-1] != tokenizer.eos_token:
            tokens.append(tokenizer.eos_token)
        return tokens

    def close(self):
        self.graphs = {}
        self.cross = None
