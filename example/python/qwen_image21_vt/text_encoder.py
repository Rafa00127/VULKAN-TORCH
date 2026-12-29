"""Qwen3-VL 8B + Vision Tower (mmproj) text/image encoder for Qwen-Image 2.1 on VulkanTorch.

Matches ComfyUI comfy/text_encoders/qwen_image21.py + qwen3vl.py + qwen35.py + qwen_vl.py:
  - Vision Tower (`mmproj-Qwen3VL-8B-Instruct-F16.gguf`):
      27L ViT (hidden=1152, intermediate=4304, heads=16, head_dim=72, patch=16, merge=2)
      Conv3d(2,16,16) folded into single 2D linear (w1+w2) for static images
      48x48 learned pos_embed bilinear interpolation
      2D Vision RoPE via native Vulkan `vt.rope_multi(..., n_dims=36, sections=[18,18,0,0], mode=24)`
      3x DeepStack mergers at layers [8, 16, 24] + main PatchMerger (4608 -> 4096)
  - Text Model (`Qwen3VL-8B-Instruct-Q4_K_M.gguf` or `Q8_0`):
      36L Qwen3 (hidden=4096, intermediate=12288, 32Q/8KV, head_dim=128, QK-RMSNorm, eps=1e-6)
      Interleaved MRoPE via native Vulkan `vt.rope_multi(..., n_dims=128, sections=[24,20,20,0], mode=40, freq_base=5e6)`
      DeepStack visual injection into layers 0, 1, 2 at image positions
      Output: last layer hidden state WITHOUT final RMSNorm, system turn stripped,
              `<|image_pad|>` spans dropped when VAE reference latents are present (`image_slots` recorded).
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import vulkantorch as vt

from .tokenizer import Qwen3VLTokenizer, IM_START_ID, IMAGE_PAD_ID


def preprocess_qwen3vl_image(img_rgb_01: np.ndarray, patch_size: int = 16, merge_size: int = 2,
                             min_pixels: int = 3136, max_pixels: int = 12845056) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Preprocess RGB float32 image [H, W, 3] in [0, 1] -> flattened 1-frame patches [N_patches, 3*16*16] & grid_thw.

    Matches comfy/text_encoders/qwen_vl.py::process_qwen2vl_images with mean=0.5, std=0.5.
    Because `w1` and `w2` of the temporal=2 Conv3d are summed into one weight matrix, we return
    the 1-frame patch vector `[grid_h*grid_w, 3*patch_size*patch_size]` (exact equivalent!).
    """
    img = np.asarray(img_rgb_01, dtype=np.float32)
    if img.ndim == 4:
        img = img[0]
    img = img[..., :3]
    H, W, _ = img.shape
    factor = patch_size * merge_size
    h_bar = round(H / factor) * factor
    w_bar = round(W / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((H * W) / max_pixels)
        h_bar = max(factor, math.floor(H / beta / factor) * factor)
        w_bar = max(factor, math.floor(W / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (H * W))
        h_bar = math.ceil(H * beta / factor) * factor
        w_bar = math.ceil(W * beta / factor) * factor

    if h_bar != H or w_bar != W:
        from PIL import Image
        pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
        pil = pil.resize((w_bar, h_bar), Image.BILINEAR)
        img = np.asarray(pil, dtype=np.float32) / 255.0

    # Normalize to [-1, 1] (mean=0.5, std=0.5) and HWC -> CHW
    norm = np.transpose((img - 0.5) / 0.5, (2, 0, 1))  # [3, h_bar, w_bar]
    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size
    # Exact merge-block patch order:
    # (3, grid_h//2, 2, 16, grid_w//2, 2, 16) -> permute (1, 4, 2, 5, 0, 3, 6) -> (grid_h*grid_w, 3*16*16)
    patches = norm.reshape(3, grid_h // merge_size, merge_size, patch_size,
                           grid_w // merge_size, merge_size, patch_size)
    patches = np.transpose(patches, (1, 4, 2, 5, 0, 3, 6))
    flat = np.ascontiguousarray(patches.reshape(grid_h * grid_w, 3 * patch_size * patch_size), dtype=np.float32)
    return flat, (1, grid_h, grid_w)


def _fast_pos_embed_interpolate(pos_embed_np: np.ndarray, grid_thw: Tuple[int, int, int],
                                merge_size: int = 2) -> np.ndarray:
    """Exact match to comfy/text_encoders/qwen35.py::Qwen35VisionModel.fast_pos_embed_interpolate."""
    t, h, w = grid_thw
    num_grid = int(round(math.sqrt(pos_embed_np.shape[0])))  # 48
    h_idxs = np.linspace(0.0, num_grid - 1, h, dtype=np.float32)
    w_idxs = np.linspace(0.0, num_grid - 1, w, dtype=np.float32)
    h_floor = np.floor(h_idxs).astype(np.int64)
    w_floor = np.floor(w_idxs).astype(np.int64)
    h_ceil = np.minimum(h_floor + 1, num_grid - 1)
    w_ceil = np.minimum(w_floor + 1, num_grid - 1)
    dh = h_idxs - h_floor
    dw = w_idxs - w_floor

    base_h = h_floor * num_grid
    base_h_ceil = h_ceil * num_grid

    idx00 = (base_h[:, None] + w_floor[None, :]).reshape(-1)
    idx01 = (base_h[:, None] + w_ceil[None, :]).reshape(-1)
    idx10 = (base_h_ceil[:, None] + w_floor[None, :]).reshape(-1)
    idx11 = (base_h_ceil[:, None] + w_ceil[None, :]).reshape(-1)

    w00 = ((1.0 - dh)[:, None] * (1.0 - dw)[None, :]).reshape(-1, 1)
    w01 = ((1.0 - dh)[:, None] * dw[None, :]).reshape(-1, 1)
    w10 = (dh[:, None] * (1.0 - dw)[None, :]).reshape(-1, 1)
    w11 = (dh[:, None] * dw[None, :]).reshape(-1, 1)

    out = (
        pos_embed_np[idx00] * w00
        + pos_embed_np[idx01] * w01
        + pos_embed_np[idx10] * w10
        + pos_embed_np[idx11] * w11
    )  # [h*w, D]
    out = out.reshape(h // merge_size, merge_size, w // merge_size, merge_size, -1)
    out = np.transpose(out, (0, 2, 1, 3, 4)).reshape(h * w, -1)
    if t > 1:
        out = np.tile(out, (t, 1))
    return np.ascontiguousarray(out, dtype=np.float32)


def _vision_rope_pos(grid_thw: Tuple[int, int, int], merge_size: int = 2) -> np.ndarray:
    """Build 4*N I32 position vector [pos_h, pos_w, 0, 0] for GGML_ROPE_TYPE_VISION (mode=24)."""
    t, h, w = grid_thw
    mh, mw = h // merge_size, w // merge_size
    br = np.arange(mh, dtype=np.int32)[:, None, None, None] * merge_size + np.arange(merge_size, dtype=np.int32)[None, None, :, None]
    bc = np.arange(mw, dtype=np.int32)[None, :, None, None] * merge_size + np.arange(merge_size, dtype=np.int32)[None, None, None, :]
    row_idx = np.broadcast_to(br, (mh, mw, merge_size, merge_size)).reshape(-1)
    col_idx = np.broadcast_to(bc, (mh, mw, merge_size, merge_size)).reshape(-1)
    if t > 1:
        row_idx = np.tile(row_idx, t)
        col_idx = np.tile(col_idx, t)
    zeros = np.zeros_like(row_idx)
    return np.ascontiguousarray(np.concatenate([row_idx, col_idx, zeros, zeros]), dtype=np.int32)


def _build_mrope_positions(embeds_info: List[dict], seq_len: int) -> np.ndarray:
    """Exact match to comfy/text_encoders/qwen_vl.py::qwen2vl_mrope_position_ids -> 4*seq_len I32 for IMROPE."""
    if not embeds_info:
        p = np.arange(seq_len, dtype=np.int32)
        return np.ascontiguousarray(np.concatenate([p, p, p, np.zeros(seq_len, dtype=np.int32)]))

    pos = np.zeros((3, seq_len), dtype=np.int32)
    offset = 0
    first = True
    for e in embeds_info:
        _, grid_h, grid_w = e["grid"]
        start = e["index"]
        size = e["size"]
        end = start + size
        if first:
            pos[:, :start] = np.arange(0, start, dtype=np.int32)[None, :]
            first = False
        len_max = max(1, grid_h, grid_w) // 2
        start_next = len_max + start
        pos[:, end:] = np.arange(start_next + offset, start_next + (seq_len - end) + offset, dtype=np.int32)[None, :]
        pos[0, start:end] = start + offset
        gh2 = grid_h // 2
        gw2 = grid_w // 2
        # H coordinate repeats across columns (each row index repeated gw2 times)
        h_vals = np.repeat(np.arange(start + offset, start + gh2 + offset, dtype=np.int32),
                           math.ceil(size / gh2))[:size]
        # W coordinate tiles across rows
        w_vals = np.tile(np.arange(start + offset, start + gw2 + offset, dtype=np.int32),
                         math.ceil(size / gw2))[:size]
        pos[1, start:end] = h_vals
        pos[2, start:end] = w_vals
        offset += len_max - size
    zeros = np.zeros(seq_len, dtype=np.int32)
    return np.ascontiguousarray(np.concatenate([pos[0], pos[1], pos[2], zeros]), dtype=np.int32)


class Qwen3VLVisionTower:
    """Qwen3-VL 27-layer ViT + 3x DeepStack mergers loaded from mmproj GGUF."""

    DEPTH = 27
    HIDDEN = 1152
    HEADS = 16
    HEAD_DIM = 72
    MERGE_SIZE = 2
    MERGE_DIM = 1152 * 4  # 4608
    OUT_DIM = 4096
    DEEPSTACK_LAYERS = (8, 16, 24)

    def __init__(self, mmproj_path: str, rt: vt.Runtime, f32acc: bool = True):
        self.rt = rt
        self.dev = rt.gpu()
        self.f32acc = f32acc
        self.gf = vt.GgufFile(mmproj_path, self.dev, 1 << 30)
        self.w: Dict[str, vt.Tensor] = {}
        self._extra_mems: List[vt.Memory] = []

        # Load patch_embed weights (sum temporal frame 0 & 1 since static images repeat frame twice)
        w0 = self.gf.tensor("v.patch_embd.weight", dtype=vt.F32).numpy().reshape(self.HIDDEN, -1)
        w1 = self.gf.tensor("v.patch_embd.weight.1", dtype=vt.F32).numpy().reshape(self.HIDDEN, -1)
        w_sum = np.ascontiguousarray((w0 + w1).astype(np.float16))
        mem_p = vt.Memory(self.dev, w_sum.nbytes)
        self._extra_mems.append(mem_p)
        self.w["patch_w"] = mem_p.tensor(list(w_sum.shape), vt.F16, w_sum.tobytes())
        self.w["patch_b"] = self.gf.tensor("v.patch_embd.bias")

        # Keep position_embd on CPU NumPy for fast exact bilinear interpolation
        self.pos_embed_np = self.gf.tensor("v.position_embd.weight", dtype=vt.F32).numpy()

        # Load all 27 blocks, post_ln, main merger, and 3 deepstack mergers
        for name in self.gf.names():
            if name in ("v.patch_embd.weight", "v.patch_embd.weight.1", "v.patch_embd.bias", "v.position_embd.weight"):
                continue
            tname = self.gf.type_name(name)
            shape = self.gf.shape(name)
            if len(shape) == 1 and tname in ("bf16", "f16"):
                self.w[name] = self.gf.tensor(name, dtype=vt.F32)
            elif tname == "bf16":
                self.w[name] = self.gf.tensor(name, dtype=vt.F16)
            else:
                self.w[name] = self.gf.tensor(name)

    def _ln(self, x: vt.Tensor, w: vt.Tensor, b: vt.Tensor) -> vt.Tensor:
        return vt.add(vt.mul(vt.layer_norm(x, 1e-6), w), b)

    def _merger(self, x: vt.Tensor, n_merged: int, ln_w: vt.Tensor, ln_b: vt.Tensor,
                fc1_w: vt.Tensor, fc1_b: vt.Tensor, fc2_w: vt.Tensor, fc2_b: vt.Tensor,
                postshuffle_norm: bool) -> vt.Tensor:
        if postshuffle_norm:
            # DeepStack merger: reshape [N_merged, 4608] THEN LayerNorm(4608)
            x = x.reshape(n_merged, self.MERGE_DIM)
            x = self._ln(x, ln_w, ln_b)
        else:
            # Main merger: LayerNorm(1152) THEN reshape [N_merged, 4608]
            x = self._ln(x, ln_w, ln_b).reshape(n_merged, self.MERGE_DIM)
        x = vt.gelu_erf(vt.add(vt.linear(x, fc1_w), fc1_b))
        return vt.add(vt.linear(x, fc2_w), fc2_b)

    def encode_image(self, img_rgb_01: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], Tuple[int, int, int]]:
        """Encode one RGB float32 [0,1] image -> (merged [N_vis, 4096], deepstack[3 x [N_vis, 4096]], grid_thw)."""
        patches_np, grid_thw = preprocess_qwen3vl_image(img_rgb_01)
        n_tok = patches_np.shape[0]
        n_merged = n_tok // (self.MERGE_SIZE * self.MERGE_SIZE)
        pos_emb_np = _fast_pos_embed_interpolate(self.pos_embed_np, grid_thw, self.MERGE_SIZE)
        rope_pos_np = _vision_rope_pos(grid_thw, self.MERGE_SIZE)

        scale = self.HEAD_DIM ** -0.5
        nb1_qkv = 3 * self.HIDDEN * 4
        nb_h = self.HEAD_DIM * 4

        g = vt.Graph(self.rt, max_nodes=4096)
        g.set_matmul_f32acc(self.f32acc)
        with g:
            px = g.input([n_tok, patches_np.shape[1]], patches_np)
            pe_in = g.input([n_tok, self.HIDDEN], pos_emb_np)
            rpos = g.input_i32([4 * n_tok], rope_pos_np)

            x = vt.add(vt.add(vt.linear(px, self.w["patch_w"]), self.w["patch_b"]), pe_in)

            ds_outs: List[vt.Tensor] = []
            for i in range(self.DEPTH):
                bp = f"v.blk.{i}"
                h = self._ln(x, self.w[f"{bp}.ln1.weight"], self.w[f"{bp}.ln1.bias"])
                qkv = vt.add(vt.linear(h, self.w[f"{bp}.attn_qkv.weight"]), self.w[f"{bp}.attn_qkv.bias"])
                # qkv: [n_tok, 3 * HIDDEN] -> split into Q, K, V [n_tok, H, D]
                q = vt.contiguous(vt.view_2d(qkv, self.HIDDEN, n_tok, nb1_qkv, 0)).reshape(n_tok, self.HEADS, self.HEAD_DIM)
                k = vt.contiguous(vt.view_2d(qkv, self.HIDDEN, n_tok, nb1_qkv, self.HIDDEN * 4)).reshape(n_tok, self.HEADS, self.HEAD_DIM)
                v = vt.contiguous(vt.view_2d(qkv, self.HIDDEN, n_tok, nb1_qkv, 2 * self.HIDDEN * 4)).reshape(n_tok, self.HEADS, self.HEAD_DIM)

                # Vision 2D RoPE (mode=24, n_dims=36, sections=[18, 18, 0, 0], freq_base=10000)
                q = vt.rope_multi(q, rpos, 36, [18, 18, 0, 0], 24, 0, 10000.0)
                k = vt.rope_multi(k, rpos, 36, [18, 18, 0, 0], 24, 0, 10000.0)

                # Transpose [N, H, D] -> [H, N, D] for flash_attn; cast K/V to F16
                q = vt.contiguous(vt.permute_pt(q, 0, 2, 1, 3))
                k = vt.cast(vt.contiguous(vt.permute_pt(k, 0, 2, 1, 3)), vt.F16)
                v = vt.cast(vt.contiguous(vt.permute_pt(v, 0, 2, 1, 3)), vt.F16)

                attn = vt.flash_attn(q, k, v, None, scale).reshape(n_tok, self.HIDDEN)
                attn = vt.add(vt.linear(attn, self.w[f"{bp}.attn_out.weight"]), self.w[f"{bp}.attn_out.bias"])
                x = vt.add(x, attn)

                h2 = self._ln(x, self.w[f"{bp}.ln2.weight"], self.w[f"{bp}.ln2.bias"])
                mlp = vt.gelu(vt.add(vt.linear(h2, self.w[f"{bp}.ffn_up.weight"]), self.w[f"{bp}.ffn_up.bias"]))
                mlp = vt.add(vt.linear(mlp, self.w[f"{bp}.ffn_down.weight"]), self.w[f"{bp}.ffn_down.bias"])
                x = vt.add(x, mlp)

                if i in self.DEEPSTACK_LAYERS:
                    dp = f"v.deepstack.{i}"
                    ds = self._merger(
                        x, n_merged,
                        self.w[f"{dp}.norm.weight"], self.w[f"{dp}.norm.bias"],
                        self.w[f"{dp}.fc1.weight"], self.w[f"{dp}.fc1.bias"],
                        self.w[f"{dp}.fc2.weight"], self.w[f"{dp}.fc2.bias"],
                        postshuffle_norm=True,
                    )
                    ds_outs.append(ds)

            merged = self._merger(
                x, n_merged,
                self.w["v.post_ln.weight"], self.w["v.post_ln.bias"],
                self.w["mm.0.weight"], self.w["mm.0.bias"],
                self.w["mm.2.weight"], self.w["mm.2.bias"],
                postshuffle_norm=False,
            )
            g.output(merged, *ds_outs)

        g.compute()
        return merged.numpy(), [d.numpy() for d in ds_outs], grid_thw


class Qwen3VLEncoder:
    """Full Qwen3-VL 8B + Vision Tower encoder for Qwen-Image 2.1 conditioning."""

    NUM_LAYERS = 36
    HIDDEN = 4096
    NUM_HEADS = 32
    NUM_KV_HEADS = 8
    HEAD_DIM = 128
    EPS = 1e-6
    ROPE_THETA = 5000000.0
    ROPE_SECTIONS = [24, 20, 20, 0]
    ROPE_MODE_IMROPE = 40

    def __init__(self, llm_gguf_path: str, mmproj_gguf_path: Optional[str], rt: vt.Runtime,
                 f32acc: bool = True):
        self.rt = rt
        self.dev = rt.gpu()
        self.f32acc = f32acc
        self.tokenizer = Qwen3VLTokenizer(llm_gguf_path)
        self.vision = Qwen3VLVisionTower(mmproj_gguf_path, rt, f32acc=f32acc) if mmproj_gguf_path else None

        self.gf = vt.GgufFile(llm_gguf_path, self.dev, 1 << 30)
        self.w: Dict[str, vt.Tensor] = {}
        # Load token_embd + 36 transformer blocks (skip unused output.weight & output_norm.weight!)
        self.w["token_embd.weight"] = self.gf.tensor("token_embd.weight")
        for i in range(self.NUM_LAYERS):
            for suffix in (
                "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
                "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            ):
                k = f"blk.{i}.{suffix}"
                self.w[k] = self.gf.tensor(k)

    def _embed_tokens_np(self, token_ids: List[int]) -> np.ndarray:
        ids_np = np.asarray(token_ids, dtype=np.int32)
        g = vt.Graph(self.rt)
        with g:
            idx = g.input_i32([len(token_ids)], ids_np)
            emb = vt.get_rows(self.w["token_embd.weight"], idx)
            g.output(emb)
        g.compute()
        return emb.numpy()

    def encode(self, prompt: str, images_rgb_01: Optional[List[np.ndarray]] = None,
               keep_vision: bool = False, prevent_empty_text: bool = True) -> Tuple[np.ndarray, List[int]]:
        """Encode prompt (+ optional reference RGB images) -> (context [1, T, 4096], image_slots)."""
        images_rgb_01 = images_rgb_01 or []
        raw_tokens = self.tokenizer.format_qwen_image21(
            prompt, num_images=len(images_rgb_01), prevent_empty_text=prevent_empty_text
        )

        # 1. Encode each image through Vision Tower
        vis_results = []
        if images_rgb_01:
            assert self.vision is not None, "mmproj GGUF is required when encoding reference images"
            for img in images_rgb_01:
                vis_results.append(self.vision.encode_image(img))

        # 2. Splice text embeddings & vision embeddings; record image_spans & embeds_info
        text_embs = self._embed_tokens_np(raw_tokens)  # [len(raw_tokens), 4096]
        chunks: List[np.ndarray] = []
        embeds_info: List[dict] = []
        image_spans: List[Tuple[int, int]] = []
        im_starts: List[int] = []
        deepstack_full: Optional[List[np.ndarray]] = None
        vis_idx = 0
        cursor = 0

        for idx, tid in enumerate(raw_tokens):
            if tid == IM_START_ID:
                im_starts.append(cursor)
            if tid == IMAGE_PAD_ID and vis_idx < len(vis_results):
                merged, ds_list, grid_thw = vis_results[vis_idx]
                vis_idx += 1
                size = merged.shape[0]
                chunks.append(merged)
                embeds_info.append({"type": "image", "index": cursor, "size": size, "grid": grid_thw})
                image_spans.append((cursor, size))
                if deepstack_full is None:
                    deepstack_full = [np.zeros((0, self.HIDDEN), dtype=np.float32) for _ in ds_list]
                cursor += size
            else:
                chunks.append(text_embs[idx:idx + 1])
                cursor += 1

        seq_len = cursor
        x_in_np = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)  # [seq_len, 4096]

        # Build dense DeepStack additive buffers [seq_len, 4096] (0 at text positions, ds at image positions)
        # Adding dense [seq_len, 4096] in layers 0, 1, 2 is a single 0.05 ms vt.add with zero scatter overhead!
        ds_dense: List[np.ndarray] = []
        if vis_results:
            for layer_i in range(len(vis_results[0][1])):
                buf = np.zeros((seq_len, self.HIDDEN), dtype=np.float32)
                for (start, size), (_, ds_list, _) in zip(image_spans, vis_results):
                    buf[start:start + size] = ds_list[layer_i]
                ds_dense.append(buf)

        # Build IMROPE 4*seq_len positions and causal F16 attention mask
        mrope_pos_np = _build_mrope_positions(embeds_info, seq_len)
        causal_mask_np = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float16), k=1)

        # 3. Run 36-layer Qwen3-VL Transformer on Vulkan (NO final RMSNorm!)
        scale = self.HEAD_DIM ** -0.5
        g = vt.Graph(self.rt, max_nodes=4096)
        g.set_matmul_f32acc(self.f32acc)
        with g:
            x = g.input([seq_len, self.HIDDEN], x_in_np)
            pos = g.input_i32([4 * seq_len], mrope_pos_np)
            mask = g.input_f16([seq_len, seq_len], causal_mask_np)
            ds_tensors = [g.input([seq_len, self.HIDDEN], d) for d in ds_dense]

            for i in range(self.NUM_LAYERS):
                bp = f"blk.{i}"
                h = vt.mul(vt.rms_norm(x, self.EPS), self.w[f"{bp}.attn_norm.weight"])
                q = vt.linear(h, self.w[f"{bp}.attn_q.weight"]).reshape(seq_len, self.NUM_HEADS, self.HEAD_DIM)
                k = vt.linear(h, self.w[f"{bp}.attn_k.weight"]).reshape(seq_len, self.NUM_KV_HEADS, self.HEAD_DIM)
                v = vt.linear(h, self.w[f"{bp}.attn_v.weight"]).reshape(seq_len, self.NUM_KV_HEADS, self.HEAD_DIM)

                # QK-RMSNorm + Interleaved MRoPE (mode=40, sections=[24, 20, 20, 0], theta=5e6)
                # Note: ggml-vulkan automatically fuses RMS_NORM + MUL + ROPE!
                q = vt.mul(vt.rms_norm(q, self.EPS), self.w[f"{bp}.attn_q_norm.weight"])
                q = vt.rope_multi(q, pos, self.HEAD_DIM, self.ROPE_SECTIONS, self.ROPE_MODE_IMROPE, 262144, self.ROPE_THETA)
                k = vt.mul(vt.rms_norm(k, self.EPS), self.w[f"{bp}.attn_k_norm.weight"])
                k = vt.rope_multi(k, pos, self.HEAD_DIM, self.ROPE_SECTIONS, self.ROPE_MODE_IMROPE, 262144, self.ROPE_THETA)

                # Transpose [T, H, D] -> [H, T, D] for flash_attn; cast K/V to F16
                q = vt.contiguous(vt.permute_pt(q, 0, 2, 1, 3))
                k = vt.cast(vt.contiguous(vt.permute_pt(k, 0, 2, 1, 3)), vt.F16)
                v = vt.cast(vt.contiguous(vt.permute_pt(v, 0, 2, 1, 3)), vt.F16)

                attn = vt.flash_attn(q, k, v, mask, scale).reshape(seq_len, self.HIDDEN)
                x = vt.add(x, vt.linear(attn, self.w[f"{bp}.attn_output.weight"]))

                h2 = vt.mul(vt.rms_norm(x, self.EPS), self.w[f"{bp}.ffn_norm.weight"])
                gate = vt.linear(h2, self.w[f"{bp}.ffn_gate.weight"])
                up = vt.linear(h2, self.w[f"{bp}.ffn_up.weight"])
                mlp = vt.linear(vt.swiglu_split(gate, up), self.w[f"{bp}.ffn_down.weight"])
                x = vt.add(x, mlp)

                # DeepStack injection into layers 0, 1, 2
                if i < len(ds_tensors):
                    x = vt.add(x, ds_tensors[i])

            g.output(x)

        g.compute()
        hidden = x.numpy()  # [seq_len, 4096]

        # 4. Exact post-processing from comfy/text_encoders/qwen_image21.py::encode_token_weights
        keep = np.ones(seq_len, dtype=bool)
        if len(im_starts) > 1:
            keep[:im_starts[1]] = False

        image_slots: List[int] = []
        if not keep_vision:
            for start, size in image_spans:
                keep[start:start + size] = False
                image_slots.append(int(keep[:start].sum()))

        out = np.ascontiguousarray(hidden[keep][None, :, :], dtype=np.float32)  # [1, T_kept, 4096]
        return out, image_slots
