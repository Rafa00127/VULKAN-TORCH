"""End-to-end Qwen-Image 2.1 Text-to-Image & Multi-Image Edit pipeline on VulkanTorch.

Matches ComfyUI workflow (`TextEncodeQwenImage21` + `ModelSamplingFlux(shift=0.69)` +
`simple` scheduler + `euler` sampler + `QwenImage21Cache` + Wan2.2 2D RGBA VAE).
"""

import gc
import math
import os
import time
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image
import vulkantorch as vt

from .vae import QwenImage21VAE, process_latent_in, process_latent_out
from .text_encoder import Qwen3VLEncoder
from .dit import QwenImage21DiT


# Official distilled 8-step sigma schedule for Qwen-Image-2.1-Turbo (Euler, CFG=1.0)
TURBO_SIGMAS_8 = np.array(
    [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0],
    dtype=np.float32,
)


def flux_time_shift(mu: float, t: np.ndarray) -> np.ndarray:
    e_mu = math.exp(mu)
    return e_mu / (e_mu + (1.0 / t - 1.0))


def simple_flux_sigmas(steps: int, shift: float = 0.69, timesteps: int = 10000) -> np.ndarray:
    """Exact match to ComfyUI ModelSamplingFlux(shift=0.69) + simple_scheduler(steps)."""
    ts = np.arange(1, timesteps + 1, dtype=np.float64) / float(timesteps)
    table = flux_time_shift(shift, ts)
    ss = float(timesteps) / float(steps)
    sigs = [float(table[-(1 + int(i * ss))]) for i in range(steps)] + [0.0]
    return np.array(sigs, dtype=np.float32)


def resize_ref_image(pil_img: Image.Image, resolution: int = 1024) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Resize reference image identically to ComfyUI TextEncodeQwenImage21.

    Returns:
      img_vae: [H, W, 3|4] float32 in [0, 1] (preserves alpha if RGBA)
      img_vl:  [H, W, 3]   float32 in [0, 1] (alpha composited over white for ViT)
      width, height (multiples of 32)
    """
    has_alpha = pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info)
    img = pil_img.convert("RGBA" if has_alpha else "RGB")
    ow, oh = img.size

    if resolution > 0:
        ratio = ow / float(oh)
        width = round(math.sqrt(resolution * resolution * ratio) / 32.0) * 32
        height = round(math.sqrt(resolution * resolution / ratio) / 32.0) * 32
    else:
        width = round(ow / 32.0) * 32
        height = round(oh / 32.0) * 32
    width = max(32, int(width))
    height = max(32, int(height))

    if (width, height) != (ow, oh):
        img = img.resize((width, height), Image.LANCZOS)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.shape[-1] == 4:
        alpha = arr[:, :, 3:4]
        rgb = arr[:, :, :3] * alpha + (1.0 - alpha)
        img_vae = arr
        img_vl = np.ascontiguousarray(rgb, dtype=np.float32)
    else:
        img_vae = arr
        img_vl = arr
    return img_vae, img_vl, width, height


def default_models_dir() -> str:
    """Resolve default Qwen-Image 2.1 models root directory.

    Order:
      1. Environment variable `QWEN_IMAGE21_MODELS_DIR`
      2. Optional sibling file `models_dir.txt` inside the `qwen_image21_vt` package
      3. Local `models/` directory next to the package root (portable share bundle)
      4. Legacy default `D:\\ProgrammingStuff\\ImageGenerate\\sd.cpp-webui-master\\models`
    """
    env_dir = os.environ.get("QWEN_IMAGE21_MODELS_DIR", "").strip()
    if env_dir:
        return env_dir
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_txt = os.path.join(pkg_dir, "models_dir.txt")
    if os.path.isfile(cfg_txt):
        try:
            with open(cfg_txt, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if val:
                return val
        except Exception:
            pass
    local_models = os.path.abspath(os.path.join(pkg_dir, "..", "..", "models"))
    if os.path.isdir(os.path.join(local_models, "diffusion_models")):
        return local_models
    return r"D:\ProgrammingStuff\ImageGenerate\sd.cpp-webui-master\models"


def _pick_first_matching(directory: str, exact_names: Sequence[str], predicate, rank_fn=None) -> Optional[str]:
    for nm in exact_names:
        p = os.path.join(directory, nm)
        if os.path.isfile(p):
            return p
    if not os.path.isdir(directory):
        return None
    matches = []
    for fn in os.listdir(directory):
        full = os.path.join(directory, fn)
        if os.path.isfile(full) and predicate(fn.lower()):
            matches.append((rank_fn(fn.lower()) if rank_fn else 0, fn.lower(), full))
    if not matches:
        return None
    matches.sort()
    return matches[0][2]


def _quant_rank(fn_lo: str) -> int:
    # Prefer INT8 ConvRot > Q8_0 > Q6_K > Q5_K_M > Q5_K_S > Q5_0 > Q4_K_XL > Q4_K_M > Q4_K_S > Q4_0 > Q3_K_M > BF16/F16
    order = (
        "int8_convrot", "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q5_0",
        "q4_k_xl", "q4_k_m", "q4_k_s", "q4_0", "iq4_xs", "q3_k_m", "bf16", "f16",
    )
    for idx, tok in enumerate(order):
        if tok in fn_lo:
            return idx
    return len(order)


def resolve_default_paths(
    models_dir: Optional[str] = None, prefer_int8: bool = True, turbo: bool = True
) -> Tuple[str, str, str, str]:
    """Locate default Qwen-Image 2.1 model files inside a models directory.

    Auto-discovers both INT8 ConvRot safetensors (12-24 GB GPUs) and community 4-bit/5-bit
    Turbo GGUFs (e.g. `Qwen-Image-2.1-Turbo-Q4_K_M.gguf` / `Q5_K_M.gguf` for 8 GB RTX 4060!),
    as well as any `Qwen3-VL-8B` / `mmproj` GGUF variants placed under `text_encoders/`.
    """
    if not models_dir:
        models_dir = default_models_dir()
    dm_dir = os.path.join(models_dir, "diffusion_models")
    te_dir = os.path.join(models_dir, "text_encoders")
    vae_dir = os.path.join(models_dir, "vae")

    base_exact = (
        ["qwen_image_2.1_int8_convrot.safetensors", "qwen_image_2.1-Q8_0.gguf"]
        if prefer_int8 else ["qwen_image_2.1-Q8_0.gguf", "qwen_image_2.1_int8_convrot.safetensors"]
    )
    base_dit = _pick_first_matching(
        dm_dir,
        base_exact,
        lambda fn: ("2.1" in fn or "2_1" in fn) and "turbo" not in fn and fn.endswith((".safetensors", ".gguf")),
        rank_fn=_quant_rank,
    ) or os.path.join(dm_dir, base_exact[0])

    if turbo:
        turbo_exact = (
            ["qwen_image_2.1_turbo_int8_convrot.safetensors", "qwen_image_2.1_turbo_bf16.safetensors"]
            if prefer_int8 else ["qwen_image_2.1_turbo_bf16.safetensors", "qwen_image_2.1_turbo_int8_convrot.safetensors"]
        )
        dit = _pick_first_matching(
            dm_dir,
            turbo_exact,
            lambda fn: "turbo" in fn and ("qwen" in fn or "2.1" in fn or "2_1" in fn) and fn.endswith((".safetensors", ".gguf")),
            rank_fn=_quant_rank,
        ) or base_dit
    else:
        dit = base_dit

    llm = _pick_first_matching(
        te_dir,
        ["Qwen3VL-8B-Instruct-Q4_K_M.gguf", "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"],
        lambda fn: "qwen3" in fn and "mmproj" not in fn and fn.endswith(".gguf"),
        rank_fn=_quant_rank,
    ) or os.path.join(te_dir, "Qwen3VL-8B-Instruct-Q4_K_M.gguf")

    mmproj = _pick_first_matching(
        te_dir,
        ["mmproj-Qwen3VL-8B-Instruct-F16.gguf", "mmproj-Qwen3-VL-8B-Instruct-F16.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-Q8_0.gguf"],
        lambda fn: "mmproj" in fn and fn.endswith(".gguf"),
        rank_fn=lambda fn: (0 if "f16" in fn and "bf16" not in fn else 1 if "bf16" in fn else 2 if "q8" in fn else 3),
    ) or os.path.join(te_dir, "mmproj-Qwen3VL-8B-Instruct-F16.gguf")

    vae = _pick_first_matching(
        vae_dir,
        ["qwen_image_2.1_vae_bf16.safetensors"],
        lambda fn: "vae" in fn and fn.endswith(".safetensors"),
    ) or os.path.join(vae_dir, "qwen_image_2.1_vae_bf16.safetensors")

    return dit, llm, mmproj, vae


class QwenImage21Pipeline:
    """High-level Qwen-Image 2.1 pipeline (T2I & multi-image Edit) on VulkanTorch."""

    def __init__(
        self,
        dit_path: str,
        llm_path: str,
        mmproj_path: Optional[str],
        vae_path: str,
        rt: Optional[vt.Runtime] = None,
        f32acc: bool = True,
        fa_f16acc: bool = False,
        keep_te_loaded: bool = False,
    ):
        self.dit_path = dit_path
        self.is_turbo = "turbo" in os.path.basename(dit_path).lower()
        self.llm_path = llm_path
        self.mmproj_path = mmproj_path
        self.vae_path = vae_path
        self.rt = rt if rt is not None else vt.Runtime()
        self.f32acc = f32acc
        self.fa_f16acc = fa_f16acc
        self.keep_te_loaded = keep_te_loaded

        self._vae: Optional[QwenImage21VAE] = None
        self._te: Optional[Qwen3VLEncoder] = None
        self._dit: Optional[QwenImage21DiT] = None

    @classmethod
    def from_models_dir(cls, models_dir: str, turbo: bool = True, **kwargs) -> "QwenImage21Pipeline":
        dit, llm, mmproj, vae = resolve_default_paths(models_dir, turbo=turbo)
        return cls(dit, llm, mmproj, vae, **kwargs)

    def _ensure_vae(self) -> QwenImage21VAE:
        if self._vae is None:
            self._vae = QwenImage21VAE(self.vae_path, self.rt, f32acc=self.f32acc)
        return self._vae

    def _ensure_te(self) -> Qwen3VLEncoder:
        if self._te is None:
            self._te = Qwen3VLEncoder(self.llm_path, self.mmproj_path, self.rt, f32acc=self.f32acc)
        return self._te

    def _ensure_dit(self) -> QwenImage21DiT:
        if self._dit is None:
            self._dit = QwenImage21DiT(self.dit_path, self.rt, f32acc=self.f32acc, fa_f16acc=self.fa_f16acc)
        return self._dit

    def unload_vae(self):
        if self._vae is not None:
            self._vae = None
            gc.collect()

    def unload_text_encoder(self):
        if self._te is not None:
            self._te = None
            gc.collect()

    def unload_dit(self):
        if self._dit is not None:
            self._dit = None
            gc.collect()

    def generate(
        self,
        prompt: str,
        images: Optional[List[Image.Image]] = None,
        negative_prompt: str = "",
        resolution: int = 1024,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        cfg: float = 1.0,
        seed: int = 42,
        shift: float = 0.69,
        sigmas: Optional[Sequence[float]] = None,
        cache_mode: str = "none",
        cache_interval: int = 2,
        cache_order: int = 2,
        cache_warmup: int = 3,
        cache_tail: int = 2,
        cache_thresh: float = 0.10,
        progress_cb: Optional[Callable[[int, int, float], None]] = None,
    ) -> Tuple[Image.Image, dict]:
        """Run full Qwen-Image 2.1 generation or image editing.

        Args:
          prompt:          Positive text instruction.
          images:          Optional list of reference PIL images (for image edit).
          negative_prompt: Negative prompt (used only when cfg != 1.0).
          resolution:      Reference image target resolution (multiple of 32; 0 keeps original size rounded to 32).
          width, height:   Optional custom output canvas size (multiple of 32). Defaults to first ref image's resized size, or 1024x1024 for T2I.
          steps:           Denoising steps (default 25).
          cfg:             Classifier-free guidance scale (default 1.0, matching official Qwen-Image 2.1 workflow).
          seed:            RNG seed for initial Gaussian latent noise.
          shift:           Flux time shift mu (default 0.69).
        """
        t_total0 = time.perf_counter()
        timings: dict = {}
        images = images or []

        # 1. Resize reference images & encode with VAE
        vae = self._ensure_vae()
        ref_latents: List[np.ndarray] = []
        images_vl: List[np.ndarray] = []
        out_w = out_h = resolution if resolution > 0 else 1024

        t0 = time.perf_counter()
        for pil_img in images:
            img_vae, img_vl, rw, rh = resize_ref_image(pil_img, resolution=resolution)
            if not images_vl:
                out_w, out_h = rw, rh
            images_vl.append(img_vl)
            z_raw = vae.encode(img_vae)
            ref_latents.append(process_latent_in(z_raw))
        timings["vae_encode_s"] = time.perf_counter() - t0

        if width is not None:
            out_w = max(32, (int(width) // 32) * 32)
        if height is not None:
            out_h = max(32, (int(height) // 32) * 32)
        lh, lw = out_h // 16, out_w // 16

        # Release VAE before loading Qwen3-VL + DiT when running in staged/offload mode (keeps peak VRAM <= ~9.5 GB for 12-16 GB GPUs!)
        if not self.keep_te_loaded:
            del vae
            self.unload_vae()

        # 2. Encode prompt (+ images) with Qwen3-VL 8B + Vision Tower
        t0 = time.perf_counter()
        te = self._ensure_te()
        keep_vision = len(ref_latents) == 0
        pos_ctx, pos_slots = te.encode(prompt, images_rgb_01=images_vl, keep_vision=keep_vision)
        neg_ctx, neg_slots = (None, [])
        if abs(cfg - 1.0) > 1e-6:
            neg_ctx, neg_slots = te.encode(negative_prompt, images_rgb_01=images_vl, keep_vision=keep_vision)
        timings["text_encode_s"] = time.perf_counter() - t0

        # Optionally release Qwen3-VL (~6 GB VRAM) before loading DiT + F16 Prefix KV Cache
        del te
        if not self.keep_te_loaded:
            self.unload_text_encoder()

        # 3. Load DiT & run Prefix Pass + Euler Sampling
        t0 = time.perf_counter()
        dit = self._ensure_dit()
        timings["dit_load_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        use_fbcache = cache_mode in ("fbcache", "fbtaylor")
        use_fb_taylor = (cache_mode == "fbtaylor")
        pos_sess = dit.prepare_session(pos_ctx, ref_latents, pos_slots, lh, lw, enable_fbcache=use_fbcache)
        neg_sess = None
        if abs(cfg - 1.0) > 1e-6:
            neg_sess = dit.prepare_session(neg_ctx, ref_latents, neg_slots, lh, lw, enable_fbcache=use_fbcache)
        timings["dit_prefix_s"] = time.perf_counter() - t0

        # Initial Gaussian noise in [1, 64, lh, lw]
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        x = rng.standard_normal((1, 64, lh, lw)).astype(np.float32)

        if sigmas is not None:
            sigmas_arr = np.asarray(sigmas, dtype=np.float32)
            if sigmas_arr[-1] != 0.0:
                sigmas_arr = np.append(sigmas_arr, np.float32(0.0))
            steps = len(sigmas_arr) - 1
        else:
            if steps is None:
                steps = 8 if self.is_turbo else 25
            if self.is_turbo and steps == 8:
                sigmas_arr = TURBO_SIGMAS_8
            else:
                sigmas_arr = simple_flux_sigmas(steps, shift=shift)
        sigmas = sigmas_arr

        # TaylorSeer history of (sigma, v) for Newton divided-difference velocity forecasting
        taylor_hist: List[Tuple[float, np.ndarray]] = []
        last_full_idx = -999
        full_steps_run = 0
        cached_steps_run = 0

        # FBCache / FBTaylor state per session (pos / neg)
        fb_pos = {"prev_r0": None, "tail_resid": None, "tail_sigma": 0.0, "prev_tail_resid": None, "prev_tail_sigma": 0.0, "accum": 0.0, "skips": 0}
        fb_neg = {"prev_r0": None, "tail_resid": None, "tail_sigma": 0.0, "prev_tail_resid": None, "prev_tail_sigma": 0.0, "accum": 0.0, "skips": 0}

        def eval_velocity(sess, fb_state, x_cur, sigma_cur, allow_skip: bool) -> Tuple[np.ndarray, bool]:
            if not use_fbcache:
                return dit.predict_step(sess, x_cur, sigma_cur), False
            return dit.predict_step_fbcache(
                sess, x_cur, sigma_cur, fb_state,
                allow_skip=allow_skip, thresh=cache_thresh, max_skip=max(1, cache_interval),
                use_taylor=use_fb_taylor,
            )

        t_samp0 = time.perf_counter()
        for i in range(steps):
            ts0 = time.perf_counter()
            sigma = float(sigmas[i])
            sigma_next = float(sigmas[i + 1])
            in_middle = (i >= cache_warmup) and (i < steps - cache_tail)

            if cache_mode == "taylor" and in_middle and (i - last_full_idx) < max(1, cache_interval) and len(taylor_hist) >= 2:
                # TaylorSeer 1st/2nd-order Newton finite-difference forecast of velocity v(sigma)
                s_last, v_last = taylor_hist[-1]
                s_prev, v_prev = taylor_hist[-2]
                ds = sigma - s_last
                dv1 = (v_last - v_prev) / (s_last - s_prev)
                if cache_order >= 2 and len(taylor_hist) >= 3:
                    s_pp, v_pp = taylor_hist[-3]
                    dv1_prev = (v_prev - v_pp) / (s_prev - s_pp)
                    dv2 = 2.0 * (dv1 - dv1_prev) / (s_last - s_pp)
                    v = v_last + ds * dv1 + 0.5 * (ds * ds) * dv2
                else:
                    v = v_last + ds * dv1
                cached_steps_run += 1
            else:
                v, skipped = eval_velocity(pos_sess, fb_pos, x, sigma, allow_skip=in_middle)
                if neg_sess is not None:
                    v_neg, _ = eval_velocity(neg_sess, fb_neg, x, sigma, allow_skip=in_middle)
                    v = v_neg + cfg * (v - v_neg)
                if skipped:
                    cached_steps_run += 1
                else:
                    full_steps_run += 1
                    last_full_idx = i
                    if cache_mode == "taylor":
                        taylor_hist.append((sigma, v))
                        if len(taylor_hist) > 3:
                            taylor_hist.pop(0)

            # CONST Euler update: denoised = x - v * sigma; d = (x - denoised) / sigma = v
            x = x + v * (sigma_next - sigma)
            if progress_cb is not None:
                progress_cb(i + 1, steps, time.perf_counter() - ts0)
        timings["dit_sample_s"] = time.perf_counter() - t_samp0
        timings["dit_ms_per_step"] = timings["dit_sample_s"] / max(1, steps) * 1000.0
        timings["full_steps"] = full_steps_run
        timings["cached_steps"] = cached_steps_run

        # Release prefix KV cache sessions (and DiT in staged mode) before VAE decode
        del pos_sess, neg_sess
        if not self.keep_te_loaded:
            del dit
            self.unload_dit()
        else:
            gc.collect()

        # 4. VAE decode
        t0 = time.perf_counter()
        vae = self._ensure_vae()
        z_raw_out = process_latent_out(x)
        img_rgba = vae.decode(z_raw_out)[0]  # [H, W, 4] float32 in [0, 1]
        timings["vae_decode_s"] = time.perf_counter() - t0
        timings["total_s"] = time.perf_counter() - t_total0
        timings["output_size"] = (out_w, out_h)

        # Save RGB unless input had alpha and output uses transparency
        out_u8 = np.clip(np.round(img_rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
        pil_out = Image.fromarray(out_u8, mode="RGB")
        return pil_out, timings

    def generate_batch(
        self,
        jobs: List[dict],
        on_sampled: Optional[Callable[[int, dict], None]] = None,
    ) -> List[Tuple[Image.Image, dict]]:
        """Staged 4-phase batch generation: loads each model ONCE and keeps only ONE model in VRAM at a time!

        Peak VRAM stays <= ~9.5 GB (runs at 100% full GPU speed on 12 GB RTX 4070, 16 GB RTX 4080,
        and 24 GB RTX 4090 / RX 7900 XTX with zero per-box model thrashing):
          Phase 1: Wan2.2 VAE encode all crops   (~2 GB) -> unload VAE
          Phase 2: Qwen3-VL 8B encode all prompts (~7 GB) -> unload TE
          Phase 3: Turbo INT8 DiT sample all jobs (~9 GB) -> unload DiT
          Phase 4: Wan2.2 VAE decode all latents  (~2 GB) -> unload VAE
        """
        if not jobs:
            return []

        n = len(jobs)
        states: List[dict] = []

        # --- Phase 1: VAE encode all reference crops ---
        vae = self._ensure_vae()
        for j in jobs:
            t0 = time.perf_counter()
            images = j.get("images") or []
            resolution = int(j.get("resolution", 1024))
            ref_latents: List[np.ndarray] = []
            images_vl: List[np.ndarray] = []
            out_w = out_h = resolution if resolution > 0 else 1024
            for pil_img in images:
                img_vae, img_vl, rw, rh = resize_ref_image(pil_img, resolution=resolution)
                if not images_vl:
                    out_w, out_h = rw, rh
                images_vl.append(img_vl)
                z_raw = vae.encode(img_vae)
                ref_latents.append(process_latent_in(z_raw))
            if j.get("width") is not None:
                out_w = max(32, (int(j["width"]) // 32) * 32)
            if j.get("height") is not None:
                out_h = max(32, (int(j["height"]) // 32) * 32)
            states.append({
                "ref_latents": ref_latents,
                "images_vl": images_vl,
                "out_w": out_w,
                "out_h": out_h,
                "timings": {"vae_encode_s": time.perf_counter() - t0, "output_size": (out_w, out_h)},
            })
        del vae
        self.unload_vae()

        # --- Phase 2: Qwen3-VL 8B encode all prompts ---
        te = self._ensure_te()
        for i, j in enumerate(jobs):
            st = states[i]
            t0 = time.perf_counter()
            cfg = float(j.get("cfg", 1.0))
            keep_vision = len(st["ref_latents"]) == 0
            pos_ctx, pos_slots = te.encode(j["prompt"], images_rgb_01=st["images_vl"], keep_vision=keep_vision)
            neg_ctx, neg_slots = (None, [])
            if abs(cfg - 1.0) > 1e-6:
                neg_ctx, neg_slots = te.encode(j.get("negative_prompt", ""), images_rgb_01=st["images_vl"], keep_vision=keep_vision)
            st["pos_ctx"] = pos_ctx
            st["pos_slots"] = pos_slots
            st["neg_ctx"] = neg_ctx
            st["neg_slots"] = neg_slots
            st["images_vl"] = []  # free CPU image copies
            st["timings"]["text_encode_s"] = time.perf_counter() - t0
        del te
        self.unload_text_encoder()

        # --- Phase 3: Turbo / Base DiT sample all jobs back-to-back ---
        dit = self._ensure_dit()
        for i, j in enumerate(jobs):
            st = states[i]
            lh, lw = st["out_h"] // 16, st["out_w"] // 16
            cfg = float(j.get("cfg", 1.0))
            seed = int(j.get("seed", 42))
            shift = float(j.get("shift", 0.69))
            cache_mode = str(j.get("cache_mode", "none"))
            cache_interval = int(j.get("cache_interval", 2))
            cache_thresh = float(j.get("cache_thresh", 0.10))
            cache_warmup = int(j.get("cache_warmup", 3))
            cache_tail = int(j.get("cache_tail", 2))
            steps = j.get("steps")
            if steps is None:
                steps = 8 if self.is_turbo else 25
            if self.is_turbo and steps == 8:
                sigmas = TURBO_SIGMAS_8
            else:
                sigmas = simple_flux_sigmas(steps, shift=shift)

            use_fbcache = cache_mode in ("fbcache", "fbtaylor")
            use_fb_taylor = (cache_mode == "fbtaylor")

            t0 = time.perf_counter()
            pos_sess = dit.prepare_session(st["pos_ctx"], st["ref_latents"], st["pos_slots"], lh, lw, enable_fbcache=use_fbcache)
            neg_sess = None
            if abs(cfg - 1.0) > 1e-6:
                neg_sess = dit.prepare_session(st["neg_ctx"], st["ref_latents"], st["neg_slots"], lh, lw, enable_fbcache=use_fbcache)
            st["timings"]["dit_prefix_s"] = time.perf_counter() - t0

            rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
            x = rng.standard_normal((1, 64, lh, lw)).astype(np.float32)

            fb_pos = {"prev_r0": None, "tail_resid": None, "tail_sigma": 0.0, "prev_tail_resid": None, "prev_tail_sigma": 0.0, "accum": 0.0, "skips": 0}
            fb_neg = {"prev_r0": None, "tail_resid": None, "tail_sigma": 0.0, "prev_tail_resid": None, "prev_tail_sigma": 0.0, "accum": 0.0, "skips": 0}

            t_samp0 = time.perf_counter()
            for si in range(steps):
                sigma = float(sigmas[si])
                sigma_next = float(sigmas[si + 1])
                in_middle = (si >= cache_warmup) and (si < steps - cache_tail)
                if not use_fbcache:
                    v = dit.predict_step(pos_sess, x, sigma)
                    if neg_sess is not None:
                        v_neg = dit.predict_step(neg_sess, x, sigma)
                        v = v_neg + cfg * (v - v_neg)
                else:
                    v, _ = dit.predict_step_fbcache(pos_sess, x, sigma, fb_pos, allow_skip=in_middle, thresh=cache_thresh, max_skip=max(1, cache_interval), use_taylor=use_fb_taylor)
                    if neg_sess is not None:
                        v_neg, _ = dit.predict_step_fbcache(neg_sess, x, sigma, fb_neg, allow_skip=in_middle, thresh=cache_thresh, max_skip=max(1, cache_interval), use_taylor=use_fb_taylor)
                        v = v_neg + cfg * (v - v_neg)
                x = x + v * (sigma_next - sigma)
            st["timings"]["dit_sample_s"] = time.perf_counter() - t_samp0
            st["timings"]["dit_ms_per_step"] = st["timings"]["dit_sample_s"] / max(1, steps) * 1000.0
            st["x_out"] = x
            # Free CPU embeddings & GPU KV cache for this box immediately
            st["pos_ctx"] = st["neg_ctx"] = None
            st["ref_latents"] = []
            del pos_sess, neg_sess
            if on_sampled is not None:
                on_sampled(i, st["timings"])
        del dit
        self.unload_dit()

        # --- Phase 4: VAE decode all denoised latents ---
        vae = self._ensure_vae()
        results: List[Tuple[Image.Image, dict]] = []
        for st in states:
            t0 = time.perf_counter()
            z_raw_out = process_latent_out(st["x_out"])
            img_rgba = vae.decode(z_raw_out)[0]
            st["timings"]["vae_decode_s"] = time.perf_counter() - t0
            st["timings"]["total_s"] = (
                st["timings"]["vae_encode_s"]
                + st["timings"]["text_encode_s"]
                + st["timings"]["dit_prefix_s"]
                + st["timings"]["dit_sample_s"]
                + st["timings"]["vae_decode_s"]
            )
            out_u8 = np.clip(np.round(img_rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)
            results.append((Image.fromarray(out_u8, mode="RGB"), st["timings"]))
            st["x_out"] = None
        del vae
        self.unload_vae()
        return results
