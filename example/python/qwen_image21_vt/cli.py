"""CLI for Qwen-Image 2.1 Text-to-Image & Image Editing on VulkanTorch.

Examples:
  # Image Edit (manga translation / edit)
  python -m example.python.qwen_image21_vt.cli \\
      --models-dir D:\\ProgrammingStuff\\ImageGenerate\\sd.cpp-webui-master\\models \\
      --image D:\\ProgrammingStuff\\TensorLibrary\\视觉测试案例\\漫画4.png \\
      --prompt "将图片中漫画对话框里的日文翻译为自然流畅的简体中文，保持原始画风、网点、背景与气泡外观完全不变。" \\
      --resolution 1024 --steps 25 --seed 42 --out out.png

  # Text-to-Image
  python -m example.python.qwen_image21_vt.cli \\
      --models-dir D:\\ProgrammingStuff\\ImageGenerate\\sd.cpp-webui-master\\models \\
      --prompt "A cinematic cyberpunk ramen stall in heavy rain, neon reflections, 4k" \\
      --width 1024 --height 1024 --steps 25 --seed 42 --out t2i.png
"""

import argparse
import os
import sys
from PIL import Image

from .pipeline import QwenImage21Pipeline, default_models_dir, resolve_default_paths


def main(argv=None):
    p = argparse.ArgumentParser(description="Qwen-Image 2.1 (T2I & Image Edit) on VulkanTorch")
    p.add_argument("--models-dir", default=default_models_dir(),
                   help="Root models dir containing diffusion_models/, text_encoders/, vae/ (or set QWEN_IMAGE21_MODELS_DIR)")
    p.add_argument("--dit", default=None, help="Override path to qwen_image_2.1 DiT (.safetensors or .gguf)")
    p.add_argument("--turbo", action="store_true", help="Use Qwen-Image-2.1-Turbo 8-step model (default when present)")
    p.add_argument("--base", action="store_true", help="Force Qwen-Image-2.1 Base 25-step model instead of Turbo")
    p.add_argument("--llm", default=None, help="Override path to Qwen3VL-8B GGUF")
    p.add_argument("--mmproj", default=None, help="Override path to mmproj-Qwen3VL-8B GGUF")
    p.add_argument("--vae", default=None, help="Override path to qwen_image_2.1_vae safetensors")
    p.add_argument("--image", action="append", default=[], help="Reference image path(s) for editing (repeatable)")
    p.add_argument("--prompt", required=True, help="Positive prompt / edit instruction")
    p.add_argument("--negative-prompt", default="", help="Negative prompt (used when --cfg != 1.0)")
    p.add_argument("--resolution", type=int, default=1024,
                   help="Target ref image area resolution (multiple of 32; 0 = keep original rounded to 32)")
    p.add_argument("--width", type=int, default=None, help="Custom output width (multiple of 32)")
    p.add_argument("--height", type=int, default=None, help="Custom output height (multiple of 32)")
    p.add_argument("--steps", type=int, default=None, help="Euler sampling steps (default: 8 for Turbo, 25 for Base)")
    p.add_argument("--sigmas", default=None, help="Optional comma-separated manual sigmas (overrides --steps/--shift)")
    p.add_argument("--cfg", type=float, default=1.0, help="CFG scale (default 1.0)")
    p.add_argument("--shift", type=float, default=0.69, help="Flux time shift mu (default 0.69)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--fa-f16acc", action="store_true", help="Use FP16 accumulation in DiT FlashAttention (~5%% faster)")
    p.add_argument("--keep-te", action="store_true", help="Keep Qwen3-VL resident in VRAM alongside DiT")
    p.add_argument("--cache", choices=["none", "taylor", "fbcache", "fbtaylor"], default="none",
                   help="Step caching acceleration: none (exact), taylor (TaylorSeer), fbcache (First-Block Cache), fbtaylor (FBCache + Taylor residual forecast)")
    p.add_argument("--cache-interval", type=int, default=2,
                   help="TaylorSeer full-step interval (2=~1.8x, 3=~2.2x) or FBCache max consecutive skips")
    p.add_argument("--cache-order", type=int, default=2, choices=[1, 2],
                   help="TaylorSeer extrapolation order (1=linear, 2=quadratic, default 2)")
    p.add_argument("--cache-thresh", type=float, default=0.10,
                   help="FBCache relative L1 residual threshold (default 0.10)")
    p.add_argument("--out", required=True, help="Output PNG/JPG path")
    args = p.parse_args(argv)

    use_turbo = True if args.turbo else (not args.base)
    dit_d, llm_d, mmp_d, vae_d = resolve_default_paths(args.models_dir, turbo=use_turbo)
    dit_path = args.dit or dit_d
    llm_path = args.llm or llm_d
    mmproj_path = args.mmproj or (mmp_d if os.path.isfile(mmp_d) else None)
    vae_path = args.vae or vae_d
    manual_sigmas = [float(x) for x in args.sigmas.split(",") if x.strip()] if args.sigmas else None

    ref_imgs = [Image.open(path) for path in args.image]
    pipe = QwenImage21Pipeline(
        dit_path=dit_path,
        llm_path=llm_path,
        mmproj_path=mmproj_path,
        vae_path=vae_path,
        f32acc=True,
        fa_f16acc=args.fa_f16acc,
        keep_te_loaded=args.keep_te,
    )

    def on_step(step: int, total: int, dt: float):
        print(f"  step {step:2d}/{total} ({dt*1000:.0f} ms)", flush=True)

    out_img, timings = pipe.generate(
        prompt=args.prompt,
        images=ref_imgs,
        negative_prompt=args.negative_prompt,
        resolution=args.resolution,
        width=args.width,
        height=args.height,
        steps=args.steps,
        cfg=args.cfg,
        seed=args.seed,
        shift=args.shift,
        sigmas=manual_sigmas,
        cache_mode=args.cache,
        cache_interval=args.cache_interval,
        cache_order=args.cache_order,
        cache_thresh=args.cache_thresh,
        progress_cb=on_step,
    )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_img.save(args.out)

    print(
        f"Saved {args.out} ({timings['output_size'][0]}x{timings['output_size'][1]}) | "
        f"total={timings['total_s']:.2f}s | "
        f"vae_enc={timings['vae_encode_s']:.2f}s "
        f"te={timings['text_encode_s']:.2f}s "
        f"dit_load={timings['dit_load_s']:.2f}s "
        f"prefix={timings['dit_prefix_s']:.2f}s "
        f"sample={timings['dit_sample_s']:.2f}s ({timings['dit_ms_per_step']:.0f} ms/step, "
        f"full={timings.get('full_steps', args.steps)} cached={timings.get('cached_steps', 0)}) "
        f"vae_dec={timings['vae_decode_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
