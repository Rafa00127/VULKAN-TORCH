"""CLI entrypoint for Ming-3.0-tts-tiny on VulkanTorch."""

from __future__ import annotations

import argparse
from pathlib import Path

from .tts import MingTinyTTS


def main() -> None:
    ap = argparse.ArgumentParser(description="Ming-3.0-tts-tiny inference on VulkanTorch")
    ap.add_argument("--gguf", type=Path, default=Path(r"model\ming-tiny\ming-3.0-tts-tiny-q8_0.gguf"))
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional legacy HF dir (config.json, tokenizer.json, campplus.onnx); not needed for self-contained GGUFs.",
    )
    ap.add_argument("--task", default="seed")
    ap.add_argument("--text", required=True)
    ap.add_argument("--prompt-wav", action="append", default=None)
    ap.add_argument("--prompt-text", action="append", default=None)
    ap.add_argument("--target-language", default=None)
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--dialect", default=None)
    ap.add_argument("--emotion", default=None)
    ap.add_argument("--style", default=None)
    ap.add_argument("--speed", default=None)
    ap.add_argument("--pitch", default=None)
    ap.add_argument("--volume", default=None)
    ap.add_argument("--ip", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pwav = None if not args.prompt_wav else (args.prompt_wav[0] if len(args.prompt_wav) == 1 else args.prompt_wav)
    ptxt = None if not args.prompt_text else (args.prompt_text[0] if len(args.prompt_text) == 1 else args.prompt_text)

    tts = MingTinyTTS(args.gguf, args.model_dir)
    res = tts.generate(
        task=args.task,
        text=args.text,
        prompt_wav=pwav,
        prompt_text=ptxt,
        target_language=args.target_language,
        instruction=args.instruction,
        dialect=args.dialect,
        emotion=args.emotion,
        style=args.style,
        speed=args.speed,
        pitch=args.pitch,
        volume=args.volume,
        ip=args.ip,
        seed=args.seed,
        cfg_scale=args.cfg_scale,
        flow_steps=args.flow_steps,
        sigma=args.sigma,
        temperature=args.temperature,
        output_path=args.out,
    )
    dur = len(res.waveform) / res.sample_rate
    rtf = (res.timings_ms["total"] / 1000.0) / max(dur, 1e-6)
    print(
        f"[MingTinyTTS] saved {args.out} | {dur:.2f}s ({len(res.latents)} steps, stopped={res.stopped}) | "
        f"total={res.timings_ms['total']:.0f}ms RTF={rtf:.3f}x | "
        f"pre={res.timings_ms['prefill']:.0f}ms bb={res.timings_ms['backbone_decode']:.0f}ms "
        f"flow={res.timings_ms['flow_dit']:.0f}ms agg={res.timings_ms['aggregator']:.0f}ms "
        f"vae={res.timings_ms['audio_vae_dec']:.0f}ms"
    )


if __name__ == "__main__":
    main()
