"""Command line: caption (+ lyrics) -> whole song WAV, all stages on vulkantorch.

    python -m acemusic_vt.cli --caption "A cheerful pop song about summer" \\
        --lyrics-file lyrics.txt --duration 30 --seed 42 -o out/song.wav

Request controls follow the official options (acemusic/options.py + docs/PROMPTING.md):
  --caption / --lyrics / --lyrics-file     text conditions (caption required, <= 4096 chars total)
  --duration / --max-duration              length in seconds (<= 600); model decides when omitted
  --bpm / --keyscale / --timesignature / --language   written into the plan as given values
  --abc                                    write a score (ABC notation) before the music tokens
  --score FILE                             follow a given ABC score (a cover): the plan is written,
                                           then this score replaces the model-written one
  --sampler / --steps                      DiT flow solver: midpoint (default, 16 steps=32 forwards),
                                           ab3 (15 steps=16 forwards), euler, euler16, euler50
  --sampling JSON                          per-stage LM sampling overrides, e.g.
                                           '{"music": {"temperature": 0.9, "top_k": 50}}'
  --seed                                   sample + noise seed

The pipeline matches the released reference:
  LM stages (plan -> optional ABC -> 25 music tokens/s)
  -> DiT flow sampling (whole-song context)
  -> audio decoder (chunked spectral decoder + centered iSTFT, 48 kHz stereo)
  -> -16 LUFS gain + oversampled soft clip -> 24-bit WAV.
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

from ._paths import setup, LM_GGUF, DIT_GGUF, DECODER_GGUF
from . import audio_output
from .decoder import AudioDecoder
from .dit import DiT
from .lm import LMEngine, validate_plan_caption, validate_sampling

RATE = 48000
FRAME_RATE = 25


def _check_text_value(name, value, *, max_len=64):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > max_len or re.search(r"[\r\n]|</?think>|<\|[^|]*\|>", text):
        raise ValueError(f"{name} must be a single value without model markers")
    return text


def _stage_load(manager, kind, log, **options):
    was_loaded = manager.has(kind)
    t0 = time.time()
    model = manager.load(kind, **options)
    if not was_loaded:
        elapsed = time.time() - t0
        if kind == "decoder":
            log("[decoder] loaded in %.1fs" % elapsed)
        else:
            log("[%s] loaded in %.1fs" % (kind, elapsed))
    return model



def _build_song_streaming(manager, lm, log, t0, t_all, *, caption, lyrics, seed, abc,
                          duration, max_duration, bpm, keyscale, timesignature, language,
                          score, sampling, steps, sampler, score_semitones, score_octaves,
                          plan_caption, plan_caption_prompt, on_pcm, on_progress, redo):
    """Streaming build: LM writes music tokens while DiT renders 768-frame windows."""
    from .streaming import StreamingSong

    audio_engines = {}

    def get_audio_engines():
        if not audio_engines:
            audio_engines["dit"] = _stage_load(manager, "dit", log)
            audio_engines["decoder"] = _stage_load(manager, "decoder", log)
        return audio_engines["dit"], audio_engines["decoder"]

    scheduler = StreamingSong(
        seed=seed, sampler=sampler, steps=steps, redo=redo,
        get_audio_engines=get_audio_engines, on_pcm=on_pcm,
        on_progress=on_progress, log=log,
    )

    def on_music_token(state):
        if scheduler.condition is None:
            scheduler.set_condition(state["condition"])
        scheduler.render_ready(state["music_tokens"], closed=False)

    try:
        result = lm.run_stages(
            caption, lyrics, seed=seed, abc=abc, duration=duration, max_duration=max_duration,
            bpm=bpm, keyscale=keyscale, timesignature=timesignature, language=language,
            score=score, sampling=sampling,
            score_semitones=score_semitones, score_octaves=score_octaves,
            plan_caption=plan_caption, plan_caption_prompt=plan_caption_prompt,
            on_music_token=on_music_token, log_fn=log,
        )
        music_tokens = result["music_tokens"]
        log("[lm] stages done in %.1fs: %d music tokens (%.1fs of audio)" % (
            time.time() - t0, len(music_tokens), len(music_tokens) / FRAME_RATE))
        log("[lm] plan:\n" + (result.get("plan") or "").strip())
        if result.get("abc"):
            log("[lm] score:\n" + result["abc"].strip())
        if not manager.resident:
            manager.unload("lm")
        t_render = time.time()
        scheduler.render_ready(music_tokens, closed=True)
        pcm = scheduler.finish()
        log("[stream] %d windows, %d samples (%.1fs) rendered in %.1fs" % (
            len(scheduler.windows), len(pcm), len(pcm) / RATE, time.time() - t_render))
        if not manager.resident:
            manager.unload("decoder")
            manager.unload("dit")
        log("[done] total %.1fs" % (time.time() - t_all))
        info = {
            "plan": result.get("plan"), "metadata": result.get("metadata"), "abc": result.get("abc"),
            "music_tokens": len(music_tokens), "latent": scheduler.latent,
            "samples": len(pcm), "seconds": len(pcm) / RATE,
            "streaming": True, "windows": scheduler.windows,
        }
        return pcm, info
    except BaseException:
        if not manager.resident:
            manager.unload("decoder")
            manager.unload("dit")
            manager.unload("lm")
        raise


def build_song(caption, lyrics, *, seed=42, duration=None, max_duration=None, abc=False,
               bpm=None, keyscale=None, timesignature=None, language=None, score=None, sampling=None,
               context=4096, steps=None, sampler="midpoint", verbose=True,
               lm_path=LM_GGUF, dit_path=DIT_GGUF, decoder_path=DECODER_GGUF,
               score_semitones=0, score_octaves=0, plan_caption=None, plan_caption_prompt=False,
               manager=None, log_fn=None, streaming=False, on_pcm=None, on_progress=None, redo=16):
    """Generate one song; returns (pcm [n,2] f32, info dict).

    ``manager`` (an optional :class:`acemusic_vt.models.ModelManager`) supplies the
    weight lifecycle: with ``manager.resident`` on, loaded weights are reused across
    calls instead of being reloaded for every stage; otherwise each stage is loaded,
    run and released.
    """
    setup()
    import vulkantorch as vt

    if not str(caption or "").strip():
        raise ValueError("caption is required")
    if len(str(caption)) + len(str(lyrics)) > 4096:
        raise ValueError("caption and lyrics must fit 4096 characters together")
    if duration is not None and (not math.isfinite(float(duration)) or float(duration) < 0.08):
        raise ValueError("duration must be at least 0.08 seconds")
    if max_duration is not None and (not math.isfinite(float(max_duration)) or float(max_duration) < 0.08):
        raise ValueError("max_duration must be at least 0.08 seconds")
    if bpm is not None and not 0.08 <= float(bpm) <= 300:
        raise ValueError("bpm must be between 0.08 and 300")
    keyscale = _check_text_value("keyscale", keyscale)
    timesignature = _check_text_value("timesignature", timesignature)
    if language is not None:
        language = str(language).strip().lower() or None
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError("language must be a code such as en or ko")
    sampling = validate_sampling(sampling) if sampling is not None else None
    plan_caption, plan_caption_prompt = validate_plan_caption(plan_caption, plan_caption_prompt, lyrics)
    score_semitones = int(score_semitones or 0)
    score_octaves = int(score_octaves or 0)
    if (score_semitones or score_octaves) and not (str(score or "").strip() or abc):
        raise ValueError("score_semitones/score_octaves need a given --score or --abc")
    if score_semitones or score_octaves:
        from .transpose import apply_score_transform
        apply_score_transform("X:1\nK:C\n", score_semitones, score_octaves)

    log = log_fn if log_fn is not None else (
        (lambda *a: print(*a, file=sys.stderr, flush=True)) if verbose else (lambda *a: None)
    )
    own_manager = manager is None
    if own_manager:
        from .models import ModelManager
        manager = ModelManager(log=None, paths={
            "lm_path": lm_path, "dit_path": dit_path, "decoder_path": decoder_path,
        })
    t_all = time.time()

    lm = _stage_load(manager, "lm", log, context=context)
    t0 = time.time()
    if streaming:
        return _build_song_streaming(
            manager, lm, log, t0, t_all, caption=caption, lyrics=lyrics, seed=seed,
            abc=abc, duration=duration, max_duration=max_duration, bpm=bpm,
            keyscale=keyscale, timesignature=timesignature, language=language,
            score=score, sampling=sampling, steps=steps, sampler=sampler,
            score_semitones=score_semitones, score_octaves=score_octaves,
            plan_caption=plan_caption, plan_caption_prompt=plan_caption_prompt,
            on_pcm=on_pcm, on_progress=on_progress, redo=redo,
        )
    result = lm.run_stages(caption, lyrics, seed=seed, abc=abc, duration=duration, max_duration=max_duration,
                           bpm=bpm, keyscale=keyscale, timesignature=timesignature, language=language,
                           score=score, sampling=sampling,
                           score_semitones=score_semitones, score_octaves=score_octaves,
                           plan_caption=plan_caption, plan_caption_prompt=plan_caption_prompt,
                           log_fn=log)
    music_tokens = result["music_tokens"]
    log("[lm] stages done in %.1fs: %d music tokens (%.1fs of audio)" % (
        time.time() - t0, len(music_tokens), len(music_tokens) / FRAME_RATE))
    log("[lm] plan:\n" + (result.get("plan") or "").strip())
    if result.get("abc"):
        log("[lm] score:\n" + result["abc"].strip())
    if not manager.resident:
        manager.unload("lm")

    dit = _stage_load(manager, "dit", log)
    t0 = time.time()
    latent = dit.generate(music_tokens, result["condition"], seed=seed, steps=steps, sampler=sampler,
                          full_context=True)
    log("[dit] %d frames (%.1fs) sampled in %.1fs" % (
        len(latent), len(latent) / FRAME_RATE, time.time() - t0))
    if not manager.resident:
        manager.unload("dit")

    dec = _stage_load(manager, "decoder", log)
    t0 = time.time()
    pcm = dec.decode(latent)
    log("[decoder] %d samples (%.1fs) decoded in %.1fs" % (
        len(pcm), len(pcm) / RATE, time.time() - t0))
    if not manager.resident:
        manager.unload("decoder")
    log("[done] total %.1fs" % (time.time() - t_all))
    info = {"plan": result.get("plan"), "metadata": result.get("metadata"), "abc": result.get("abc"),
            "music_tokens": len(music_tokens), "latent": latent, "samples": len(pcm),
            "seconds": len(pcm) / RATE}
    return pcm, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--caption", required=True)
    parser.add_argument("--plan-caption", default=None,
                        help="replace the model's plan caption (drives score, music tokens, and DiT)")
    parser.add_argument("--plan-caption-prompt", action="store_true",
                        help="also replace the user caption in post-plan prompts with --plan-caption")
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--lyrics-file", type=Path)
    parser.add_argument("--duration", type=float, default=None, help="seconds; model decides when omitted")
    parser.add_argument("--max-duration", type=float, default=None, help="upper bound in seconds for the plan")
    parser.add_argument("--bpm", type=float, default=None, help="written into the plan (0.08-300)")
    parser.add_argument("--keyscale", default=None, help='written into the plan, e.g. "C major" or "F# minor"')
    parser.add_argument("--timesignature", default=None, help="written into the plan, e.g. 4")
    parser.add_argument("--language", default=None, help="vocal language code, e.g. en or zh")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--abc", action="store_true", help="write a musical score (ABC) before music tokens")
    parser.add_argument("--score", type=Path, help="an ABC file to follow (a cover): plan first, then this score")
    parser.add_argument("--score-semitones", type=int, default=0,
                        help="transpose the score (key, chords, all voices) by semitones (-12..12)")
    parser.add_argument("--score-octaves", type=int, default=0,
                        help="move the vocal voice by whole octaves (-2..2)")
    parser.add_argument("--sampler", default="midpoint",
                        choices=("midpoint", "ab3", "euler", "euler16", "euler50"),
                        help="DiT flow solver (official default: midpoint)")
    parser.add_argument("--steps", type=int, default=None,
                        help="solver intervals (defaults: midpoint 16 -> 32 forwards, ab3 15 -> 16 forwards)")
    parser.add_argument("--sampling", default=None,
                        help='per-stage LM sampling overrides as JSON, e.g. \'{"music": {"top_k": 50}}\'')
    parser.add_argument("--context", type=int, default=4096, help="LM context (tokens)")
    parser.add_argument("--streaming", action="store_true",
                        help="render audio in official streaming windows (no live playback in CLI)")
    parser.add_argument("-o", "--out", type=Path, default=Path("runs/song.wav"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    lyrics = args.lyrics
    if args.lyrics_file:
        lyrics = args.lyrics_file.read_text(encoding="utf-8")
    score = args.score.read_text(encoding="utf-8") if args.score else None
    sampling = json.loads(args.sampling) if args.sampling else None
    pcm, info = build_song(
        args.caption, lyrics, seed=args.seed, duration=args.duration, max_duration=args.max_duration,
        abc=args.abc, bpm=args.bpm, keyscale=args.keyscale, timesignature=args.timesignature,
        language=args.language, score=score, sampling=sampling, context=args.context,
        steps=args.steps, sampler=args.sampler, verbose=not args.quiet,
        score_semitones=args.score_semitones, score_octaves=args.score_octaves,
        plan_caption=args.plan_caption, plan_caption_prompt=args.plan_caption_prompt,
        streaming=args.streaming,
    )
    gain = audio_output.write_wav(pcm, args.out)
    print(f"saved {args.out}: {info['samples']} samples ({info['seconds']:.1f} s), "
          f"{info['music_tokens']} music tokens, gain {gain:.4f}")


if __name__ == "__main__":
    main()
