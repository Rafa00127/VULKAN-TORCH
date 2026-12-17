"""SheetSage2 command line: music audio -> ABC / MIDI / timed annotations.

    python -m sheetsage2_vt.cli song.wav --output out_dir

Matches the official ``infer.py`` options (except rendering, whose ABC/PDF
render assets are not part of this port):

  --preset default|paper        sliding-window preset (default: overlap 200/lookahead 100;
                                paper: overlap 100/lookahead 0)
  --max-seconds S               only transcribe the first S seconds
  --overlap S / --lookahead S   override window overlap / right-hand context
  --prompts NAME...             task prompts (default: all six full-task prompts)
  --melody-only                 keep both melodies, omit chords from ABC/playback
  --export-logits / --export-scores   save per-token vocabulary logits / grammar-masked scores
  --export-embeddings / --all-layers  save encoder memory and MERT layer features
  --output DIR                  output directory (score.abc, transcription.mid, events.json, ...)
"""
import argparse
import sys
import time
from pathlib import Path

from ._paths import GGUF_PATH, setup

setup()


def _progress_printer(quiet=False):
    def report(event):
        if quiet:
            return
        stage = event.get("stage")
        if stage == "encoding":
            print(f"Window {event['window']}/{event['windows']} "
                  f"(start {event.get('start', 0):.1f}s)", flush=True)
        elif stage == "decoding":
            print(f"  decoding window {event['window']}: {event['tokens']} tokens", flush=True)
        elif stage == "window_complete":
            print(f"  window {event['window']} done: {event['tokens']} tokens", flush=True)
        elif stage == "notation":
            print("Building notation (ABC/MIDI/LAB)...", flush=True)
    return report


def transcribe_file(audio, *, output_dir=None, gguf_path=None, preset="default",
                    max_seconds=None, overlap_seconds=None, lookahead_seconds=None,
                    prompts=None, melody_only=False, export_logits=False, export_scores=False,
                    export_embeddings=False, output_hidden_states=False,
                    progress=None, runtime=None, device=None, close=True):
    """Load the model, transcribe one audio file, and return the result dict."""
    import vulkantorch as vt

    from .engine import SheetSage2Engine
    from .generation import FULL_TASK_PROMPTS

    if runtime is None:
        runtime = vt.Runtime()
    if device is None:
        device = runtime.gpu()
    t0 = time.time()
    engine = SheetSage2Engine(runtime, device, gguf_path=gguf_path)
    if progress:
        progress({"stage": "loaded", "seconds": time.time() - t0})
    try:
        result = engine.transcribe(
            audio, output_dir=output_dir,
            prompts=tuple(prompts) if prompts else FULL_TASK_PROMPTS,
            max_seconds=max_seconds, preset=preset,
            overlap_seconds=overlap_seconds, lookahead_seconds=lookahead_seconds,
            melody_only=melody_only,
            export_logits=export_logits, export_scores=export_scores,
            export_embeddings=export_embeddings, output_hidden_states=output_hidden_states,
            progress=progress,
        )
    finally:
        if close:
            engine.close()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", "-o", type=Path, default=Path("output"))
    parser.add_argument("--model", default=str(GGUF_PATH), help="SheetSage2 GGUF weights")
    parser.add_argument("--revision", help="ignored (kept for CLI compatibility)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16",
                        help="reported precision (weights are read from the GGUF bundle)")
    parser.add_argument("--preset", choices=("default", "paper"), default="default")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--overlap", type=float)
    parser.add_argument("--lookahead", type=float)
    parser.add_argument("--prompts", nargs="+")
    parser.add_argument("--melody-only", action="store_true",
                        help="Keep vocal and instrumental melodies; omit chords from ABC and playback")
    parser.add_argument("--export-logits", action="store_true")
    parser.add_argument("--export-scores", action="store_true")
    parser.add_argument("--export-embeddings", action="store_true")
    parser.add_argument("--all-layers", action="store_true",
                        help="Also export all 24 MERT block features")
    parser.add_argument("--render-audio", action="store_true")
    parser.add_argument("--render-score", nargs="?", const="pdf", default=False)
    parser.add_argument("--render-parts", default="mix")
    parser.add_argument("--local-files-only", action="store_true", help="ignored")
    parser.add_argument("--quiet", "-q", action="store_true")
    args = parser.parse_args(argv)

    if args.render_audio or args.render_score:
        parser.error("rendering (--render-audio/--render-score) is not ported; "
                     "the official render_assets were excluded from this port")
    if not args.audio.is_file():
        parser.error(f"audio file not found: {args.audio}")

    t0 = time.time()
    try:
        result = transcribe_file(
            args.audio, output_dir=args.output, gguf_path=args.model, preset=args.preset,
            max_seconds=args.max_seconds, overlap_seconds=args.overlap,
            lookahead_seconds=args.lookahead, prompts=args.prompts,
            melody_only=args.melody_only,
            export_logits=args.export_logits, export_scores=args.export_scores,
            export_embeddings=args.export_embeddings,
            output_hidden_states=args.all_layers,
            progress=_progress_printer(args.quiet),
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f"SheetSage2: {exc}\n")

    if not args.quiet:
        print(f"Saved transcription to {args.output.resolve()}")
    if result.get("abc_error"):
        print(f"ABC unavailable: {result['abc_error']}. MIDI and annotations were saved.")
    if result.get("abc"):
        print(result["abc"])
    if not args.quiet:
        print(f"Done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
