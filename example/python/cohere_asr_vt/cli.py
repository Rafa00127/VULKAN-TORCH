"""Cohere Transcribe 2.0 CLI (vulkantorch, Python) — self-contained.

    python example/python/cohere_asr_vt/cli.py \
        --audio test_audio/melinaref_24k.wav --language auto

Prints the transcript and a per-stage timing breakdown (preproc / encoder / decoder).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # example/python

from cohere_asr_vt import _paths  # noqa: E402
from cohere_asr_vt import sentences as SENT  # noqa: E402
from cohere_asr_vt.asr import LANGUAGES, CohereAsr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Cohere Transcribe 2.0 CLI (vulkantorch/python)")
    p.add_argument("--model", default=_paths.MODEL_DIR, help="model directory (default: model/cohere-transcribe-2.0)")
    p.add_argument("--audio", default=os.path.join(_paths.ROOT, "test_audio", "melinaref_24k.wav"))
    p.add_argument("--language", default="auto", help="one of %s, or auto" % ",".join(LANGUAGES))
    p.add_argument("--transcript-mode", default="verbatim", choices=["verbatim", "clean"])
    p.add_argument("--dtype", default="f16", choices=["f16", "f32"],
                   help="matrix weight dtype (default f16; f32 for accuracy checks)")
    p.add_argument("--gguf", default=None,
                   help="load weights from this GGUF instead of safetensors (default: use "
                        "model_dir/cohere-transcribe-2.0.f16.gguf when present with --dtype f16)")
    p.add_argument("--no-f32acc", action="store_true",
                   help="f16 weights: disable f32 accumulation (use the default f16 accumulator; "
                        "faster on some GPUs, less accurate)")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timestamps", action="store_true",
                   help="also run the word timestamp/boundary heads and print word-level timestamps")
    p.add_argument("--sentences", action="store_true",
                   help="print sentence-level timestamps built from word timestamps (implies --timestamps)")
    p.add_argument("--srt", default=None,
                   help="write sentence-level SRT to this path (implies --timestamps/--sentences)")
    p.add_argument("--max-duration", type=float, default=12.0,
                   help="sentence split: max duration in seconds (default 12)")
    p.add_argument("--max-chars", type=int, default=60,
                   help="sentence split: max non-space chars (default 60)")
    p.add_argument("--pause-threshold", type=float, default=0.8,
                   help="sentence split: medium pause in seconds (default 0.8)")
    p.add_argument("--long-pause", type=float, default=1.5,
                   help="sentence split: always-break pause in seconds (default 1.5)")
    p.add_argument("--time-offset", type=float, default=0.0,
                   help="seconds added to sentence timestamps/SRT (e.g. when audio was clipped from a video)")
    p.add_argument("--text", default=None,
                   help="align this given text instead of the transcript (forced alignment; implies no decoding)")
    p.add_argument("--no-graph-cache", action="store_true",
                   help="rebuild the decoder graph every token (A/B against the default cached path)")
    low = p.add_argument_group("port validation dumps")
    low.add_argument("--dump-enc", default=None, help="directory to dump traced encoder arrays (subsampler, all layers, enc_out, enc_proj)")
    low.add_argument("--dump-dec", action="store_true", help="also dump decoder prompt-step arrays (dec_layer_*, dec_norm, logits)")
    low.add_argument("--features-npy", default=None, help="skip preprocessing; load input features from .npy")
    low.add_argument("--mask-npy", default=None, help="with --features-npy: attention mask .npy")
    a = p.parse_args()
    show_words = a.timestamps
    if a.sentences or a.srt:
        a.timestamps = True

    t0 = time.perf_counter()
    asr = CohereAsr(a.model, dtype=a.dtype, verbose=True, gguf=a.gguf,
                    f32acc=False if a.no_f32acc else None)
    print(f"load weights:        {(time.perf_counter()-t0)*1e3:8.1f} ms  "
          f"({asr.dtype}, {os.path.basename(asr.weights_path)}, "
          f"{'f32acc' if asr.f32acc else 'f16acc'}, {len(asr.w)} tensors, {asr.gpu})")

    feats = mask = None
    if a.features_npy:
        import numpy as np
        feats = np.load(a.features_npy)
        mask = np.load(a.mask_npy) if a.mask_npy else np.ones(feats.shape[0], dtype=np.int64)

    trace_enc = None
    if a.dump_enc:
        trace_enc = ["subsampler", "enc_out", "enc_proj"] + list(range(48))

    language = None if a.language in ("auto", "None", "") else a.language
    if a.text is not None:
        al = asr.align_text(a.audio, a.text, language=language, features=feats,
                            mel_mask=mask if feats is not None else None)
        print(f"forced alignment: {len(al['chunks'])} words  error={al['alignment_error']}")
        for w in al["chunks"]:
            print(f"  {w['timestamp'][0]:6.2f} - {w['timestamp'][1]:6.2f}  {w['text']}")
        if al["unaligned_words"]:
            print("unaligned:", al["unaligned_words"])
        return

    res = asr.transcribe(
        a.audio, language=language, transcript_mode=a.transcript_mode,
        max_len=a.max_len, trace_enc_layers=trace_enc, trace_dec=a.dump_dec,
        features=feats, mel_mask=mask if feats is not None else None,
        use_graph_cache=not a.no_graph_cache, word_timestamps=a.timestamps,
    )
    print(f"preprocess:          {res['pre_ms']:8.1f} ms")
    print(f"encoder:             {res['enc_ms']:8.1f} ms")
    print(f"decoder ({res['steps']:3d} steps): {res['dec_ms']:8.1f} ms")
    if "align_ms" in res:
        print(f"word timestamps:     {res['align_ms']:8.1f} ms")
    print(f"total:               {res['total_ms']:8.1f} ms")
    print(f"tokens: {res['ids']}")
    print(f"text:   {res['text']}")
    if show_words and "alignment" in res:
        al = res["alignment"]
        print(f"words:  {len(al['chunks'])} (unaligned {len(al['unaligned_words'])}, error={al['alignment_error']})")
        for w in al["chunks"]:
            print(f"  {w['timestamp'][0]:6.2f} - {w['timestamp'][1]:6.2f}  {w['text']}")
        if al["unaligned_words"]:
            print("unaligned:", al["unaligned_words"])
    if a.sentences or a.srt:
        segs = SENT.sentence_segments(
            res["words"], text=res["text"], language=language,
            max_duration=a.max_duration, max_chars=a.max_chars,
            pause_threshold=a.pause_threshold, long_pause=a.long_pause,
        ) if "words" in res else []
        print(f"sentences: {len(segs)}")
        for i, s in enumerate(segs, 1):
            s0 = s["start"] + a.time_offset
            s1 = s["end"] + a.time_offset
            print(f"  {i:3d} {s0:7.2f} - {s1:7.2f}  {s['text']}")
        if a.srt:
            os.makedirs(os.path.dirname(os.path.abspath(a.srt)), exist_ok=True)
            with open(a.srt, "w", encoding="utf-8") as f:
                f.write(SENT.to_srt(segs, time_offset=a.time_offset))
            print(f"SRT written: {a.srt}")

    if a.dump_enc:
        import numpy as np
        os.makedirs(a.dump_enc, exist_ok=True)
        tr = res.get("trace", {})
        for k, v in tr.items():
            np.save(os.path.join(a.dump_enc, k + ".npy"), v)
        print(f"dumped {len(tr)} traced arrays to {a.dump_enc}")

    if a.repeats > 1:
        times = []
        for _ in range(a.repeats):
            r = asr.transcribe(a.audio, language=language, transcript_mode=a.transcript_mode,
                               max_len=a.max_len, features=feats,
                               mel_mask=mask if feats is not None else None,
                               use_graph_cache=not a.no_graph_cache,
                               word_timestamps=a.timestamps)
            times.append(r["total_ms"])
        times.sort()
        print(f"repeat median: {times[len(times)//2]:.1f} ms  (per transcribe call; weights load excluded)  "
              f"all={[round(t,1) for t in times]}")


if __name__ == "__main__":
    main()
