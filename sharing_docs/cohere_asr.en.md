# Cohere Transcribe 2.0 · Python Port

**🌏 Language / 语言:** [中文](cohere_asr.md) · **English**

A port of [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(Apache-2.0, 2B ASR) to [vulkan-torch](../README.en.md), code in
[`example/python/cohere_asr_vt/`](../example/python/cohere_asr_vt/).

The whole set of ported models: [example-models.en.md](example-models.en.md).

The model is a **FastConformer encoder (48 layers × 1280, RoPE / QK-RMSNorm / SwiGLU) + 8-layer GQA
Transformer decoder (1024 wide)**, covering 14 languages (ar/de/el/en/es/fr/it/ja/ko/nl/pl/pt/vi/zh),
verbatim/clean transcript modes, **10 ms word timestamps** (CTC head after encoder layer 8 + word
boundary head after layer 24) and forced alignment.

## Quick Start

```python
import sys
sys.path[:0] = ["<repo>", "<repo>/example/python"]   # vulkantorch, then cohere_asr_vt
from cohere_asr_vt import CohereAsr

asr = CohereAsr("model/cohere-transcribe-2.0")   # default: f16 weights + f32 accumulation (f32 accuracy, half VRAM)

r = asr.transcribe("test_audio/melinaref_24k.wav", language="en", word_timestamps=True)
r["text"]          # transcript
r["words"]         # [{"text", "timestamp": (start, end)}, ...] (10 ms words/tokens)
r["sentences"]     # [{"text", "start", "end", ...}, ...] (sentence timestamps from words + punctuation/pauses)
r["alignment"]     # official processor-shaped {"chunks", "unaligned_words", "alignment_error"}

al = asr.align_text("some.wav", "known transcript", language="en")   # forced alignment
```

CLI:

```bat
python example\python\cohere_asr_vt\cli.py ^
  --audio test_audio\melinaref_24k.wav --language en --timestamps --sentences --srt out.srt
python example\python\cohere_asr_vt\cli.py --audio some.wav --language zh --text "known text"   :: forced align
```

PyQt6 GUI (single file -> SRT, or pick a folder -> batch SRT):

```bat
python example\python\cohere_asr_vt\gui.py
```

- Single file: pick video/audio, choose output `.srt`; batch: pick a folder and each media file gets a
  sibling `.srt` (optional recursion / overwrite)
- Audio decoding is **entirely in memory, no temporary audio files**: audio files use `librosa`
  (16 kHz mono); video and audio librosa can't decode use `ffmpeg` (`-f f32le` piped to stdout into
  numpy). **Only the final `.srt` is written to disk**
- f16 weights + f32 accumulation by default (same word/sentence timestamp accuracy as f32, ~4 GiB VRAM);
  f32 weights selectable; sentence split parameters are adjustable

## Weights and Model Files

This port reads the **upstream HF BF16 safetensors directly**, converting at load time to F16 matrix
weights + F32 1D norms/biases (alignment-head weights stay F32 like upstream's `alignment_head` fp32
policy). A bundled script can also convert the weights to an F16 GGUF (4.04 GiB, loads in **2.6 s** vs
9.8 s from safetensors):

```bat
python tools\convert\convert_cohere_asr_to_gguf.py    :: writes cohere-transcribe-2.0.f16.gguf
```

With the default `dtype="f16"`, `CohereAsr` picks up `<model_dir>/cohere-transcribe-2.0.f16.gguf`
automatically when present (or pass `gguf=` / CLI `--gguf`). Its tensors are byte-identical to the
safetensors f16 path (names, shapes and dtypes).

Required files (~4.3 GB):

```
model/cohere-transcribe-2.0/
  model.safetensors            4.29 GB   BF16, 2.147B parameters
  cohere-transcribe-2.0.f16.gguf  4.04 GB (optional, converted; 3.6× faster to load)
  config.json  generation_config.json  processor_config.json
  tokenizer.json  tokenizer_config.json  special_tokens_map.json  chat_template.jinja
  alignment_tokenizer/tokenizer.json (+ tokenizer_config.json)   # for word timestamps
```

Download:

```powershell
hf download CohereLabs/cohere-transcribe-2.0 --local-dir D:\ProgrammingStuff\TensorLibrary\model\cohere-transcribe-2.0
```

`model/` is gitignored; pass the model dir via `--model <dir>` / `CohereAsr(model_dir=...)` / the GUI.
Default `dtype="f16"` uses ~4.04 GiB VRAM (the ~2 GiB Vulkan single-buffer limit is handled by splitting
into 5 Memory blocks); `dtype="f32"` uses ~8.0 GiB (9 blocks).

## Some Results (RX 7900 XTX, Vulkan)

Single-stream (batch=1), warm medians, model load excluded:

| Input | Weights | Time / speed |
|---|---:|---:|
| 29.5 min Japanese episode (word+sentence timestamps + segmentation) | f32 | **16.1 s** (~110× real time) |
| same | f16 + f32 accumulation (default) | **~15.1 s** (~117× real time; only ~3% slower than old f16-acc) |
| 4.8 min Chinese video (word+sentence timestamps) | f32 | **4.2 s** (~68× real time) |
| same | f16 + f32 accumulation (default) | **3.8 s** (~75× real time) |
| 10.02 s FLEURS clips (ar/en), transcript only | f16 | 116 / 91 ms (86 / 110×) |
| same, with word timestamps | f16 | 139 / 114 ms (72 / 88×) |
| same, transcript / with timestamps | f32 | 133 / 105 ms (76 / 96×); 151 / 124 ms (67 / 81×) |
| 7.57 s short clip | f16 | ~70 ms (~108×); ~88 ms with timestamps |
| Model load: safetensors f16 9.8 s → F16 GGUF 2.6 s | | |

Full episode f32 stage split: pre 0.9 s / enc 4.8 s / dec 7.2 s / align 2.8 s (f16+f32acc: 1.0 / 4.5 /
6.3 / 2.9 s). Decoder ~1.2–1.4 ms/token.

Context (2B, single-stream):

- Original transformers on the same GPU (ROCm, bf16): 7.57 s clip 87 ms preprocess + 131 ms generate
  (≈218 ms); the port is ~2–3× faster
- Apple M5 Pro Metal (CrispASR, 25 s German clip): 88–101× — same ballpark
- RTX 5090 custom CUDA Graph + Q4 decoder (10.02 s clips): 228–314×, ~2–3× faster (GPU class + 4-bit)
- Official vLLM / fast-gpu-asr 4,310–8,718 RTFx are H100/H200 batched/concurrent throughput, a different
  metric from single-stream latency
- Several times faster than CPU-only (5–27×) and transcribe.cpp Vulkan on M1 / Ryzen 4750U (~10–17×)

## Accuracy Validation

- **Aligned with original transformers**: layer-by-layer validation of the f32 port against official
  fp32 references (48 encoder layers, alignment projector/4 blocks/CTC head, every decoder layer,
  logits); 5 FLEURS samples match original bf16 tokens and text exactly; full-episode f32 text and word
  timings match original fp32.
- **Real content**:
  - 29.5 min Japanese anime episode vs a real Chinese/Japanese subtitle release (`Text - JP` main
    dialogue): CER **7.67%** (8.70% including 9 overlay `JP-UP` cues); per-sentence median CER 0%;
    51.6% exact after punctuation stripping; sentence boundaries median 0.11–0.19 s from reference cues;
    frame-level speech activity IoU 0.827
  - 4.8 min Chinese Bilibili video vs OCR of burned-in subtitles (120 cues): CER **3.42%**; per-sentence
    median CER 0%; 55.3% exact; frame activity IoU 0.950
- **Known caveats**:
  - **f16 weights accumulate in f32 by default** (`f32acc=True`): Vulkan's default F16×F32 matmul uses
    the cooperative-matrix f16 accumulator, and rounding error blows up in late encoder layers with
    huge activations (old default: one full-episode chunk drifted ~9.8 s, 969 word texts differed,
    610 words off by >0.5 s). The port now sets `GGML_PREC_F32` on every graph's matmuls and attention
    (`Graph.set_matmul_f32acc`, selecting the f32acc coopmat variants; small-m decode matvecs already
    accumulate in f32): full-episode text is **identical** to f32, all 3604 word texts match, 3599
    timestamps are bit-identical and the other 5 are word-boundary splits (≤0.32 s, none >0.5 s); the
    Chinese video's 1311 words are bit-identical to f32; the FLEURS Japanese sample now recovers a
    comma the original bf16 missed (matching the official sample output); the 7.57 s reference clip
    matches official align_ref except one 10 ms rounding step. Speed is nearly unchanged (15.1 s vs
    14.7 s full episode). `--no-f32acc` / `f32acc=False` restores the f16 accumulator for max speed.
  - On the final silent/music chunk the decoder repeats the last sentence and emits `・` until
    `max_length=512`; verified **token-identical to original transformers fp32** — model behavior, not a
    port bug
  - For zh/ja the alignment token stream drops punctuation and some characters; `sentences.py` maps
    timed words back to the full transcript before segmenting sentences
  - Official word-timestamp eval covers only en/fr/nl; no native streaming, speaker diarization or custom
    vocabulary; audio >35 s is automatically split at quiet points

## Files

```
example/python/cohere_asr_vt/
  weights.py    BF16 safetensors / F16 GGUF -> device Memory (f16/f32 matrix + f32 1D; folds BatchNorm, splits GLU; f32 alignment heads)
  model.py      FastConformer encoder 48 layers + alignment heads (CTC/word boundary) + GQA decoder (fixed-graph bucket cache)
  mel.py        16 kHz resample + numpy STFT / Slaney mel / normalization (matches official feature extractor)
  align.py      word alignment: numpy port of torchaudio forced_align/merge_tokens + word split/alignment/boundary DP
  sentences.py  word -> sentence timestamps segmenter (punct/pause/length, CJK continuation guards) + SRT writer
  asr.py        CohereAsr engine (load / transcribe / align_text)
  audio_io.py   in-memory audio decode (librosa / ffmpeg pipe), no temp files
  cli.py        command line (--timestamps / --sentences / --srt / --text / --gguf / --no-f32acc)
  gui.py        PyQt6 GUI (single file / folder batch -> SRT)
  requirements.txt
tools/convert/convert_cohere_asr_to_gguf.py   BF16 safetensors -> F16/F32 GGUF (shares weights.py mapping)
```

Dependencies: `numpy soundfile soxr tokenizers`; GUI additionally needs `PyQt6 librosa` and `ffmpeg` on
PATH (or `FFMPEG_BIN`).
