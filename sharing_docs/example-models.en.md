# Example Models

**🌏 Language / 语言:** [中文](example-models.md) · **English**

The repo ports six models (three TTS, two OCR, one ASR) using
[vulkantorch / VulkanTorch.Net](../README.en.md). Each gets one short paragraph and the
findings here; **the details live in each model's own md**.

## Contents

| Model | Ported in | Details |
|---|---|---|
| Ming-3.0-tts-tiny — 7.9B MoE (1.3B active) 44.1 kHz streaming TTS | C# + Python | [ming_tts.en.md](ming_tts.en.md) |
| HiggsTTS v3 — a 4B TTS | C# + Python | [higgstts.en.md](higgstts.en.md) |
| IndexTTS 2.5 — zero-shot cloning + emotion | C# | [indextts.en.md](indextts.en.md) |
| PP-OCRv6 — text detection + recognition | Python | [paddleocr.en.md](paddleocr.en.md) |
| PaddleOCR-VL 1.8 — whole-page OCR / tables / formulas / spotting | Python | [paddleocrvl.en.md](paddleocrvl.en.md) |
| Cohere Transcribe 2.0 — 14-language ASR + word/sentence timestamps | Python | [cohere_asr.en.md](cohere_asr.en.md) |

---

## Ming-3.0-tts-tiny

> - **Details** — **[ming_tts.en.md](ming_tts.en.md)**
> - **Weights** — [NeemaShioSe/Ming-3.0-TTS.gguf](https://huggingface.co/NeemaShioSe/Ming-3.0-TTS.gguf/tree/main) (`q8_0_all` 9.33 GB / `q8_0` 10.35 GB, single-file self-contained)
> - **Upstream** — [inclusionAI/Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts)

A 7.9B total / 1.3B active hybrid MoE TTS (18× KDA + 6× MLA + 128-top8 MoE + 16-layer Flow-DiT + 44.1 kHz AudioVAE + CAM++),
ported primarily in C# ([`example/CSharp/MingTtsSharp/`](../example/CSharp/MingTtsSharp/) / `MingTts.Net/`, fully self-contained with zero Python/ONNX dependencies) alongside Python ([`example/python/ming_tts_vt/`](../example/python/ming_tts_vt/)).
Supports all 10 upstream tasks (zero-shot cloning, voice design, dialects, emotions, inline paralinguistic tags, multi-speaker podcasts, etc.).

On RX 7900 XTX (`q8_0_all`), single-stream runs at **RTF 0.237–0.243 (~4.2× real time)** with **170 ms** in-process streaming TTFA (~200 ms over HTTP OpenAI PCM streaming; streaming vs batch decode `cos = 0.9999996`).
With built-in **Continuous Batching** (lockstep batched Backbone + fused 10-step Flow-DiT + Aggregator), 8-way streaming reaches **16.22× RT (effective RTF 0.062)** and 16-way reaches **17.00× RT**.

---

## HiggsTTS v3

> - **Details** — **[higgstts.en.md](higgstts.en.md)**
> - **Weights** — [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf) (~4 GB)
> - **Upstream** — [bosonai/higgs-audio-v3-tts-4b](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b)

HiggsTTS (4B) is ported once per library:
Python in [`example/python/higgstts_vt/`](../example/python/higgstts_vt/), C# in
[`example/CSharp/HiggsTtsSharp/`](../example/CSharp/HiggsTtsSharp/) (CLI in `HiggsTts.Net/`),
both self-contained.
Reference audio → RVQ codes → stuffed into the prompt → Qwen3 36-layer AR → DAC decode.

The two implementations are **bit-identical** (DAC decode and AR logits match), speed is
**0.2–0.3 RTF**, and nearly all of it goes into the 36-layer backbone AR.

---

## IndexTTS 2.5

> - **Details** — **[indextts.en.md](indextts.en.md)**
> - **Weights** — [NeemaShioSe/IndexTTS2.5.gguf](https://huggingface.co/NeemaShioSe/IndexTTS2.5.gguf) (~3.3 GB)
> - **Upstream** — [index-tts/index-tts](https://github.com/index-tts/index-tts)

A C# port of IndexTTS 2.5 (zero-shot voice cloning + emotion control, 99 languages including
zh/en/ja/es). The whole chain (text frontend → GPT-2 AR → semantic codec → s2mel/CFM → BigVGAN,
plus the reference audio's fbank/Wav2Vec2-BERT/CAMPPlus) lives in
[`example/CSharp/IndexTtsSharp/`](../example/CSharp/IndexTtsSharp/) (CLI in `IndexTts.Net/`),
self-contained.

`--emo` blends 8 emotions and `--text` accepts `<char|pronunciation>` annotations;
**RTF 0.314** (f16) / **0.298** (q8).

---

## PP-OCRv6 (PaddleOCR)

> - **Details** — **[paddleocr.en.md](paddleocr.en.md)**
> - **Weights** — [NeemaShioSe/paddleocr.gguf](https://huggingface.co/NeemaShioSe/paddleocr.gguf) (rec + det + dict)
> - **Upstream** — [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)

A port of PaddleOCR's **PP-OCRv6_medium_det / _rec**, Python-only
([`example/python/ocr_vt/`](../example/python/ocr_vt/)), self-contained `.pyd`. A cropped line (or
a whole region) in, text out — page segmentation is the caller's job.

Recognition is rec-only by default; `det=True` detects boxes first. Transcripts agree with the
CPU baseline **99.95%** of the time, it's **7–15× faster than the CPU pipeline**, within a few
percent of PyTorch (ROCm) on new input sizes, and faster at a fixed input size (0.076 s vs
0.12 s).

---

## PaddleOCR-VL 1.8

> - **Details** — **[paddleocrvl.en.md](paddleocrvl.en.md)**
> - **Weights** — [PaddlePaddle/PaddleOCR-VL-1.8-GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/tree/main) (model + mmproj)
> - **Upstream** — [PaddlePaddle/PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)

A 0.9B **vision-language model** (ERNIE-4.5-0.3B plus a modified SigLIP tower), Python-only
([`example/python/paddleocrvl_vt/`](../example/python/paddleocrvl_vt/)). Image plus a task prefix
(`OCR:` / `Table Recognition:` / `Spotting:` / ...) in, structured text or text lines with boxes
out. The 1.8 recognition VLM shares the 1.5/1.6 architecture — only weights changed (upstream's new
PP-DocLayoutV4 layout stage is not part of this port).

Output is **byte-identical** to a llama-server on llama.cpp (ROCm) (verified on the 1.6 weights); a
937-token screenshot takes 0.77 s (the vision tower is 0.46 s of that, decode is 482 tok/s
steady-state).

---

## Cohere Transcribe 2.0

> - **Details** — **[cohere_asr.en.md](cohere_asr.en.md)**
> - **Weights** — [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (BF16 safetensors, ~4.3 GB, direct from upstream; optional F16 GGUF conversion, 4.04 GB, loads in 2.6 s)

A 2B Conformer encoder-decoder ASR (14 languages, verbatim/clean, 10 ms word timestamps, forced
alignment), Python-only ([`example/python/cohere_asr_vt/`](../example/python/cohere_asr_vt/)), with a
PyQt6 GUI (single file / folder batch -> SRT; all audio decoding in memory via librosa/ffmpeg pipe, no
temporary files).

Single-stream RX 7900 XTX: 29.5 min Japanese episode with word/sentence timestamps **16.1 s (f32) /
~15.1 s (f16 + f32 accumulation, default)** (~110–117× real time); 4.8 min Chinese 3.8–4.2 s; 10 s clips
86–110× (f16, 72–88× with timestamps). Output matches original transformers (all 5 FLEURS samples match
the official sample outputs); default f16 weights + f32 accumulation gives f32-level timestamp accuracy.
