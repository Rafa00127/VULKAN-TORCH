# Ming-3.0-tts-tiny · Port

**🌏 Language / 语言:** [中文](ming_tts.md) · **English**

Port of [Ming-3.0-tts-tiny](https://github.com/inclusionAI/Ming-3.0-tts) (7.9B total / 1.3B active MoE, 44.1 kHz continuous-latent Flow-Matching TTS) on
[vulkan-torch](../README.en.md), implemented in both C# and Python (C# is the primary runtime, featuring fused 10-step Euler, streaming AudioVAE, OpenAI-compatible HTTP server, and Continuous Batching):

| | Model code | Entry point |
|---|---|---|
| **C# (primary)** | [`CSharp/MingTtsSharp/`](../example/CSharp/MingTtsSharp/): `Backbone.cs` / `FlowDiT.cs` / `AudioVae.cs` / `CampPlusExtractor.cs` / `ContinuousBatch.cs` / `MingTts.cs` | [`example/CSharp/MingTts.Net/`](../example/CSharp/MingTts.Net/) (`Cli.cs` / `Server.cs`) |
| **Python** | [`python/ming_tts_vt/`](../example/python/ming_tts_vt/): `backbone.py` / `flow.py` / `audio_vae.py` / `speaker.py` / `tts.py` / `convert.py` | `python -m example.python.ming_tts_vt.cli` |

The C# side is **100% self-contained**: a single GGUF embeds `config.json`, `tokenizer.json`, and all `CAM++` speaker-encoder weights — **zero Python, zero CUDA, zero OnnxRuntime** at runtime, requiring only a Vulkan driver across AMD/NVIDIA/Intel GPUs.

---

## Supported Tasks & Highlights

- **All 10 upstream tasks**: `seed` / `zero_shot` (voice cloning), `voice_design`, `ip` (built-in voices e.g. `UK_Charlotte` / `UK_George` / `US_Emma` / `灵小柔`), `freeform`, `emotion`, `dialect` (Sichuanese / Cantonese), `basic` (speed/pitch/volume), `paralinguistic` (inline laughter/sigh/cough tags), `multilingual` (zh/en/ja/ko/de/fr/es), and `podcast` (multi-speaker dialogue).
- **Single-graph fused 10-step Euler-CFG**: unrolls the entire 10-step EPSS ODE/SDE loop into **one static Vulkan graph** (1 submit per AR token instead of 10), paired with Vulkan Command Buffer graph replay.
- **Exact streaming AudioVAE**: fixed `t=16` static sliding-window graph (`SW=64`, zero per-chunk GPU allocation), matching one-shot batch decode at **`cos = 0.9999996`** with zero chunk boundary clicks.
- **Home-edition Continuous Batching**: main Vulkan stream runs lockstep batched `Backbone(B) + FlowDiT(B) + Aggregator(B)` (`B ∈ {1, 2, 4, 8, ...}`, activating `KHR_coopmat` matrix cores at `B ≥ 2`), while an auxiliary Vulkan stream overlaps streaming AudioVAE decoding and prompt prep. New requests prefill directly into free slots between ticks, finished slots release immediately, and slots compact down to smaller buckets (`8→4→2→1`) as load drains.

---

## Usage

### C# (`MingTts.Net.exe`)

```bat
dotnet build example\CSharp\MingTts.Net -c Release

REM 1. Zero-shot voice cloning (single-file GGUF, no --model-dir needed; add --stream for streaming decode)
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe synth ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --task zero_shot ^
  --prompt-wav data\ref_audio\melinaref_24k.wav ^
  --prompt-text "I have no doubt you will become Elden Lord. May you take the throne." ^
  --text "Hello, how you doing these days?" ^
  --stream --out clone_cs.wav

REM 2. Voice design (no reference audio required)
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe synth ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --task voice_design ^
  --style "Warm, resonant male documentary narrator with clear diction and calm pacing." ^
  --text "The glacier moves imperceptibly across the centuries, recording every shift in climate." ^
  --out vd.wav
```

**OpenAI-compatible streaming HTTP server (`serve`, Continuous Batching enabled by default)**:

```bat
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe serve ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --port 8000 --max-batch 8 ^
  --voice melina="data\ref_audio\melinaref_24k.wav,I have no doubt you will become Elden Lord. May you take the throne."

REM Chunked streaming PCM (44.1 kHz 16-bit mono, ~170-200 ms TTFA)
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" ^
  -d "{\"input\":\"Hello there!\",\"voice\":\"melina\",\"response_format\":\"pcm\"}" -o out.pcm
```

`POST /v1/audio/speech` accepts `response_format: "wav" | "pcm"`, `voice` (registered voice or built-in IP), `task` / `style` / `dialect` / `emotion` / `instruction`, and `seed` / `cfg_scale` / `flow_steps` / `temperature`. Pass `--mode streams --workers 2` to use the legacy independent-stream worker pool.

**Concurrency benchmark (`bench`)**:

```bat
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe bench ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --max-batch 8 --concurrency 8 --repeats 2 --stream --staggered
```

### Python (`ming_tts_vt`)

```bat
python -m example.python.ming_tts_vt.cli ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0.gguf ^
  --model-dir path\to\Ming-3.0-tts-tiny ^
  --task zero_shot ^
  --prompt-wav data\ref_audio\melinaref_24k.wav ^
  --prompt-text "I have no doubt you will become Elden Lord." ^
  --text "Hello, how you doing these days?" ^
  --out clone_py.wav
```

---

## Pipeline

```
Ref audio (opt) ──► CAM++ (native Vulkan) ──► spk_head (192→1536) ────────┐
                ──► AudioVAE Encoder (opt) ─► Aggregator (8L DiT) ────────┤
Text + controls ──► Tokenizer (157k) ──► word_embeddings ─────────────────┴─►
  BailingMoeV3 Backbone (24L: 18×KDA + 6×MLA, L0 Dense + L1..23 128-top8 MoE)
      ├─► stop_head
      └─► Flow-DiT (16L DiT, fused 10-step EPSS Euler-CFG, 12.5 Hz latent)
              ├─► Aggregator → next AR step
              └─► AudioVAE Decoder (24L Qwen2 SW=64 + ISTFT) ──► 44.1 kHz PCM/WAV
```

---

## Weights

Pre-converted self-contained single-file GGUFs: [NeemaShioSe/Ming-3.0-TTS.gguf](https://huggingface.co/NeemaShioSe/Ming-3.0-TTS.gguf/tree/main)

- **`ming-3.0-tts-tiny-q8_0_all.gguf`** (**9.33 GB**, recommended): full Q8_0 including Flow-DiT / Aggregator / AudioVAE — saves 1 GB VRAM and runs faster Flow; fits on 12 GB GPUs.
- **`ming-3.0-tts-tiny-q8_0.gguf`** (**10.35 GB**): Q8_0 backbone + F16 small modules.

Or convert directly from [inclusionAI/Ming-3.0-tts-tiny](https://huggingface.co/inclusionAI/Ming-3.0-tts-tiny) (automatically embeds `config.json`, `tokenizer.json`, and `campplus.onnx`, and strips unused `lm_head`):

```bat
python -m example.python.ming_tts_vt.convert ^
  --src path\to\Ming-3.0-tts-tiny ^
  --out ming-3.0-tts-tiny-q8_0_all.gguf ^
  --preset q8_0_all
```

Presets: `q8_0`, `q8_0_all`, `q6_k`, `q4_k`, `f16`.

---

## Benchmarks (RX 7900 XTX, C#, `q8_0_all`, 44.1 kHz Streaming)

| Mode / Concurrency | Total audio | Wall | Aggregate throughput | Effective RTF | TTFA (min/med/max) |
|---|---:|---:|---:|---:|---:|
| Legacy 4 independent streams | 37.12 s | 5.64 s | 6.58× RT | 0.152× | — |
| **Continuous Batch `B=1` (single)** | 4.64 s | 1.13 s | **4.12× RT** | 0.243× | **170 / 170 / 170 ms** |
| **Continuous Batch `B=4` (2 waves)** | 37.12 s | 3.84 s | **9.66× RT** | 0.104× | **329 / 352 / 393 ms** |
| **Continuous Batch `B=8` (2 waves)** | 74.24 s | 4.58 s | **16.22× RT** | **0.062×** | **485 / 557 / 649 ms** |
| **Continuous Batch `B=8` staggered** | 65.60 s | 5.36 s | **12.24× RT** | 0.082× | **235 / 321 / 556 ms** |
| **Continuous Batch `B=16`** | 72.96 s | 4.29 s | **17.00× RT** | **0.059×** | 1023 / 1135 / 1232 ms |

- End-to-end OpenAI HTTP streaming (single request): **~200 ms** first PCM chunk; 4-client mixed-length concurrent cold wave: **361–401 ms TTFA**.
- See [example-models.en.md](example-models.en.md) for all ported models.
