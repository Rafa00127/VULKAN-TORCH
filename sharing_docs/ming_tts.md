# Ming-3.0-tts-tiny · 移植

**🌏 Language / 语言:** **中文** · [English](ming_tts.en.md)

[Ming-3.0-tts-tiny](https://github.com/inclusionAI/Ming-3.0-tts)（7.9B 总参 / 1.3B 激活 MoE，44.1 kHz 连续潜在空间 Flow-Matching TTS）在
[vulkan-torch](../README.md) 上的移植，C# 与 Python 两个库各实现了一份（C# 为主力，含融合 10 步 Euler、流式 AudioVAE、OpenAI 兼容服务和 Continuous Batching）：

| | 模型代码 | 可执行入口 |
|---|---|---|
| **C#（主力）** | [`CSharp/MingTtsSharp/`](../example/CSharp/MingTtsSharp/)：`Backbone.cs` / `FlowDiT.cs` / `AudioVae.cs` / `CampPlusExtractor.cs` / `ContinuousBatch.cs` / `MingTts.cs` | [`example/CSharp/MingTts.Net/`](../example/CSharp/MingTts.Net/)（`Cli.cs` / `Server.cs`） |
| **Python** | [`python/ming_tts_vt/`](../example/python/ming_tts_vt/)：`backbone.py` / `flow.py` / `audio_vae.py` / `speaker.py` / `tts.py` / `convert.py` | `python -m example.python.ming_tts_vt.cli` |

C# 端**完全自包含**：单文件 GGUF 内嵌了 `config.json`、`tokenizer.json` 与 `CAM++` 说话人编码器权重，运行时**零 Python、零 CUDA、零 OnnxRuntime**，仅依赖 Vulkan 驱动即可在 Windows A/N/I 卡上运行。

---

## 支持的任务与特性

- **10 种官方任务**：`seed` / `zero_shot`（零样本音色克隆）、`voice_design`（文本捏音色）、`ip`（内置音色如 `UK_Charlotte` / `UK_George` / `US_Emma` / `灵小柔`）、`freeform`（自然语言风格控制）、`emotion`、`dialect`（川渝话 / 广粤话）、`basic`（语速/音高/音量）、`paralinguistic`（笑声/叹气/咳嗽等内联副语言标签）、`multilingual`（中/英/日/韩/德/法/西）、`podcast`（多说话人对话）。
- **单图融合 10 步 Euler-CFG**：把 Flow-DiT 的整个 10 步 EPSS 采样循环展开为**单张静态 Vulkan 图**，每帧只做 1 次 submit，配合 Vulkan Command Buffer 图缓存大幅压低调度延迟。
- **精确流式 AudioVAE**：基于固定 `t=16` 静态滑窗图（`SW=64` + 零动态显存分配），流式与一次性 Batch 解码余弦相似度达 **`0.9999996`**，无接缝咔嗒声。
- **家用版 Continuous Batching**：主队列锁步合批 `Backbone(B) + FlowDiT(B) + Aggregator(B)`（`B ∈ {1, 2, 4, 8, ...}`，`B ≥ 2` 激活 coopmat 矩阵核），辅助队列异步并行跑流式 AudioVAE 与提示预处理；新请求随时原地 Prefill 加入，结束即释放槽位并在负载回落时自动压缩降档。

---

## 用法

### C#（`MingTts.Net.exe`）

```bat
dotnet build example\CSharp\MingTts.Net -c Release

REM 1. 零样本音色克隆（单文件 GGUF，不需要 --model-dir；加 --stream 开启流式解码）
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe synth ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --task zero_shot ^
  --prompt-wav data\ref_audio\melinaref_24k.wav ^
  --prompt-text "I have no doubt you will become Elden Lord. May you take the throne." ^
  --text "你好呀，今天天气真不错。" ^
  --stream --out clone_cs.wav

REM 2. 文本捏音色（voice_design，无需参考音频）
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe synth ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --task voice_design ^
  --style "成熟沉稳的男性纪录片旁白，吐字清晰，节奏舒缓。" ^
  --text "冰川在漫长岁月中缓缓移动，也悄悄记录着气候变化的痕迹。" ^
  --out vd.wav
```

**OpenAI 兼容流式 HTTP 服务（`serve`，默认开启 Continuous Batching）**：

```bat
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe serve ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --port 8000 --max-batch 8 ^
  --voice melina="data\ref_audio\melinaref_24k.wav,I have no doubt you will become Elden Lord. May you take the throne."

REM 流式 PCM（44.1 kHz 16-bit mono，首包 ~170-200 ms）
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" ^
  -d "{\"input\":\"Hello there!\",\"voice\":\"melina\",\"response_format\":\"pcm\"}" -o out.pcm
```

`POST /v1/audio/speech` 支持 `response_format: "wav" | "pcm"`、`voice`（已注册音色或内置 IP 名）、`task` / `style` / `dialect` / `emotion` / `instruction`、`seed` / `cfg_scale` / `flow_steps` / `temperature`。如想切回旧版多独立 Stream 池，加 `--mode streams --workers 2`。

**并发压测（`bench`）**：

```bat
example\CSharp\MingTts.Net\bin\Release\net10.0\MingTts.Net.exe bench ^
  --gguf D:\models\ming-3.0-tts-tiny-q8_0_all.gguf ^
  --max-batch 8 --concurrency 8 --repeats 2 --stream --staggered
```

### Python（`ming_tts_vt`）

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

## 链路

```
参考音频(可选) ──► CAM++ (原生 Vulkan) ──► spk_head (192→1536) ──────────┐
               ──► AudioVAE Encoder (可选) ─► Aggregator (8L DiT) ───────┤
文本 + 控制标签 ──► Tokenizer (157k) ──► word_embeddings ────────────────┴─►
  BailingMoeV3 Backbone (24L: 18×KDA + 6×MLA, L0 Dense + L1..23 128选8 MoE)
      ├─► stop_head (结束判定)
      └─► Flow-DiT (16L DiT, 10步 EPSS Euler-CFG 单图融合, 12.5 Hz latent)
              ├─► 回灌 Aggregator → 下一帧 Backbone AR
              └─► AudioVAE Decoder (24L Qwen2 SW=64 + ISTFT) ──► 44.1 kHz PCM/WAV
```

---

## 权重

直接下载已打包好的自包含单文件 GGUF：[NeemaShioSe/Ming-3.0-TTS.gguf](https://huggingface.co/NeemaShioSe/Ming-3.0-TTS.gguf/tree/main)

- **`ming-3.0-tts-tiny-q8_0_all.gguf`**（**9.33 GB**，推荐）：全 Q8_0（含 Flow-DiT / Aggregator / AudioVAE），省 1 GB 显存且 Flow 更快，12 GB 显卡可跑。
- **`ming-3.0-tts-tiny-q8_0.gguf`**（**10.35 GB**）：Q8_0 骨干 + F16 小模块。

也可自行从上游 [inclusionAI/Ming-3.0-tts-tiny](https://huggingface.co/inclusionAI/Ming-3.0-tts-tiny) 转换（脚本会自动把 `config.json`、`tokenizer.json` 和 `campplus.onnx` 打进单文件 GGUF，并裁掉 TTS 用不到的 `lm_head`）：

```bat
python -m example.python.ming_tts_vt.convert ^
  --src path\to\Ming-3.0-tts-tiny ^
  --out ming-3.0-tts-tiny-q8_0_all.gguf ^
  --preset q8_0_all
```

支持预设：`q8_0`、`q8_0_all`、`q6_k`、`q4_k`、`f16`。

---

## 性能实测（RX 7900 XTX，C#，`q8_0_all`，44.1 kHz 流式）

| 模式 / 并发 | 总音频 | 墙钟 | 聚合吞吐 | 等效 RTF | 首包 TTFA (min/med/max) |
|---|---:|---:|---:|---:|---:|
| 旧 4 队列独立 Stream（非合批） | 37.12 s | 5.64 s | 6.58× RT | 0.152× | — |
| **Continuous Batch `B=1`（单流）** | 4.64 s | 1.13 s | **4.12× RT** | 0.243× | **170 / 170 / 170 ms** |
| **Continuous Batch `B=4`（2 轮）** | 37.12 s | 3.84 s | **9.66× RT** | 0.104× | **329 / 352 / 393 ms** |
| **Continuous Batch `B=8`（2 轮）** | 74.24 s | 4.58 s | **16.22× RT** | **0.062×** | **485 / 557 / 649 ms** |
| **Continuous Batch `B=8` 错峰混长** | 65.60 s | 5.36 s | **12.24× RT** | 0.082× | **235 / 321 / 556 ms** |
| **Continuous Batch `B=16`** | 72.96 s | 4.29 s | **17.00× RT** | **0.059×** | 1023 / 1135 / 1232 ms |

- 端到端 HTTP OpenAI 流式实测（单请求）：首包 PCM **~200 ms**；4 路混长并发首波含冷建图 **TTFA 361–401 ms**。
- 其他示例模型总览见 [example-models.md](example-models.md)。
