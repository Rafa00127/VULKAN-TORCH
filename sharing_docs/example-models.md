# 示例模型

**🌏 Language / 语言:** **中文** · [English](example-models.en.md)

仓库里用 [vulkantorch / VulkanTorch.Net](../README.md) 移植了六个模型（三个 TTS、两个 OCR、一个 ASR）。
这里每个只写一段简介和结论，**详细内容在各自的 md 里**。

## 目录

| 模型 | 移植的语言 | 详细 |
|---|---|---|
| Ming-3.0-tts-tiny — 7.9B MoE (1.3B 激活) 44.1 kHz 流式 TTS | C# + Python | [ming_tts.md](ming_tts.md) |
| HiggsTTS v3 — 4B TTS | C# + Python | [higgstts.md](higgstts.md) |
| IndexTTS 2.5 — 零样本克隆 + 情绪 | C# | [indextts.md](indextts.md) |
| PP-OCRv6 — 文本检测 + 识别 | Python | [paddleocr.md](paddleocr.md) |
| PaddleOCR-VL 1.8 — 整页 OCR / 表格 / 公式 / 出框 | Python | [paddleocrvl.md](paddleocrvl.md) |
| Cohere Transcribe 2.0 — 14 语言 ASR + 词/句级时间戳 | Python | [cohere_asr.md](cohere_asr.md) |

---

## Ming-3.0-tts-tiny

> - **详细文档** —— **[ming_tts.md](ming_tts.md)**
> - **权重** —— [NeemaShioSe/Ming-3.0-TTS.gguf](https://huggingface.co/NeemaShioSe/Ming-3.0-TTS.gguf/tree/main)（`q8_0_all` 9.33 GB / `q8_0` 10.35 GB，单文件自包含）
> - **上游** —— [inclusionAI/Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts)

7.9B 总参 / 1.3B 激活的混合 MoE TTS（18 层 KDA + 6 层 MLA + 128 选 8 MoE + 16 层 Flow-DiT + 44.1 kHz AudioVAE + CAM++），
C# 主力实现（[`example/CSharp/MingTtsSharp/`](../example/CSharp/MingTtsSharp/) / `MingTts.Net/`，全自包含零 Python/ONNX 依赖）与 Python 实现（[`example/python/ming_tts_vt/`](../example/python/ming_tts_vt/)）。
支持全部 10 种官方任务（零样本克隆、文本捏音色、方言、情绪、副语言标签、多说话人播客等）。

RX 7900 XTX 上 `q8_0_all` 单流 **RTF 0.237–0.243（~4.2× 实时）**、库内流式首包 **170 ms**（HTTP OpenAI 流式 ~200 ms，流式与 Batch 解码 `cos = 0.9999996`）；
内置 **Continuous Batching**（Backbone + 融合 10 步 Flow-DiT + Aggregator 锁步合批），8 路流式吞吐达 **16.22× RT（等效 RTF 0.062）**，16 路达 **17.00× RT**。

---

## HiggsTTS v3

> - **详细文档** —— **[higgstts.md](higgstts.md)**
> - **权重** —— [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf)（约 4GB）
> - **上游** —— [bosonai/higgs-audio-v3-tts-4b](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b)

HiggsTTS（4B）两个库各移植了一份：Python 在 [`example/python/higgstts_vt/`](../example/python/higgstts_vt/)，
C# 在 [`example/CSharp/HiggsTtsSharp/`](../example/CSharp/HiggsTtsSharp/)（命令行在 `HiggsTts.Net/`），都自包含。
参考音频 → RVQ 码 → 塞进 prompt → Qwen3 36 层 AR → DAC 解码。

两份实现**逐位对齐**（DAC 解码和 AR logits 一致），速度 **0.2~0.3 RTF**，耗时几乎全在
36 层 backbone AR。

---

## IndexTTS 2.5

> - **详细文档** —— **[indextts.md](indextts.md)**
> - **权重** —— [NeemaShioSe/IndexTTS2.5.gguf](https://huggingface.co/NeemaShioSe/IndexTTS2.5.gguf)（约 3.3GB）
> - **上游** —— [index-tts/index-tts](https://github.com/index-tts/index-tts)

IndexTTS 2.5（零样本音色克隆 + 情绪控制，中/英/日/西等 99 种语言）的 C# 移植，
整条链路（文本前端 → GPT-2 AR → 语义 codec → s2mel/CFM → BigVGAN，外加参考音频的
fbank/Wav2Vec2-BERT/CAMPPlus）都在
[`example/CSharp/IndexTtsSharp/`](../example/CSharp/IndexTtsSharp/)（命令行在 `IndexTts.Net/`），自包含。

`--emo` 可混 8 种情绪，`--text` 里可以写 `<字|读音>` 发音标注；**RTF 0.314**（f16）/ **0.298**（q8）。

---

## PP-OCRv6（PaddleOCR）

> - **详细文档** —— **[paddleocr.md](paddleocr.md)**
> - **权重** —— [NeemaShioSe/paddleocr.gguf](https://huggingface.co/NeemaShioSe/paddleocr.gguf)（rec + det + dict）
> - **上游** —— [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)

PaddleOCR 的 **PP-OCRv6_medium_det / _rec** 移植，只做了 Python 端
（[`example/python/ocr_vt/`](../example/python/ocr_vt/)），自包含 `.pyd`。输入裁好的单行
（或一整块区域），输出文本——整页怎么切行是调用方的事。

识别默认只跑 rec，`det=True` 才先检测再识别。识别结果与 CPU 版一致率 **99.95%**，
比 CPU 流水线快 **7~15×**；新输入尺寸下与 PyTorch(ROCm) 相差 2~8%，固定输入尺寸下更快
（B：0.076 s vs 0.12 s）。

---

## PaddleOCR-VL 1.8

> - **详细文档** —— **[paddleocrvl.md](paddleocrvl.md)**
> - **权重** —— [PaddlePaddle/PaddleOCR-VL-1.8-GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/tree/main)（主模型 + mmproj）
> - **上游** —— [PaddlePaddle/PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)

0.9B 的**视觉语言模型**（ERNIE-4.5-0.3B + 改过的 SigLIP 视觉塔），Python 端
（[`example/python/paddleocrvl_vt/`](../example/python/paddleocrvl_vt/)）。喂图 + 任务前缀
（`OCR:` / `Table Recognition:` / `Spotting:` …），出结构化文本或带框的文字行。识别 VLM 1.8 与
1.5/1.6 同架构、只更新权重（上游新增的 PP-DocLayoutV4 版面阶段不在这里）。

输出与 llama.cpp(ROCm) 的 llama-server **逐字一致**（1.6 权重时期验证）；整张 937 token 的截图
0.77 s（视觉塔占 0.46 s，解码稳态 482 tok/s）。

---

## Cohere Transcribe 2.0

> - **详细文档** —— **[cohere_asr.md](cohere_asr.md)**
> - **权重** —— [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（BF16 safetensors，约 4.3 GB，直接用上游；也可转为 F16 GGUF，4.04 GB，加载 2.6 s）

2B 的 Conformer encoder-decoder ASR（14 语言、verbatim/clean、10 ms 词级时间戳、强制对齐），
Python 端（[`example/python/cohere_asr_vt/`](../example/python/cohere_asr_vt/)），带 PyQt6 GUI
（单文件/批量出 SRT；音频解码全在内存，librosa/ffmpeg 管道，不写临时文件）。

单流 RX 7900 XTX：29.5 min 日语全集带词/句时间戳 **16.1 s（f32）/ ~15.1 s（f16+f32 累加，默认）**
（~110–117× 实时）；中文 4.8 min 3.8–4.2 s；10 s 片段 86–110×（f16，带时间戳 72–88×）。输出与原版
transformers 对齐（5 条 FLEURS 样本与官方 sample 一致）；默认 f16 权重 + f32 累加，词时间戳精度同 f32。
