# Cohere Transcribe 2.0 · Python 移植

**🌏 Language / 语言:** **中文** · [English](cohere_asr.en.md)

把 [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（Apache-2.0，2B ASR）
移植到 [vulkan-torch](../README.md)，代码在 [`example/python/cohere_asr_vt/`](../example/python/cohere_asr_vt/)。

所有示例模型的概览：[example-models.md](example-models.md)。

模型是 **FastConformer encoder（48 层 × 1280，RoPE / QK-RMSNorm / SwiGLU）+ 8 层 GQA Transformer decoder（1024 宽）**，
支持 14 种语言（ar/de/el/en/es/fr/it/ja/ko/nl/pl/pt/vi/zh）、verbatim/clean 两种转写模式、
**10 ms 词级时间戳**（encoder 第 8 层后的 CTC 头 + 第 24 层后的 word boundary 头）以及强制对齐（forced alignment）。

## 快速开始

```python
import sys
sys.path[:0] = ["<repo>", "<repo>/example/python"]   # vulkantorch，然后是 cohere_asr_vt
from cohere_asr_vt import CohereAsr

asr = CohereAsr("model/cohere-transcribe-2.0")   # 默认 f16 权重 + f32 累加：精度同 f32、显存减半

r = asr.transcribe("test_audio/melinaref_24k.wav", language="en", word_timestamps=True)
r["text"]          # 转写文本
r["words"]         # [{"text", "timestamp": (start, end)}, ...]（词/字级，10 ms）
r["sentences"]     # [{"text", "start", "end", ...}, ...]（句级时间戳，由词时间戳+标点/停顿切分）
r["alignment"]     # 官方同结构的 {"chunks", "unaligned_words", "alignment_error"}

al = asr.align_text("some.wav", "已知文本", language="zh")      # 强制对齐已有文本
```

命令行：

```bat
python example\python\cohere_asr_vt\cli.py ^
  --audio test_audio\melinaref_24k.wav --language en --timestamps --sentences --srt out.srt
python example\python\cohere_asr_vt\cli.py --audio some.wav --language zh --text "已知文本"   :: 强制对齐
```

PyQt6 GUI（单文件出 SRT / 选文件夹批量出 SRT）：

```bat
python example\python\cohere_asr_vt\gui.py
```

- 单文件：选视频/音频 → 选输出 `.srt`；批量：选文件夹 → 每个媒体旁生成同名 `.srt`（可选递归子目录/覆盖已有）
- 音频解码**全在内存里完成，不写临时音频文件**：音频文件走 `librosa`（16 kHz 单声道）；视频和
  librosa 解不了的音频走 `ffmpeg`（`-f f32le` 管道到 stdout 直接进 numpy）。**落盘的只有最终 `.srt`**
- 默认 f16 权重 + f32 累加（词/句时间戳精度同 f32，约 4 GiB 显存）；可切 f32 权重。
  分句参数（最大时长/字符数/停顿）可调

## 权重与模型文件

这里**直接读上游 HF 的 BF16 safetensors**，加载时在内存里转成 F16 矩阵权重 + F32 1D norm/bias
（对齐头权重保持 F32，与官方 `alignment_head` 保持 fp32 一致）。也可以用自带脚本转成 F16 GGUF
（4.04 GiB，加载 **2.6 s** vs safetensors 9.8 s）：

```bat
python tools\convert\convert_cohere_asr_to_gguf.py    :: 生成 cohere-transcribe-2.0.f16.gguf
```

默认 `dtype="f16"` 时，模型目录里若有 `cohere-transcribe-2.0.f16.gguf` 会自动加载（也可 `gguf=`
或 CLI `--gguf` 指定）。GGUF 与 safetensors 路径的张量名/类型逐字节一致。

必需文件（约 4.3 GB）：

```
model/cohere-transcribe-2.0/
  model.safetensors            4.29 GB   BF16，2.147B 参数
  cohere-transcribe-2.0.f16.gguf  4.04 GB （可选，转换得到；加载快 3.6×）
  config.json  generation_config.json  processor_config.json
  tokenizer.json  tokenizer_config.json  special_tokens_map.json  chat_template.jinja
  alignment_tokenizer/tokenizer.json (+ tokenizer_config.json)   # 词级时间戳用
```

下载：

```powershell
hf download CohereLabs/cohere-transcribe-2.0 --local-dir D:\ProgrammingStuff\TensorLibrary\model\cohere-transcribe-2.0
```

`model/` 已 gitignore；模型目录用 `--model <dir>` / `CohereAsr(model_dir=...)` / GUI 里选择。
默认 `dtype="f16"` 权重约 4.04 GiB 显存（Vulkan 单 buffer 上限约 2 GiB，内部自动分成 5 块 Memory），
`dtype="f32"` 约 8.0 GiB（9 块）。

## 一些测试结果（RX 7900 XTX，Vulkan）

单流（batch=1），warm 中位数，模型加载不计：

| 输入 | 权重 | 耗时 / 速度 |
|---|---:|---:|
| 29.5 min 日语动画全集（带词/句时间戳 + 分句） | f32 | **16.1 s**（~110× 实时） |
| 同上 | f16 + f32 累加（默认） | **~15.1 s**（~117× 实时；比旧 f16 累加仅慢 ~3%） |
| 4.8 min 中文视频（带词/句时间戳） | f32 | **4.2 s**（~68× 实时） |
| 同上 | f16 + f32 累加（默认） | **3.8 s**（~75× 实时） |
| 10.02 s FLEURS 片段（阿/英），纯转写 | f16 | 116 / 91 ms（86 / 110×） |
| 同上，带词级时间戳 | f16 | 139 / 114 ms（72 / 88×） |
| 同上，纯转写 / 带时间戳 | f32 | 133 / 105 ms（76 / 96×）；151 / 124 ms（67 / 81×） |
| 7.57 s 短音频 | f16 | ~70 ms（~108×）；带时间戳 ~88 ms |
| 模型加载：safetensors f16 9.8 s → F16 GGUF 2.6 s | | |

全集 f32 分阶段：pre 0.9 s / enc 4.8 s / dec 7.2 s / align 2.8 s
（f16+f32acc：1.0 / 4.5 / 6.3 / 2.9 s；decoder 约 1.2–1.4 ms/token）。48 层 encoder + decoder 之后的
alignment logits 回传是带时间戳模式里可优化的一块（见 `docs/cohere_asr_optimization_todo.md`，本地笔记）。

横向对比（2B 单流）：

- 原版 transformers（同卡 ROCm，bf16）：7.57 s 片段预处理 87 ms + generate 131 ms（≈218 ms），端口快约 2–3×
- Apple M5 Pro Metal（CrispASR，25 s 德语片段）：88–101× → 和本端口同档
- RTX 5090 定制 CUDA Graph + Q4 decoder（10.02 s 片段）：228–314×，比本端口快约 2–3×（GPU 档位 + 4-bit 量化）
- 官方 vLLM / fast-gpu-asr 的 4,310–8,718 RTFx 是 H100/H200 批处理/128 并发吞吐，和单流延迟不是一个口径
- 比 CPU-only（约 5–27×）和 transcribe.cpp 在 M1 / Ryzen 4750U 上的 Vulkan（~10–17×）快数倍

## 精度验证

- **与原版 transformers 对齐**：移植 f32 对官方 fp32 参考逐层校验（encoder 48 层、alignment 头
  projector/4 个 block/CTC 头、decoder 每层、logits）；5 条 FLEURS 样本 token 与文本与原版 bf16
  完全一致；`--dtype f32` 的全集文本/词时间也与原版 fp32 对齐。
- **实际内容**：
  - 日语动画全集 29.5 min（对绿茶字幕组中日对照 ASS 的 `Text - JP` 主对白）：CER **7.67%**
    （含 9 条 `JP-UP` 叠加台词口径 8.70%）；逐句 CER 中位 0%，去标点后 51.6% 句完全一致；
    句子起止时间相对参考 cue 中位 0.11–0.19 s，帧级语音活动 IoU 0.827
  - 中文 B 站视频 4.8 min（对画面烧录字幕 OCR 参考，120 cue）：CER **3.42%**，逐句 CER 中位 0%，
    55.3% 句去标点后完全一致，帧级活动 IoU 0.950
- **已知注意点**：
  - **f16 权重默认 f32 累加**（`f32acc=True`）：Vulkan 对 F16×F32 matmul 默认走 cooperate-matrix
    f16 累加器，encoder 后层激活很大时舍入误差会被放大（旧默认 f16 累加在全片日语有 1 个 chunk 词时间
    偏 ~9.8 s、969 词文本不同、610 词时间差 >0.5 s）。现在默认给图和 attention 打 `GGML_PREC_F32`
    （`Graph.set_matmul_f32acc`，走 f32acc 变体；小 m 的 decode matvec 本来就是 f32 累加）：
    全片文本与 f32 **完全一致**，3604 词文本全同、3599 词时间逐位相同，其余 5 词是切词边界差（≤0.32 s，
    0 个 >0.5 s）；中文 B 站视频 1311 词文本/时间与 f32 逐位相同；FLEURS 日语样本还补回了原版 bf16 漏掉
    的逗号（与官方 sample 输出一致）；7.57 s 参考片段词时间与官方对齐仅 1 词差 10 ms。
    速度几乎不变（全集 15.1 s vs 旧 f16 累加 14.7 s）。
    需要极致速度可用 `--no-f32acc` / `f32acc=False` 退回 f16 累加。
  - 片尾 chunk（最后 30s 静音/音乐段）模型会重复最后一句并输出连续 `・` 到 `max_length=512`；
    实测**原版 transformers fp32 逐 token 相同**，属模型/精度行为，不是移植 bug
  - 中文/日文对齐头的词流会丢掉纯标点/部分字符，`sentences.py` 会把词时间映射回完整转写文本再分句
  - 官方词时间戳评测只覆盖 en/fr/nl；模型无原生流式、无说话人分离、无自定义词表；>35 s 自动按静音切块

## 文件

```
example/python/cohere_asr_vt/
  weights.py    BF16 safetensors / F16 GGUF -> 设备 Memory（f16/f32 矩阵 + f32 1D；折 BatchNorm、拆 GLU；对齐头 f32）
  model.py      FastConformer encoder 48 层 + alignment 头（CTC/word boundary）+ GQA decoder（固定图桶缓存）
  mel.py        16 kHz 重采样 + numpy STFT / Slaney mel / 归一化（与官方 feature extractor 对齐）
  align.py      词级对齐：torchaudio forced_align/merge_tokens 的 numpy 重写 + 词切分/对齐/边界 DP
  sentences.py  词级 -> 句级时间戳分句器（标点/停顿/超长切分，中英日接续词守卫）+ SRT 生成
  asr.py        CohereAsr 引擎（load / transcribe / align_text）
  audio_io.py   内存音频解码（librosa / ffmpeg pipe），不落盘
  cli.py        命令行（--timestamps / --sentences / --srt / --text / --gguf / --no-f32acc）
  gui.py        PyQt6 GUI（单文件/文件夹批量出 SRT）
  requirements.txt
tools/convert/convert_cohere_asr_to_gguf.py   BF16 safetensors -> F16/F32 GGUF（与 weights.py 共用映射）
```

依赖：`numpy soundfile soxr tokenizers`；GUI 另需 `PyQt6 librosa`（及 PATH 里的 `ffmpeg`，或设 `FFMPEG_BIN`）。
