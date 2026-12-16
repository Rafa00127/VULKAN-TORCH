# PP-OCRv6（PaddleOCR）· Python 移植

**🌏 Language / 语言:** **中文** · [English](paddleocr.en.md)

从零把 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 的 **PP-OCRv6_medium_det / _rec** 移植到 [vulkan-torch](../README.md)，
代码在 [`example/python/ocr_vt/`](../example/python/ocr_vt/)，既可以检测也能识别（默认只做识别）。

所有示例模型的概览：[example-models.md](example-models.md)。

```python
import sys
sys.path[:0] = ["<repo>", "<repo>/example/python"]   # vulkantorch，然后是 ocr_vt
from ocr_vt.ocr import Ocr

ocr = Ocr()
text = ocr.read_line(rgb)                 # 一行裁好的图 -> 文本（只识别）
text = ocr.read_line(rgb, det=True)       # 一块区域      -> det+rec -> 文本
```

输入是裁好的单行（或一块区域），输出文本。整页怎么切行是调用方的事。

### 一些测试结果（RX 7900 XTX & 9950X）

两个输入：

**A** —— 一整页中文（约 2000 字，已切好行）；

**B** —— 一张聊天截图。

基准：本机 CPU 上的 PaddleOCR（paddlex，同一套权重），以及同一批模型的
**PyTorch（ROCm）**构建——大致是这张卡的速度上限。

`rec` 识别一行裁好的图；

`det+rec` 先检测框、再逐行识别。

`match vk/pt` 是每个 GPU 结果与 CPU 基准的吻合度（1 − CER）——三者跑的是同一套权重，
所以不是真值准确率。

| 输入 | 模式 | vulkan-torch（新输入尺寸） | vulkan-torch（缓存命中） | PyTorch (ROCm) | CPU | match vk/pt |
|---|---|---|---|---|---|---|
| A | rec | **1.13 s** | **1.06 s** | 1.05 s | 17.5 s | **99.95 / 100 %** |
| A | det+rec | **2.71 s** | **2.62 s** | 2.65 s | 39.9 s | **98.9 / 99.0 %** |
| B | det+rec | **0.12 s** | **0.076 s** | 0.12 s | 0.85 s | **100 / 100 %** |

A 是一页**已切好行**的图（125 行，逐行跑 rec 和 det+rec）；B 是聊天截图，整图 det+rec。

vulkan-torch 每换一个输入尺寸就要建一次计算图，比 eager 的 PyTorch 多付一点这个开销；
现在 A 已经基本追平（rec 1.13 vs 1.05 s，det+rec 2.71 vs 2.65 s）。固定形状的识别——视频字幕、
galgame 台词、任何裁剪尺寸会重复的场景——**更快**（B：0.076 s vs torch 0.12 s）。

**任何情况下都比 CPU 流水线快 7–15×**。大多数场景与“真 torch”同一档（新尺寸略慢 2–8%，
固定形状更快），换来的是 vulkan-torch 能在任何 Vulkan 卡上跑，**不需要 ROCm 或 CUDA**。

哪里不同也就是几个标点/引号字形，内容没差。

### 权重


两种方式都行：

- **预编译** —— HuggingFace 上的 [NeemaShioSe/paddleocr.gguf](https://huggingface.co/NeemaShioSe/paddleocr.gguf)
  （rec + det + dict）

- **本地转换** —— `python tools/convert/convert_ocr_to_gguf.py`

  （读 PaddleX 自己导出的 safetensors，在 `~/.paddlex/official_models/` 下；
  把 BatchNorm 折进卷积）。`--outtype f16` 把文件减半但**不推荐**——见下面的 f16 提醒。

**模型不必放在仓库里** —— 让库去指：

```python
ocr = Ocr(model_dir="D:/models/ppocrv6")          # 任何含标准文件名的目录
ocr = Ocr(rec_path="...", det_path="...", dict_path="...")   # 或逐个文件指定
```

或者用环境变量 `OCR_MODEL_DIR` / `OCR_PRECISION` / `OCR_REC_GGUF` / `OCR_DET_GGUF`
/ `OCR_DICT`。`OCR_PRECISION` **对 rec 和 det 同时生效**（默认 `f32`；
`f16` 时哪个模型没转 f16 就回退 f32）。只做 rec 只需要 rec 的 GGUF + 字典
（det 在第一次 `det=True` 时才懒加载）。

### 文件

```
ocr_vt/
  ocr.py        Ocr API（read_line）+ det/rec 预处理
  rec.py        LCNetV4 + EncoderWithLightSVTR + CTC head
  det.py        LCNetV4 + RepLKFPN neck + DB head
  backbone.py   共用的 PP-LCNetV4
  postproc.py   DB 框后处理 + CTC 解码
  weights.py    GGUF -> 设备张量
  nn.py         算子助手（conv+BN 折偏置、hardsigmoid、layer_norm、pool）
  cli.py        python example/python/ocr_vt/cli.py --line line.png
  screen_translator.py  PyQt6 屏幕划词翻译工具：框选屏幕文字 -> OCR ->（可选）LLM 翻译
```

### 屏幕划词翻译工具

[`screen_translator.py`](../example/python/ocr_vt/screen_translator.py) 是基于本小模型的一个小 PyQt6 桌面工具：
按快捷键（默认 `Ctrl+Alt+Shift+O`，可自定义）或点按钮，在屏幕上框选任意文字，它会识别框内内容
（默认只识别；勾「多行/整块」走 det+rec）——勾上「翻译」再用 OpenAI 兼容的 LLM 端点翻译
（base/model/key 都在 config 里）。竖排（漫画）文字自动处理（瘦高的框转 90°）。界面语言可切换
（中文/English）且会记住。

```bat
python example\python\ocr_vt\screen_translator.py
```

设置（快捷键、LLM 端点、界面语言……）存在 `data/ocr/screen_translator.json`（已 gitignore），
可在「设置」对话框里改。

### 说明

- **默认只做 rec** —— `det=True` 在一块区域上跑完整 det+rec，返回换行拼接的文本。
- **默认 F32** —— 更准，而且 f16 并不会更快。
- **CTC 在 GPU 上解码**
- **det 与 PaddleOCR 对齐。**
- **卷积走矩阵核心并做了两轮 kernel 优化**（2026-09 / 2026-12）：det 的 9×9 核从 11.5 ms 降到
  约 2.4 ms（~48 TFLOPS，同口径 torch 约 45）；1×1 pointwise 比 torch 快约 2×；3×3 大通道仍落后
  torch 约 20–28%。重测要注意口径：**权重先加载好**、**分行在计时之外**、而且 A/B 必须**交错**跑。
