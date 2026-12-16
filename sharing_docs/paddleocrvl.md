# PaddleOCR-VL 1.8 · Python 移植

**🌏 Language / 语言:** **中文** · [English](paddleocrvl.en.md)

把 [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) 移植到 [vulkan-torch](../README.md)：
0.9B 的视觉语言模型（ERNIE-4.5-0.3B + 改过的 SigLIP 视觉塔），喂图 + 任务前缀，直接出文本
（整页 OCR、表格、公式、图表、印章、定位）。1.8 的**识别 VLM 架构与 1.5/1.6 逐字节同构、只更新了权重**
（上游新增的版面阶段 PP-DocLayoutV4 不在本移植范围内）；代码在 [`example/python/paddleocrvl_vt/`](../example/python/paddleocrvl_vt/)。

和 [PP-OCRv6](paddleocr.md) 不一样。所有示例模型：[example-models.md](example-models.md)。

```bash
python example/python/paddleocrvl_vt/cli.py page.png -t ocr
python example/python/paddleocrvl_vt/cli.py page.png -t spotting     # 文字 + 框
```

```python
import sys
sys.path[:0] = ["<repo>", "<repo>/example/python"]   # vulkantorch，然后是 paddleocrvl_vt
from paddleocrvl_vt import PaddleOCRVL

vl = PaddleOCRVL("PaddleOCR-VL-1.8-GGUF.gguf", "PaddleOCR-VL-1.8-GGUF-mmproj.gguf")
text, n_prompt, n_gen = vl.generate_image("page.png", prompt="OCR:")
```

任务是**字面前缀**：`OCR:` / `Table Recognition:` / `Formula Recognition:` / `Chart Recognition:`
/ `Seal Recognition:` / `Spotting:`（`cli.py -t ocr` 是简写，`-p` 收任意前缀）。只做贪心采样。

### Spotting（文字 + 框）

`Spotting:` 任务每行文字后会输出 8 个 `<|LOC_n|>` 控制 token（四角 `(x1,y1)(x2,y1)(x2,y2)(x1,y2)`，
归一化到 0..1000）。`spotting()` 把它们解析成文字行和框，并把框还原到**原图**像素：

```python
items, n_prompt, n_gen = vl.spotting("page.png")   # 路径 / PIL.Image / uint8 HWC ndarray 都行
# [{"text": "世界", "quad_norm": [...8 个数], "box_norm": [x1,y1,x2,y2], "box": [x1,y1,x2,y2]}, ...]
```

预处理按官方 recipe：两边都 <1500 px 先 2× LANCZOS 放大，像素预算 `2048*28*28`（1.6 MP）；
`box` 已扣掉 smart-resize 居中的 pad 并缩回原图坐标（`preproc.norm_box_to_source`）。
CLI：`python example/python/paddleocrvl_vt/cli.py page.png -t spotting` 每行打印 `文字\t[x1,y1,x2,y2]`。

### 测试结果（RX 7900 XTX）

- 输出与**同一张卡、同一个后端**（llama.cpp + ggml-vulkan）的 llama-server **逐字一致**（1.6 权重时期
  验证：同图同 prompt，`prompt_n` 都是 937）。识别 VLM 1.8 与 1.5/1.6 同架构，同一份代码直接跑 1.8
  权重：那张 1842×388 聊天截图 `prompt_n` 937、生成 108 tok（1.6 是 109 tok，文本只差标点）。
- Spotting（1.8，`视觉测试案例/漫画3.png`，2027 prompt tok）：出 12 行文字+框，2.6 s。
- 速度不列了：两边 dtype 不同（我们默认 F16，官方 GGUF 是 BF16），这么比没有控制变量。F16 相对 BF16
  的收益是同一个实现内部的对比，见下面「注意」里那条。

### 权重

从 **[PaddlePaddle/PaddleOCR-VL-1.8-GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/tree/main)**
下载**两个**文件（BF16）：

- **`PaddleOCR-VL-1.8-GGUF.gguf`**（约 0.94 GB）—— ERNIE-4.5-0.3B + 词表
- **`PaddleOCR-VL-1.8-GGUF-mmproj.gguf`**（约 0.88 GB）—— SigLIP 视觉塔 + 投影头

默认找 `<repo>/model/paddleocrvl/`。1.6 的两个权重也能直接跑（识别 VLM 架构相同），用
`--model/--mmproj` 指过去即可。指到别处：

```bash
python example/python/paddleocrvl_vt/cli.py page.png --model D:/m/vl.gguf --mmproj D:/m/vl-mm.gguf
set PADDLEOCRVL_MODEL_DIR=D:/models/paddleocrvl     # 目录里有那俩文件名即可
```

依赖只有 **numpy + Pillow**（词表在 GGUF 里，SPM 分词在 [`tokenizer.py`](../example/python/paddleocrvl_vt/tokenizer.py)
里自己实现了，不需要 sentencepiece）。

### 文件

```
paddleocrvl_vt/
  vl.py         PaddleOCRVL：编排 + 贪心解码 + KV cache + spotting 解析
  vision.py     SigLIP ViT（27 层）+ 2x2 patch merge + 投影头
  llm.py        ERNIE-4.5-0.3B（18 层，M-RoPE，无 bias，lm_head 绑定）
  preproc.py    smart-resize 对齐 28、归一化、位置嵌入插值、spotting 预处理/坐标还原
  tokenizer.py  SPM 分词（decode(keep_special=True) 保留控制 token）
  gguf_meta.py  读 GGUF 头部 KV
  cli.py        python example/python/paddleocrvl_vt/cli.py page.png -t ocr|spotting
  screen_translator.py  PyQt6 划词工具：框选屏幕文字 -> 识别 ->（可选）LLM 翻译
```

### 屏幕划词工具

```bash
python example/python/paddleocrvl_vt/screen_translator.py
```

框选屏幕任意文字 → 按当前「任务」前缀识别 →（可选）LLM 翻译，结果可显示成置顶悬浮字幕
（鼠标穿透）。快捷键/任务/模型目录/LLM 端点都在设置里，存在
`%APPDATA%/screen-translator-vl/config.json`。界面外壳和 [PP-OCRv6 那个](paddleocr.md)共用
（[`example/python/screen_translator_core/`](../example/python/screen_translator_core/)）。需要 PyQt6。

### 注意

- **把权重转成 F16 快约 19%**（视觉塔 −28%，输出逐字不变）：`python tools/convert/retype_gguf_f16.py
  in.gguf out.gguf`——BF16→F16 是字节级重解释，偏移不变，~881 MB 的 mmproj 只要几秒。
- **整页直喂会退化**（llama-server 同样退化成重复字符）。建议切长条、单块 ≲5000 图像 token；
  整页 4000+ token 时 1.6/1.8 都会漂。怎么切是调用方的事。
- 图像上限写在 **mmproj 里**（`clip.vision.image_max_pixels`，官方约 1.0 MPx），超了**静默缩小**；
  漫画这类大图要么先缩/切，要么把这个字段改大（1.6/1.8 实测 4 MP 最合适）。
