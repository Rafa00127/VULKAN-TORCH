# 漫画翻译小工具 · vulkan-torch

**🌏 Language / 语言:** **中文** · [English](manga_translator.en.md)

一个离线/半离线的漫画单页翻译工具：**气泡分割 → 文字检测识别 → LLM 翻译 → 消字 → 排版**
整条链路，**所有视觉模型都跑在 [vulkan-torch](../README.md) 上**（Python + PyQt6 UI + PyInstaller 便携包）。
代码在 [`example/python/manga_vt/`](../example/python/manga_vt/)。

```
图片 ──► 气泡分割 (YOLO11n-seg) ─┐
     └─► 文字检测+识别 (PP-OCRv6-Manga) ─┴─► 分组/阅读顺序 ──► OpenAI 兼容 LLM 翻译
     ──► 消字 (纯色填充 / LaMa-Large 修复) ──► 排版 (Noto Sans CJK，横/竖排自适应) ──► 译图 PNG
```

## 用哪个

1. **便携包**：`tools/build_manga_translator.py` 生成 `dist/MangaTranslator/`（onedir）和
   `dist/MangaTranslator-portable-win64.zip`。解压后双击 `MangaTranslator.exe`，
   点“设置”填 OpenAI 兼容接口的 base / key / 模型即可（配置存在 exe 旁 `config.json`）。
   **也可以不改 `config.json`，用环境变量**（优先级：环境变量 > config.json；CLI 命令行参数 > 环境变量）：
   `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL`。`config.json` 保持空的 `api_key`/`model` 即可。
2. **源码直跑**（需要仓库里的 `vulkantorch` 扩展和 `model/manga/` 权重）：

```bash
# 先转换模型（只需一次；需要 onnx / gguf）
python tools/convert/convert_manga_ocr_to_gguf.py
python tools/convert/convert_manga_bubble_to_gguf.py
python tools/convert/convert_manga_lama_to_gguf.py

# UI
set PYTHONPATH=<repo>;<repo>/example/python
python example/python/manga_vt/app.py

# CLI（单页或多页；不加 API 时用 --fake-translate 只测排版）
python example/python/manga_vt/cli.py 漫画3.png -o out.png \
    --api-base https://api.openai.com/v1 --api-key $KEY --model gpt-4o-mini
python example/python/manga_vt/cli.py 漫画3.png -o layout_test.png --fake-translate
```

CLI 其它参数：`--glossary terms.json`（`{"原文": "译法"}`）、`--lang zh`、
`--json info.json`（导出区域/译文）、`--debug-dir dir`（保存消字后的底图）、`--no-typeset`。

## 模型与实现

| 环节 | 模型 | 来源 / 许可 | vulkan-torch 前向 |
|---|---|---|---|
| 文字检测+识别 | PP-OCRv6-Manga（det 0.43M + rec 5.3M） | `neavo/PP-OCRv6-Manga` · Apache-2.0 | [`ocr_vt/manga_ocr.py`](../example/python/ocr_vt/manga_ocr.py)（`MangaOcr`） |
| 气泡分割 | SegmentationBubble YOLO11n-seg（1 类 balloon，imgsz 1600） | `neavo/SegmentationBubble-ONNX-FP32` · **CC-BY-NC-4.0**（仅非商用） | [`manga_vt/bubble_seg.py`](../example/python/manga_vt/bubble_seg.py) |
| 消字 | LaMa-Large（FFCResNet，18 个 FFC block，2D FFT 用矩阵乘） | `neavo/LaMa-Large-ONNX-FP32`（MIT，源自 dreMaz/AnimeMangaInpainting） | [`manga_vt/lama_inpaint.py`](../example/python/manga_vt/lama_inpaint.py) |
| 翻译 | 任意 OpenAI 兼容 `/chat/completions` | 用户自填 | [`manga_vt/translate.py`](../example/python/manga_vt/translate.py) |
| 排版 | Pillow + Noto Sans CJK SC | SIL OFL 1.1（随包 `assets/fonts/` + LICENSE.txt） | [`manga_vt/typeset.py`](../example/python/manga_vt/typeset.py) |

要点：

- **气泡分割**：与 ONNX Runtime 逐实例对比，4 张测试漫画框 100% 一致，掩码 IoU 0.999–1.000。
  1600×1152 输入热跑 36–44 ms（ORT CPU 约 105 ms）。
- **LaMa 消字**：ONNX 里的 FFT 是 `sin/cos` 矩阵乘，这里按同一套公式用 DFT 矩阵在 GPU 上做
  2D rfft/irfft（`C_h/S_h/C_w/S_w` 与逆变换权重 `d=2/1`），与 ORT 对比掩码内平均误差 ~3e-4
  （f16 累积噪声，最大 0.005–0.08 只在极少数边缘像素），**512×512 热跑 46 ms、1024×1024 158 ms**
  （ORT CPU 526 ms）；固定输入尺寸静态图，按 128 桶复用。
- **消字策略**：气泡内底色为纯色（覆盖率 ≥0.72）直接取中值色填充（大多数对白气泡，零纹理）；
  复杂底/压在画面上才送 LaMa；无框文字在擦除区外侧环带测底色，纯色就填色否则 LaMa。
- **排版**：气泡内取“离掩码边界最远点”为中心的最大内接矩形，字号从大到小扫描、中文禁则
  （标点不出现在行/列首的“追出”规则）、竖排从右到左、`ー—～…` 自动旋转，文字颜色按背景亮度选
  黑/白。
- **许可**：代码随本仓库 MIT；模型权重不随仓库分发（`model/manga/` 自行转换）。
  PP-OCRv6-Manga 为 Apache-2.0；LaMa 为 MIT；气泡分割模型 HF metadata 为 CC-BY-NC-4.0
  （上游 README 正文却写 Apache-2.0，且基座 `yolo11n-seg` 来自 Ultralytics），按非商用/自用处理，
  商用请向原作者确认或换模型。PyInstaller 分发包内含 PyQt6（GPL-3.0 或 Riverbank 商业授权）；
  字体 Noto Sans CJK SC 为 SIL OFL 1.1（随附 `LICENSE.txt`）。
- **速度**（RX 7900 XTX，含 CPU 后处理，不含 LLM 网络时间）：漫画1（27 行/11 气泡）~1.0 s、
  漫画2（65 行/26 区，密集设定页）~1.6 s、漫画3（22 行/13 气泡）~0.4 s、漫画4（11 行手写）~0.6 s；
  模型首次加载 ~0.4 s，之后常驻。

## 已知限制（MVP）

- 只在 4 张测试漫画 + 少量截图上看过；气泡模型偶把**白色圆滚滚的小动物**当气泡（其内部
  假文字靠置信度/单行低分规则过滤了一部分），草地笔画等无框误检可能仍会被翻（UI 里可勾“跳过”）。
- 漫画4那种**整页全是手写/描边标注**的图：无框文字会被邻近聚类合并成大块，译文会覆盖整块区域
  （适合作为段落翻译，不适合精确定位）。
- 输出先只有**单页扁平译图 PNG**；不做双语对照、批量 UI（CLI 可多图）、透明底/多格式/术语自动提取。
- LLM 翻译只用本地 mock 服务器验证过协议/重试/缓存，真实效果取决于所配模型。

## 目录

```
tools/convert/convert_manga_{ocr,bubble,lama}_to_gguf.py   ONNX -> GGUF 转换器
example/python/ocr_vt/manga_{ocr,det,rec}.py              PP-OCRv6-Manga 移植（复用 ocr_vt 其它模块）
example/python/manga_vt/bubble_seg.py                     气泡分割
example/python/manga_vt/lama_inpaint.py                   LaMa 消字
example/python/manga_vt/typeset.py                        排版
example/python/manga_vt/translate.py                      OpenAI 兼容翻译
example/python/manga_vt/pipeline.py                       全流程
example/python/manga_vt/cli.py / app.py                   CLI / PyQt6 UI
example/python/manga_vt/assets/fonts/                     Noto Sans CJK SC + LICENSE
tools/build_manga_translator.py                           PyInstaller 打包
```

模型的权重文件放在 `model/manga/`（gitignored），用上面的 `tools/convert/` 从 ONNX 重新生成。
