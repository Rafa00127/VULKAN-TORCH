# Manga Translator · vulkan-torch

**🌏 Language / 语言:** [中文](manga_translator.md) · **English**

A small single-page manga translation tool: **bubble segmentation → text detection/recognition →
LLM translation → erase → typeset**, with **every vision model running on
[vulkan-torch](../README.md)** (Python + PyQt6 UI + PyInstaller portable build).
Code: [`example/python/manga_vt/`](../example/python/manga_vt/).

```
image ──► bubble segmentation (YOLO11n-seg) ─┐
      └─► text det+rec (PP-OCRv6-Manga) ─────┴─► group / reading order ──► OpenAI-compatible LLM
      ──► erase (solid fill / LaMa-Large inpaint) ──► typeset (Noto Sans CJK, H/V auto) ──► PNG
```

## How to run

1. **Portable build**: `python tools/build_manga_translator.py` produces `dist/MangaTranslator/`
   (onedir) and `dist/MangaTranslator-portable-win64.zip`. Unzip and run `MangaTranslator.exe`;
   open “设置” (Settings) and fill in the OpenAI-compatible base URL / key / model
   (stored in `config.json` next to the exe). You can instead leave `config.json` blank and
   use environment variables `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`
   (precedence: env vars > config.json; CLI arguments > env vars).
2. **From source** (needs the built `vulkantorch` extension and weights in `model/manga/`):

```bash
python tools/convert/convert_manga_ocr_to_gguf.py
python tools/convert/convert_manga_bubble_to_gguf.py
python tools/convert/convert_manga_lama_to_gguf.py

set PYTHONPATH=<repo>;<repo>/example/python
python example/python/manga_vt/app.py

# CLI (one or several pages; --fake-translate lays the source text out, no API needed)
python example/python/manga_vt/cli.py page.png -o out.png \
    --api-base https://api.openai.com/v1 --api-key $KEY --model gpt-4o-mini
python example/python/manga_vt/cli.py page.png -o layout.png --fake-translate
```

Other CLI flags: `--glossary terms.json` (`{"source": "translation"}`), `--lang zh`,
`--json info.json` (regions/translations dump), `--debug-dir dir` (saves the erased plate),
`--no-typeset`.

## Models

| Stage | Model | Source / license | Port |
|---|---|---|---|
| Text det+rec | PP-OCRv6-Manga (det 0.43M + rec 5.3M) | `neavo/PP-OCRv6-Manga`, Apache-2.0 | [`ocr_vt/manga_ocr.py`](../example/python/ocr_vt/manga_ocr.py) |
| Bubble seg | SegmentationBubble YOLO11n-seg (1 class, imgsz 1600) | `neavo/SegmentationBubble-ONNX-FP32`, **CC-BY-NC-4.0** (non-commercial) | [`manga_vt/bubble_seg.py`](../example/python/manga_vt/bubble_seg.py) |
| Erase | LaMa-Large FFCResNet (18 FFC blocks, 2D FFT as matmuls) | `neavo/LaMa-Large-ONNX-FP32` (MIT, from dreMaz/AnimeMangaInpainting) | [`manga_vt/lama_inpaint.py`](../example/python/manga_vt/lama_inpaint.py) |
| Translate | any OpenAI-compatible `/chat/completions` | user config | [`manga_vt/translate.py`](../example/python/manga_vt/translate.py) |
| Typeset | Pillow + Noto Sans CJK SC | SIL OFL 1.1 (bundled + LICENSE.txt) | [`manga_vt/typeset.py`](../example/python/manga_vt/typeset.py) |

Notes:

- **Bubble segmentation** matches ONNX Runtime on the 4 test pages (same instances, mask IoU
  0.999–1.000); warm 36–44 ms at 1600×1152 (ORT CPU ~105 ms).
- **LaMa**: the ONNX export implements the Fourier unit with sin/cos matmuls; the port builds the
  same DFT matrices per spatial size and runs the 2D rfft/irfft with GPU matmuls. Mean error in
  the mask ~3e-4 vs ORT (f16 accumulation noise; rare edge pixels up to a few percent).
  512×512 warm 46 ms, 1024×1024 158 ms (ORT CPU 526 ms), static graphs bucketed at 128 px.
- **Erase**: flat-colour bubbles are filled with their sampled median colour (most speech
  bubbles, perfectly clean); complex backgrounds / text over artwork go through LaMa. Unframed
  text samples a band just outside the mask: solid fill if uniform, LaMa otherwise.
- **Typeset**: inside a bubble the text rect is the largest rect centred on the deepest interior
  point that stays inside the mask; font size scanned from large to small with CJK kinsoku
  (punctuation push-out), vertical columns right-to-left, `ー—～…` rotated, text colour picked by
  background luminance.
- **Licenses**: the code follows the repository's MIT license; model weights are not shipped
  (convert them into `model/manga/` yourself). PP-OCRv6-Manga is Apache-2.0; LaMa is MIT; the
  bubble model's HF metadata is CC-BY-NC-4.0 (its upstream README body says Apache-2.0 instead,
  and the base is Ultralytics `yolo11n-seg`) — treat it as non-commercial/personal use and ask
  the authors before commercial use. The PyInstaller build bundles PyQt6 (GPL-3.0 or a Riverbank
  commercial license); the bundled Noto Sans CJK SC font is SIL OFL 1.1 (see `LICENSE.txt`).
- **Speed** (RX 7900 XTX, excluding LLM network time): 27 lines/11 bubbles ~1.0 s,
  65 lines/26 regions ~1.6 s, 22 lines/13 bubbles ~0.4 s, 11 handwritten lines ~0.6 s;
  model load ~0.4 s once.

## Known limits (MVP)

- Tuned/checked on 4 test manga pages; the bubble model sometimes mistakes round white mascots
  for bubbles (partially filtered by recognition confidence / single-dubious-line rules), and
  unframed false positives (e.g. grass strokes) may still be translated — untick “跳过” in the UI.
- All-handwritten annotation pages get merged into a few large unframed blocks (paragraph-style
  translation over the artwork, not precise per-snippet placement).
- Output is a flat translated PNG per page; no bilingual output, no batch UI (CLI supports
  multiple files), no transparency/multi-format/glossary extraction.
- The LLM client was verified against a local mock server (JSON parsing, retry, fallback, cache);
  actual translation quality depends on the configured model.
