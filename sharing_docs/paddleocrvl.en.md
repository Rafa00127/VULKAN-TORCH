# PaddleOCR-VL 1.8 · Python Port

**🌏 Language / 语言:** [中文](paddleocrvl.md) · **English**

A port of [PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL) to
[vulkan-torch](../README.en.md): a 0.9B vision-language model (ERNIE-4.5-0.3B plus a modified SigLIP
tower) that takes an image plus a task prefix and emits text directly (whole-page OCR, tables,
formulas, charts, seals, spotting). The 1.8 **recognition VLM is byte-identical in architecture to
1.5/1.6 — only the weights changed** (upstream's new PP-DocLayoutV4 layout stage is out of scope
here). Code in [`example/python/paddleocrvl_vt/`](../example/python/paddleocrvl_vt/).

Different from [PP-OCRv6](paddleocr.en.md). All ported models:
[example-models.en.md](example-models.en.md).

```bash
python example/python/paddleocrvl_vt/cli.py page.png -t ocr
python example/python/paddleocrvl_vt/cli.py page.png -t spotting     # text + boxes
```

```python
import sys
sys.path[:0] = ["<repo>", "<repo>/example/python"]   # vulkantorch, then paddleocrvl_vt
from paddleocrvl_vt import PaddleOCRVL

vl = PaddleOCRVL("PaddleOCR-VL-1.8-GGUF.gguf", "PaddleOCR-VL-1.8-GGUF-mmproj.gguf")
text, n_prompt, n_gen = vl.generate_image("page.png", prompt="OCR:")
```

Tasks are **literal prefixes**: `OCR:` / `Table Recognition:` / `Formula Recognition:` /
`Chart Recognition:` / `Seal Recognition:` / `Spotting:` (`cli.py -t ocr` is the short form, `-p`
takes any prefix). Greedy sampling only.

### Spotting (text + boxes)

After each text line the `Spotting:` task emits eight `<|LOC_n|>` control tokens — the four corners
`(x1,y1)(x2,y1)(x2,y2)(x1,y2)` normalized to 0..1000. `spotting()` parses them into text lines and
boxes, mapped back to **original-image** pixels:

```python
items, n_prompt, n_gen = vl.spotting("page.png")   # path / PIL.Image / uint8 HWC ndarray
# [{"text": "世界", "quad_norm": [...8], "box_norm": [x1,y1,x2,y2], "box": [x1,y1,x2,y2]}, ...]
```

Preprocessing follows the official recipe: both sides <1500 px are upscaled 2x (LANCZOS), pixel
budget `2048*28*28` (1.6 MP); `box` undoes the smart-resize centering pad and the upscale
(`preproc.norm_box_to_source`). CLI: `python example/python/paddleocrvl_vt/cli.py page.png -t spotting`
prints `text\t[x1,y1,x2,y2]` per line.

### Some Test Results (RX 7900 XTX)

- Output is **byte-identical** to a llama-server on **the same card and the same backend**
  (llama.cpp + ggml-vulkan) — verified on the 1.6 weights (same image, same prompt, `prompt_n` 937
  on both sides). The 1.8 recognition VLM shares the same architecture, and the same code runs the
  1.8 weights directly: that 1842x388 chat screenshot gives `prompt_n` 937 and 108 generated tokens
  (1.6: 109 tokens, text differs only in punctuation).
- Spotting (1.8, `视觉测试案例/漫画3.png`, 2027 prompt tokens): 12 text lines with boxes in 2.6 s.
- No speed table: the two sides run different dtypes (ours defaults to F16, the official GGUF is
  BF16), so it would not be a controlled comparison. The F16-vs-BF16 gain is an A/B inside one
  implementation — it is in the Notes below.

### Weights

Download **both** files (BF16) from
**[PaddlePaddle/PaddleOCR-VL-1.8-GGUF](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/tree/main)**:

- **`PaddleOCR-VL-1.8-GGUF.gguf`** (~0.94 GB) — ERNIE-4.5-0.3B plus the vocabulary
- **`PaddleOCR-VL-1.8-GGUF-mmproj.gguf`** (~0.88 GB) — the SigLIP tower and projector

The default directory is `<repo>/model/paddleocrvl/`. The 1.6 weights also run unchanged (same
recognition architecture), just point `--model/--mmproj` at them. To point elsewhere:

```bash
python example/python/paddleocrvl_vt/cli.py page.png --model D:/m/vl.gguf --mmproj D:/m/vl-mm.gguf
set PADDLEOCRVL_MODEL_DIR=D:/models/paddleocrvl     # a dir holding those two filenames
```

Dependencies are just **numpy + Pillow** (the vocabulary ships in the GGUF and the SPM merge is
implemented in [`tokenizer.py`](../example/python/paddleocrvl_vt/tokenizer.py); no sentencepiece).

### Files

```
paddleocrvl_vt/
  vl.py         PaddleOCRVL: orchestration + greedy decode + KV cache + spotting parser
  vision.py     SigLIP ViT (27 layers) + 2x2 patch merge + projector
  llm.py        ERNIE-4.5-0.3B (18 layers, M-RoPE, no biases, tied lm_head)
  preproc.py    smart-resize to a multiple of 28, normalize, pos-embed resize, spotting prep/box mapping
  tokenizer.py  SPM tokenizer (decode(keep_special=True) keeps control tokens)
  gguf_meta.py  GGUF header KV reader
  cli.py        python example/python/paddleocrvl_vt/cli.py page.png -t ocr|spotting
  screen_translator.py  PyQt6 screen tool: select text -> read it -> (optional) LLM translation
```

### Screen translator

```bash
python example/python/paddleocrvl_vt/screen_translator.py
```

Draw a box over any on-screen text -> read it with the current task prefix -> (optionally) LLM
translate it; the result can be shown as a pinned subtitle (click-through). Hotkey, task, model
dir and LLM endpoint all live in Settings, stored at `%APPDATA%/screen-translator-vl/config.json`.
The UI shell is shared with [PP-OCRv6's tool](paddleocr.en.md)
([`example/python/screen_translator_core/`](../example/python/screen_translator_core/)). Needs PyQt6.

### Notes

- **Retyping the weights to F16 is ~19% faster** (vision tower -28%, output byte-identical):
  `python tools/convert/retype_gguf_f16.py in.gguf out.gguf` — a byte-level BF16->F16 rewrite that
  leaves offsets alone, a few seconds for the ~881 MB mmproj.
- **Feeding a whole page degenerates** (llama-server degenerates into repeated characters on the
  same input). Cut the page into strips, roughly **<=5000 image tokens** per block; a whole page at
  4000+ tokens drifts on both 1.6 and 1.8. Cutting is the caller's job.
- The image cap ships **inside the mmproj** (`clip.vision.image_max_pixels`, ~1.0 MPx stock);
  anything larger is **silently downscaled**. For large images (manga pages etc.) downscale / cut
  first, or raise that field (4 MP worked best in 1.6/1.8 tests).
