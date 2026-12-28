"""Tiled Manga Translation / Editing: Route 1 (Full Qwen-Image 2.1 + PaddleOCR-VL
Auto-Verify/Retry) and Route 2 (Hybrid: manga_vt Vector Typeset + Qwen-Image 2.1).

Uses models already ported to VulkanTorch:
  - `paddleocrvl_vt.vl.PaddleOCRVL`: high-recall text spotting (catches tiny 2-char
    vertical SFX like `ジー`, `腕`) AND fast ~150ms Chinese OCR verification for auto-retry.
  - `manga_vt`: solid-background detection, optional fallback OCR/LaMa, and crisp
    `NotoSansCJKsc-Regular.otf` vector typesetting for plain printed boxes.
  - `qwen_image21_vt`: local 512px FBCache/exact image editing for stylized/SFX/artistic
    or full-page uniform-style rendering.
"""

from dataclasses import dataclass, field
import gc
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_NON_ASCII_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
_CLEAN_CJK_RE = re.compile(r"[^\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9]")


def has_cjk_or_kana(text: str) -> bool:
    return bool(_NON_ASCII_RE.search(text or ""))


def _clean_for_eval(text: str) -> str:
    return _CLEAN_CJK_RE.sub("", text or "")


def _best_substring_acc(haystack: str, needle: str) -> float:
    """Order-independent best fuzzy substring match accuracy in [0, 1] for `needle` inside `haystack`.

    Ignores unrelated neighboring context text that happens to fall inside a tile's crop padding,
    and ignores reading-order permutations between separate vertical columns in the same tile.
    """
    h = _clean_for_eval(haystack)
    n = _clean_for_eval(needle)
    if not n:
        return 1.0
    if not h:
        return 0.0
    if n in h:
        return 1.0
    # Semi-global (free start & end gaps in haystack) Levenshtein distance
    m, k = len(h), len(n)
    prev = [0] * (m + 1)  # free start anywhere in haystack
    for i in range(1, k + 1):
        cur = [i] + [0] * m
        ni = n[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ni == h[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    best_dist = min(prev)  # free end anywhere in haystack
    return max(0.0, 1.0 - best_dist / float(k))


def verify_blocks_acc(ocr_txt: str, expected_blocks: List[str]) -> float:
    """Weighted average fuzzy substring accuracy across all expected text blocks in a tile."""
    total_chars = 0
    weighted = 0.0
    for eb in expected_blocks:
        c = _clean_for_eval(eb)
        if not c:
            continue
        acc = _best_substring_acc(ocr_txt, c)
        weighted += acc * len(c)
        total_chars += len(c)
    return (weighted / total_chars) if total_chars > 0 else 1.0


@dataclass
class TextBlock:
    id: int
    box: Tuple[int, int, int, int]                  # (x0, y0, x1, y1)
    line_boxes: List[Tuple[int, int, int, int]]     # individual line boxes
    lines_src: List[str]                            # original Japanese lines
    vertical: bool = False
    is_plain_printed: bool = False                  # Route 2 routing decision
    bg_color: Tuple[int, int, int] = (255, 255, 255)
    fg_color: Tuple[int, int, int] = (20, 20, 20)
    dst_lines: List[str] = field(default_factory=list)


@dataclass
class TextTile:
    id: int
    crop_box: Tuple[int, int, int, int]             # (x0, y0, x1, y1)
    region_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    blocks: List[TextBlock] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    prompt: str = ""
    expected_zh: str = ""
    tile_resolution: int = 512


def _ensure_py_root():
    py_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if py_root not in sys.path:
        sys.path.insert(0, py_root)


def load_paddleocr_vl():
    """Load local PaddleOCR-VL-1.8 GGUF on VulkanTorch (~1 GB VRAM)."""
    _ensure_py_root()
    from paddleocrvl_vt.vl import PaddleOCRVL
    from paddleocrvl_vt import _paths as pvl_paths
    return PaddleOCRVL(pvl_paths.DEFAULT_GGUF, pvl_paths.DEFAULT_MMPROJ)


def _has_panel_border_between(gray: np.ndarray, a: Tuple[int, int, int, int],
                              b: Tuple[int, int, int, int]) -> bool:
    """Return True if a crisp dark horizontal or vertical panel divider separates boxes a and b."""
    H, W = gray.shape
    # Check horizontal divider between vertical gap of a and b
    top, bot = (a, b) if a[3] <= b[1] else (b, a)
    if top[3] <= bot[1]:
        y0 = max(0, top[3] + 1)
        y1 = min(H, bot[1])
        x0 = max(0, min(a[0], b[0]))
        x1 = min(W, max(a[2], b[2]))
        if y1 > y0 and x1 - x0 >= 40:
            strip = gray[y0:y1, x0:x1]
            # A panel border row has dark pixels spanning >= 70% of the shared horizontal span
            row_dark_frac = (strip < 90).mean(axis=1)
            if float(row_dark_frac.max()) >= 0.70:
                return True

    # Check vertical divider between horizontal gap of a and b
    left, right = (a, b) if a[2] <= b[0] else (b, a)
    if left[2] <= right[0]:
        x0 = max(0, left[2] + 1)
        x1 = min(W, right[0])
        y0 = max(0, min(a[1], b[1]))
        y1 = min(H, max(a[3], b[3]))
        if x1 > x0 and y1 - y0 >= 40:
            strip = gray[y0:y1, x0:x1]
            col_dark_frac = (strip < 90).mean(axis=0)
            if float(col_dark_frac.max()) >= 0.70:
                return True
    return False


def _union_box(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _box_gap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    dx = max(0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _classify_plain_block(rgb: np.ndarray, blk: TextBlock) -> None:
    """Classify whether a text block is plain printed text (horizontal or vertical) on a uniform
    solid background (suitable for crisp vector typesetting in Route 2) vs stylized/SFX/
    artwork-overlapping text."""
    H, W, _ = rgb.shape
    x0, y0, x1, y1 = blk.box
    # Sample a tight 4px ring outside the block box (tight enough not to touch panel frame lines)
    ox0, oy0 = max(0, x0 - 4), max(0, y0 - 4)
    ox1, oy1 = min(W, x1 + 4), min(H, y1 + 4)
    patch = rgb[oy0:oy1, ox0:ox1]
    if patch.size == 0:
        return

    # Estimate dominant background color from bright/border pixels (median of top 50% brightest pixels)
    lum = patch.mean(axis=2)
    bright = patch[lum >= np.percentile(lum, 60)]
    bg = np.median(bright, axis=0)
    dist_bg = np.linalg.norm(patch.astype(np.float32) - bg.astype(np.float32), axis=2)

    # Check border ring uniformity (does artwork/lineart touch the text?)
    mask_ring = np.ones(patch.shape[:2], dtype=bool)
    iy0, iy1 = max(0, y0 - oy0), min(patch.shape[0], y1 - oy0)
    ix0, ix1 = max(0, x0 - ox0), min(patch.shape[1], x1 - ox0)
    mask_ring[iy0:iy1, ix0:ix1] = False
    ring_dists = dist_bg[mask_ring] if mask_ring.any() else dist_bg.ravel()
    ring_solid = float((ring_dists < 28.0).mean())

    # Estimate ink color from darkest pixels inside the text box
    inner = rgb[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    inner_lum = inner.mean(axis=2)
    dark = inner[inner_lum <= np.percentile(inner_lum, 10)]
    fg = np.median(dark, axis=0) if dark.size > 0 else np.array([20, 20, 20])

    # Glyph size check: huge stylized banner titles (> 58 px) go to Qwen-Image 2.1.
    # Horizontal blocks measure line height; vertical blocks' line_boxes are whole columns
    # (140-273 px tall on a typical page), so measure the column width instead.
    if blk.vertical:
        glyph = x1 - x0
    else:
        glyph = max((lb[3] - lb[1]) for lb in blk.line_boxes) if blk.line_boxes else (y1 - y0)

    blk.bg_color = (int(round(bg[0])), int(round(bg[1])), int(round(bg[2])))
    blk.fg_color = (int(round(fg[0])), int(round(fg[1])), int(round(fg[2])))
    blk.is_plain_printed = (
        (ring_solid >= 0.80)
        and (glyph <= 58)
        and (float(bg.mean()) >= 210.0)
        and (float(fg.mean()) <= 110.0)
    )


def detect_blocks_spotting(pil_img: Image.Image, vl=None) -> List[TextBlock]:
    """Detect all non-ASCII text lines via PaddleOCR-VL spotting and group into border-respecting TextBlocks."""
    own_vl = vl is None
    if own_vl:
        vl = load_paddleocr_vl()

    items, _, _ = vl.spotting(pil_img)
    if own_vl:
        del vl
        gc.collect()

    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape

    raw_lines = []
    for it in items:
        txt = (it.get("text") or "").strip()
        box = it.get("box")
        if not txt or not box or not has_cjk_or_kana(txt):
            continue
        x0 = max(0, min(W - 1, int(round(box[0]))))
        y0 = max(0, min(H - 1, int(round(box[1]))))
        x1 = max(x0 + 1, min(W, int(round(box[2]))))
        y1 = max(y0 + 1, min(H, int(round(box[3]))))
        bw, bh = x1 - x0, y1 - y0
        vert = (bh > bw * 1.35) and (len(txt) >= 2)
        raw_lines.append({"box": (x0, y0, x1, y1), "text": txt, "vertical": vert})

    # Group adjacent horizontal lines into paragraphs (never crossing dark panel borders,
    # never merging large title lines with small body lines, never merging vertical SFX with horizontal text).
    groups = [
        {"box": ln["box"], "line_boxes": [ln["box"]], "lines_src": [ln["text"]], "vertical": ln["vertical"]}
        for ln in raw_lines
    ]

    while True:
        merged = False
        n = len(groups)
        for i in range(n):
            if groups[i]["vertical"]:
                continue
            for j in range(i + 1, n):
                if groups[j]["vertical"]:
                    continue
                a, b = groups[i]["box"], groups[j]["box"]
                lh_a = min(lb[3] - lb[1] for lb in groups[i]["line_boxes"])
                lh_b = min(lb[3] - lb[1] for lb in groups[j]["line_boxes"])
                # Don't merge big bold titles with small body lines
                if max(lh_a, lh_b) > 1.75 * min(lh_a, lh_b):
                    continue
                # Must overlap horizontally and be vertically close (<= 0.9 * line_height)
                x_ov = min(a[2], b[2]) - max(a[0], b[0])
                if x_ov < 0.25 * min(a[2] - a[0], b[2] - b[0]):
                    continue
                y_gap = max(0, max(a[1] - b[3], b[1] - a[3]))
                if y_gap > max(18, 0.9 * max(lh_a, lh_b)):
                    continue
                if _has_panel_border_between(gray, a, b):
                    continue
                groups[i]["box"] = _union_box(a, b)
                groups[i]["line_boxes"].extend(groups[j]["line_boxes"])
                groups[i]["lines_src"].extend(groups[j]["lines_src"])
                groups.pop(j)
                merged = True
                break
            if merged:
                break
        if not merged:
            break

    # Sort lines top-to-bottom within each horizontal block
    blocks: List[TextBlock] = []
    groups.sort(key=lambda g: (g["box"][1] // 160, g["box"][0]))
    for idx, g in enumerate(groups):
        if not g["vertical"]:
            order = sorted(range(len(g["line_boxes"])), key=lambda k: (g["line_boxes"][k][1], g["line_boxes"][k][0]))
            g["line_boxes"] = [g["line_boxes"][k] for k in order]
            g["lines_src"] = [g["lines_src"][k] for k in order]
        blk = TextBlock(
            id=idx,
            box=g["box"],
            line_boxes=g["line_boxes"],
            lines_src=g["lines_src"],
            vertical=g["vertical"],
        )
        _classify_plain_block(rgb, blk)
        blocks.append(blk)
    return blocks


def cluster_blocks_to_tiles(
    blocks: List[TextBlock],
    pil_img: Image.Image,
    max_tile_side: int = 460,
    max_gap: int = 200,
    max_chars: int = 55,
    pad: int = 36,
    tile_resolution: int = 512,
) -> List[TextTile]:
    """Border-aware, char-budgeted clustering of TextBlocks into compact Qwen-Image 2.1 tiles."""
    img_w, img_h = pil_img.size
    gray = cv2.cvtColor(np.asarray(pil_img.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)

    clusters = [
        {
            "box": b.box,
            "blocks": [b],
            "chars": sum(len(s) for s in b.lines_src),
        }
        for b in blocks
    ]

    while True:
        best_pair = None
        best_cost = 1e18
        n = len(clusters)
        for i in range(n):
            for j in range(i + 1, n):
                if clusters[i]["chars"] + clusters[j]["chars"] > max_chars:
                    continue
                u = _union_box(clusters[i]["box"], clusters[j]["box"])
                uw, uh = u[2] - u[0], u[3] - u[1]
                if uw > max_tile_side or uh > max_tile_side:
                    continue
                gap = _box_gap(clusters[i]["box"], clusters[j]["box"])
                if gap > max_gap:
                    continue
                if _has_panel_border_between(gray, clusters[i]["box"], clusters[j]["box"]):
                    continue
                cost = gap * 4.0 + math.sqrt(uw * uh)
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j, u)
        if best_pair is None:
            break
        i, j, u = best_pair
        clusters[i]["box"] = u
        clusters[i]["blocks"].extend(clusters[j]["blocks"])
        clusters[i]["chars"] += clusters[j]["chars"]
        clusters.pop(j)

    clusters.sort(key=lambda c: (c["box"][1] // 180, c["box"][0]))

    tiles: List[TextTile] = []
    for idx, c in enumerate(clusters):
        x0, y0, x1, y1 = c["box"]
        cx0 = max(0, x0 - pad)
        cy0 = max(0, y0 - pad)
        cx1 = min(img_w, x1 + pad)
        cy1 = min(img_h, y1 + pad)
        cw, ch = cx1 - cx0, cy1 - cy0
        if cw < 160:
            ex = (160 - cw) // 2
            cx0 = max(0, cx0 - ex)
            cx1 = min(img_w, cx1 + ex)
        if ch < 160:
            ey = (160 - ch) // 2
            cy0 = max(0, cy0 - ey)
            cy1 = min(img_h, cy1 + ey)

        crop_diag = math.sqrt((cx1 - cx0) * (cy1 - cy0))
        res = int(round(min(max(crop_diag * 1.45, 384), tile_resolution) / 32.0)) * 32
        res = max(384, res)

        tiles.append(
            TextTile(
                id=idx,
                crop_box=(cx0, cy0, cx1, cy1),
                region_boxes=[b.box for b in c["blocks"]],
                blocks=c["blocks"],
                texts=[" ".join(b.lines_src) for b in c["blocks"]],
                tile_resolution=res,
            )
        )
    return tiles


def verify_and_edit_tile(
    pipe,
    orig: Image.Image,
    tile: TextTile,
    vl=None,
    min_char_acc: float = 0.92,
    max_retries: int = 2,
    seed: int = 42,
) -> Tuple[Image.Image, dict]:
    """Edit one tile with Qwen-Image 2.1 and optionally verify + auto-retry using PaddleOCR-VL."""
    x0, y0, x1, y1 = tile.crop_box
    crop = orig.crop((x0, y0, x1, y1))

    best_img = None
    best_acc = -1.0
    best_ocr = ""
    total_gen_s = 0.0
    total_ver_s = 0.0
    attempts = 0

    import time
    is_turbo = bool(getattr(pipe, "is_turbo", False))
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        # Turbo: exact 8-step distilled schedule (`cache=none`, ~2.5-3.5s/tile), retries change seed.
        # Base: attempt 0 uses fast FBCache 0.18; retries use exact 25 steps (`cache=none`), new seed.
        # Keep the same resolution on retries: >=576 px saturates 24 GB VRAM and slows
        # generation down ~10x, making retries far more expensive than they are worth.
        if is_turbo:
            use_cache = "none"
            n_steps = 8
        else:
            use_cache = "fbcache" if attempt == 0 else "none"
            n_steps = 25
        res = tile.tile_resolution
        cur_seed = seed + attempt * 101

        t0 = time.perf_counter()
        out_img, _ = pipe.generate(
            prompt=tile.prompt,
            images=[crop],
            resolution=res,
            steps=n_steps,
            cfg=1.0,
            seed=cur_seed,
            cache_mode=use_cache,
            cache_thresh=0.18,
            cache_interval=3,
        )
        total_gen_s += time.perf_counter() - t0

        if vl is None or not tile.expected_zh:
            best_img = out_img
            best_acc = 1.0
            break

        tv0 = time.perf_counter()
        ocr_txt, _, _ = vl.read(out_img, prompt="OCR:", max_new_tokens=192)
        total_ver_s += time.perf_counter() - tv0
        exp_list = ["".join(b.dst_lines) for b in tile.blocks if b.dst_lines] or [tile.expected_zh]
        acc = verify_blocks_acc(ocr_txt, exp_list)

        if acc > best_acc:
            best_acc = acc
            best_img = out_img
            best_ocr = ocr_txt

        if acc >= min_char_acc:
            break

    return best_img, {
        "gen_s": total_gen_s,
        "ver_s": total_ver_s,
        "attempts": attempts,
        "char_acc": best_acc,
        "ocr_txt": best_ocr,
    }


def make_feather_mask(
    crop_w: int,
    crop_h: int,
    crop_box: Tuple[int, int, int, int],
    region_boxes: List[Tuple[int, int, int, int]],
    img_w: int = 0,
    img_h: int = 0,
    region_pad: int = 26,
    feather: int = 12,
    full_tile: bool = False,
) -> np.ndarray:
    """Build a smooth [crop_h, crop_w, 1] float32 blend mask in [0, 1]."""
    cx0, cy0, cx1, cy1 = crop_box
    if full_tile or not region_boxes:
        mask = np.ones((crop_h, crop_w), dtype=np.float32)
    else:
        mask = np.zeros((crop_h, crop_w), dtype=np.float32)
        for rx0, ry0, rx1, ry1 in region_boxes:
            lx0 = max(0, rx0 - cx0 - region_pad)
            ly0 = max(0, ry0 - cy0 - region_pad)
            lx1 = min(crop_w, rx1 - cx0 + region_pad)
            ly1 = min(crop_h, ry1 - cy0 + region_pad)
            if lx1 > lx0 and ly1 > ly0:
                mask[ly0:ly1, lx0:lx1] = 1.0

    # Taper only along interior crop edges (never fade text touching outer image edges!)
    border = min(feather, crop_w // 6, crop_h // 6)
    if border > 1:
        ramp = np.linspace(0.0, 1.0, border, dtype=np.float32)
        edge = np.ones((crop_h, crop_w), dtype=np.float32)
        if cy0 > 0:
            edge[:border, :] = np.minimum(edge[:border, :], ramp[:, None])
        if img_h == 0 or cy1 < img_h:
            edge[-border:, :] = np.minimum(edge[-border:, :], ramp[::-1, None])
        if cx0 > 0:
            edge[:, :border] = np.minimum(edge[:, :border], ramp[None, :])
        if img_w == 0 or cx1 < img_w:
            edge[:, -border:] = np.minimum(edge[:, -border:], ramp[None, ::-1])
        mask = mask * edge

    k = max(3, (feather // 2) * 2 + 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask[:, :, None]


def stitch_tiles(
    orig_pil: Image.Image,
    tiles_and_edits: List[Tuple[TextTile, Image.Image]],
    region_pad: int = 26,
    feather: int = 12,
    full_tile_blend: bool = False,
) -> Image.Image:
    """Composite edited tiles seamlessly onto the original full-resolution image."""
    img_w, img_h = orig_pil.size
    canvas = np.asarray(orig_pil.convert("RGB"), dtype=np.float32).copy()
    for tile, edited_pil in tiles_and_edits:
        x0, y0, x1, y1 = tile.crop_box
        cw, ch = x1 - x0, y1 - y0
        if edited_pil.size != (cw, ch):
            edited_pil = edited_pil.resize((cw, ch), Image.LANCZOS)
        edit_arr = np.asarray(edited_pil.convert("RGB"), dtype=np.float32)
        alpha = make_feather_mask(
            cw, ch, tile.crop_box, tile.region_boxes,
            img_w=img_w, img_h=img_h,
            region_pad=region_pad, feather=feather, full_tile=full_tile_blend,
        )
        patch = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = patch * (1.0 - alpha) + edit_arr * alpha
    return Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="RGB")


def default_cjk_font_path(bold: bool = False) -> str:
    if bold:
        for p in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"):
            if os.path.isfile(p):
                return p
    repo_font = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "manga_vt", "assets", "fonts", "NotoSansCJKsc-Regular.otf",
    )
    if os.path.isfile(repo_font):
        return repo_font
    return r"C:\Windows\Fonts\msyh.ttc"


def render_plain_blocks_vector(
    pil_img: Image.Image,
    plain_blocks: List[TextBlock],
) -> Image.Image:
    """Route 2 helper: erase plain printed blocks with exact sampled solid bg and draw
    crisp vector CJK text matching original line positions, font sizes, and alignment.
    Vertical blocks use `manga_vt.typeset.Typesetter` (top->bottom, columns right->left);
    horizontal blocks keep the line-by-line Pillow layout."""
    out = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    img_w, img_h = out.size
    reg_font_path = default_cjk_font_path(bold=False)
    bold_font_path = default_cjk_font_path(bold=True)

    typesetter = None
    if any(b.vertical for b in plain_blocks):
        _ensure_py_root()
        from manga_vt.typeset import Typesetter
        typesetter = Typesetter()

    for blk in plain_blocks:
        if not blk.dst_lines:
            continue
        bx0, by0, bx1, by1 = blk.box
        bw = max(1, bx1 - bx0)

        if blk.vertical:
            # Vertical dialogue: fit the whole translation as vertical columns inside the
            # spotted block box, using manga_vt's own vertical layout (kinsoku + rotated
            # long-vowel marks, right-to-left columns). Fit BEFORE erasing so a block we
            # cannot typeset keeps its original text instead of going blank.
            text = "".join(blk.dst_lines).strip()
            if not text:
                continue
            fit_box = blk.box
            for lb in blk.line_boxes:
                fit_box = _union_box(fit_box, lb)
            rect = (
                max(0, fit_box[0] - 1),
                max(0, fit_box[1] - 1),
                min(img_w, fit_box[2] + 1),
                min(img_h, fit_box[3] + 1),
            )
            layout = typesetter.fit(text, rect, vertical=True)
            if layout is None:
                # Leave the original glyphs intact rather than erasing and dropping text.
                continue
            for lx0, ly0, lx1, ly1 in blk.line_boxes:
                ex0, ey0 = max(0, min(lx0, bx0) - 3), max(0, min(ly0, by0) - 3)
                ex1, ey1 = min(img_w, max(lx1, bx1) + 3), min(img_h, max(ly1, by1) + 3)
                draw.rectangle([ex0, ey0, ex1, ey1], fill=blk.bg_color)
            typesetter.render(out, rect, layout, fill=blk.fg_color)
            continue

        # 1. Erase each original line cleanly with sampled background color (use full block width
        # on plain solid-background boxes so trailing glyphs like `◎` not included in spotting box are erased too)
        for lx0, ly0, lx1, ly1 in blk.line_boxes:
            ex0, ey0 = max(0, min(lx0, bx0) - 3), max(0, ly0 - 3)
            ex1, ey1 = min(img_w, max(lx1, bx1) + 4), min(img_h, ly1 + 3)
            draw.rectangle([ex0, ey0, ex1, ey1], fill=blk.bg_color)

        # 2. Match line-by-line when counts match; otherwise lay out inside union box

        # Detect whether original block was centered (e.g. upper arrow annotations) vs left-aligned
        if len(blk.line_boxes) >= 2:
            centers = [0.5 * (lb[0] + lb[2]) for lb in blk.line_boxes]
            lefts = [lb[0] for lb in blk.line_boxes]
            is_centered = (max(centers) - min(centers)) < (max(lefts) - min(lefts)) * 0.7
        else:
            is_centered = False

        if len(blk.dst_lines) == len(blk.line_boxes):
            for (lx0, ly0, lx1, ly1), text in zip(blk.line_boxes, blk.dst_lines):
                lh = max(12, ly1 - ly0)
                is_bold = (lh >= 32 and len(text) <= 10)
                fpath = bold_font_path if is_bold else reg_font_path
                fsize = max(12, int(round(lh * (0.86 if is_bold else 0.84))))
                # Shrink font slightly if translated line would overflow available horizontal space
                avail_w = max(lx1 - lx0 + 28, bw + 16)
                font = ImageFont.truetype(fpath, fsize)
                while fsize > 12:
                    tb = draw.textbbox((0, 0), text, font=font)
                    tw = tb[2] - tb[0]
                    if tw <= avail_w:
                        break
                    fsize -= 1
                    font = ImageFont.truetype(fpath, fsize)
                tb = draw.textbbox((0, 0), text, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                if is_centered:
                    tx = int(round(0.5 * (bx0 + bx1) - 0.5 * tw)) - tb[0]
                else:
                    tx = lx0 - tb[0]
                ty = int(round(0.5 * (ly0 + ly1) - 0.5 * th)) - tb[1]
                tx = max(2, min(img_w - tw - 2, tx))
                draw.text((tx, ty), text, fill=blk.fg_color, font=font)
        else:
            # Fallback: evenly distribute dst_lines across block height
            n_ln = len(blk.dst_lines)
            lh = max(14, int(round((by1 - by0) / max(1, n_ln))))
            fsize = max(12, int(round(lh * 0.80)))
            font = ImageFont.truetype(reg_font_path, fsize)
            for k, text in enumerate(blk.dst_lines):
                cy = by0 + int((k + 0.5) * (by1 - by0) / n_ln)
                tb = draw.textbbox((0, 0), text, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                tx = (int(round(0.5 * (bx0 + bx1) - 0.5 * tw)) if is_centered else bx0) - tb[0]
                ty = cy - th // 2 - tb[1]
                draw.text((tx, ty), text, fill=blk.fg_color, font=font)

    return out


def build_default_tile_prompt(tile: TextTile) -> None:
    """Populate `tile.prompt` and `tile.expected_zh` from `tile.blocks` (`lines_src` -> `dst_lines`)."""
    parts, exp = [], []
    for b in tile.blocks:
        if not b.dst_lines:
            continue
        src = " ".join(b.lines_src)
        dst = " ".join(b.dst_lines)
        exp.append("".join(b.dst_lines))
        if b.vertical:
            parts.append(f'彻底擦除竖排日文“{src}”并在原位改为竖排简体中文“{dst}”')
        else:
            parts.append(f'将横排日文“{src}”替换为简体中文“{dst}”')
    tile.prompt = (
        "将图中所有日文彻底擦除并精准替换为对应的简体中文（不要中日语叠加，汉字笔画清晰规范），"
        "保持原有角色插画、箭头、线条、边框和纯白背景完全不变：" + "；".join(parts) + "。"
    )
    tile.expected_zh = "".join(exp)


def translate_page_tiled(
    pil_img: Image.Image,
    translations: Dict[str, str],
    pipe=None,
    vl=None,
    mode: str = "hybrid",
    verify: bool = True,
    min_char_acc: float = 0.92,
    max_retries: int = 2,
    tile_resolution: int = 512,
    seed: int = 42,
    models_dir: str = r"D:\ProgrammingStuff\ImageGenerate\sd.cpp-webui-master\models",
    turbo: bool = True,
    fa_f16acc: bool = True,
    verbose: bool = True,
) -> Tuple[Image.Image, dict]:
    """High-level entry point for Hybrid (Route 2, default) or Full-DiT (Route 1) tiled translation.

    Args:
      pil_img:       Input manga/illustration PIL image (any native resolution).
      translations:  Dict mapping source Japanese line -> target Chinese line (or block id str -> list[str]).
      mode:          "hybrid" (plain printed boxes -> vector font, stylized/SFX -> Qwen-Image 2.1 + VL verify)
                     or "full_edit" (all boxes -> Qwen-Image 2.1 + VL verify, vector fallback if plain fails).
    """
    import time
    from .pipeline import QwenImage21Pipeline, resolve_default_paths

    t_all0 = time.perf_counter()
    orig = pil_img.convert("RGB")

    own_vl = vl is None
    if own_vl:
        vl = load_paddleocr_vl()

    t0 = time.perf_counter()
    blocks = detect_blocks_spotting(orig, vl=vl)
    t_spot = time.perf_counter() - t0

    for b in blocks:
        key_id = str(b.id)
        if key_id in translations and isinstance(translations[key_id], list):
            b.dst_lines = [str(s) for s in translations[key_id]]
        else:
            b.dst_lines = [str(translations.get(s, s)) for s in b.lines_src]

    # Only keep blocks that actually have a non-identity translation
    active_blocks = [b for b in blocks if b.dst_lines and b.dst_lines != b.lines_src]
    plain_blocks = [b for b in active_blocks if b.is_plain_printed] if mode == "hybrid" else []
    dit_blocks = [b for b in active_blocks if not b.is_plain_printed] if mode == "hybrid" else active_blocks

    t0 = time.perf_counter()
    base_canvas = render_plain_blocks_vector(orig, plain_blocks) if plain_blocks else orig.copy()
    t_vec = time.perf_counter() - t0

    tiles = cluster_blocks_to_tiles(
        dit_blocks, orig,
        max_tile_side=460, max_gap=200, max_chars=55, pad=36,
        tile_resolution=min(tile_resolution, 512),
    )

    edits: List[Tuple[TextTile, Image.Image]] = []
    fallback_plain: List[TextBlock] = []
    retries = 0
    t_dit = 0.0

    if tiles:
        own_pipe = pipe is None
        if own_pipe:
            dit_p, llm_p, mmp_p, vae_p = resolve_default_paths(models_dir, turbo=turbo)
            pipe = QwenImage21Pipeline(
                dit_p, llm_p, mmp_p, vae_p,
                f32acc=True, fa_f16acc=fa_f16acc, keep_te_loaded=True,
            )
        t_dit0 = time.perf_counter()
        ver_vl = vl if verify else None
        for tile in tiles:
            build_default_tile_prompt(tile)
            out_tile, info = verify_and_edit_tile(
                pipe, base_canvas, tile, vl=ver_vl,
                min_char_acc=min_char_acc, max_retries=max_retries, seed=seed,
            )
            retries += info["attempts"] - 1
            if verbose:
                print(
                    f"  Tile {tile.id:02d} ({len(tile.blocks)} blk, res={tile.tile_resolution}): "
                    f"gen={info['gen_s']:.2f}s ver={info['ver_s']:.2f}s att={info['attempts']} acc={info['char_acc']:.3f}",
                    flush=True,
                )
            # In full_edit mode, if a pure-plain block still failed verification after retries, fall back to vector!
            if verify and info["char_acc"] < min_char_acc and all(b.is_plain_printed for b in tile.blocks):
                fallback_plain.extend(tile.blocks)
            else:
                edits.append((tile, out_tile))
        t_dit = time.perf_counter() - t_dit0

    if fallback_plain:
        base_canvas = render_plain_blocks_vector(base_canvas, fallback_plain)

    t0 = time.perf_counter()
    final_img = stitch_tiles(base_canvas, edits, region_pad=28, feather=12, full_tile_blend=False)
    t_stitch = time.perf_counter() - t0

    return final_img, {
        "mode": mode,
        "total_s": time.perf_counter() - t_all0,
        "spotting_s": t_spot,
        "vector_s": t_vec,
        "dit_tiles_s": t_dit,
        "stitch_s": t_stitch,
        "total_blocks": len(blocks),
        "vector_blocks": len(plain_blocks) + len(fallback_plain),
        "dit_tiles": len(tiles),
        "retries": retries,
    }


def main(argv=None):
    import argparse
    import json

    p = argparse.ArgumentParser(
        description="Hybrid Tiled Manga Translation (PaddleOCR-VL spotting/verify + manga_vt vector + Qwen-Image 2.1)"
    )
    p.add_argument("--image", required=True, help="Input manga/illustration image path")
    p.add_argument("--mode", choices=["hybrid", "full_edit"], default="hybrid",
                   help="hybrid (default: vector plain + DiT stylized/SFX) or full_edit (all DiT + VL verify)")
    p.add_argument("--inspect", action="store_true",
                   help="Only detect & classify text blocks and optionally dump template JSON")
    p.add_argument("--export-json", default=None, help="Path to write detected line->line JSON template")
    p.add_argument("--trans-json", default=None,
                   help="JSON file mapping source Japanese line -> Chinese line (or block id -> [lines])")
    p.add_argument("--models-dir", default=r"D:\ProgrammingStuff\ImageGenerate\sd.cpp-webui-master\models",
                   help="Qwen-Image 2.1 models root directory")
    p.add_argument("--turbo", action="store_true", help="Use Qwen-Image-2.1-Turbo 8-step model (default)")
    p.add_argument("--base", action="store_true", help="Force Qwen-Image-2.1 Base 25-step model instead of Turbo")
    p.add_argument("--tile-res", type=int, default=512, help="Max tile resolution (default 512)")
    p.add_argument("--no-verify", action="store_true", help="Disable PaddleOCR-VL auto-verify/retry")
    p.add_argument("--min-acc", type=float, default=0.92, help="Min char accuracy before retry (default 0.92)")
    p.add_argument("--max-retries", type=int, default=2, help="Max retries per failing tile (default 2)")
    p.add_argument("--seed", type=int, default=42, help="Base random seed")
    p.add_argument("--out", default=None, help="Output PNG path")
    args = p.parse_args(argv)

    orig = Image.open(args.image).convert("RGB")
    vl = load_paddleocr_vl()

    if args.inspect or not args.trans_json:
        blocks = detect_blocks_spotting(orig, vl=vl)
        print(f"Detected {len(blocks)} blocks (plain={sum(b.is_plain_printed for b in blocks)}, stylized/SFX={sum(not b.is_plain_printed for b in blocks)}):")
        template = {}
        for b in blocks:
            kind = "plain" if b.is_plain_printed else ("vert" if b.vertical else "style")
            print(f"  [B{b.id:02d}] {kind:5s} box={b.box} lines={b.lines_src}")
            for s in b.lines_src:
                template[s] = s
        if args.export_json:
            with open(args.export_json, "w", encoding="utf-8") as f:
                json.dump(template, f, ensure_ascii=False, indent=2)
            print(f"Exported translation template to {args.export_json}")
        return

    if not args.out:
        p.error("--out is required when running translation with --trans-json")

    with open(args.trans_json, "r", encoding="utf-8") as f:
        translations = json.load(f)

    use_turbo = True if args.turbo else (not args.base)
    out_img, stats = translate_page_tiled(
        orig,
        translations=translations,
        vl=vl,
        mode=args.mode,
        verify=not args.no_verify,
        min_char_acc=args.min_acc,
        max_retries=args.max_retries,
        tile_resolution=args.tile_res,
        seed=args.seed,
        models_dir=args.models_dir,
        turbo=use_turbo,
        fa_f16acc=True,
        verbose=True,
    )
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_img.save(args.out)
    print(
        f"Saved {args.out} ({out_img.size[0]}x{out_img.size[1]}) | mode={stats['mode']} | "
        f"total={stats['total_s']:.2f}s (spot={stats['spotting_s']:.2f}s vec={stats['vector_s']:.3f}s "
        f"dit={stats['dit_tiles_s']:.2f}s stitch={stats['stitch_s']:.2f}s) | "
        f"vec_blocks={stats['vector_blocks']} dit_tiles={stats['dit_tiles']} retries={stats['retries']}"
    )


if __name__ == "__main__":
    main()

