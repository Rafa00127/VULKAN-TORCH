"""Visual-Confirm Box Grounding + Per-Box Qwen-Image-2.1-Turbo Local Redraw Tool.

Designed specifically so even "nearsighted" VLMs (that mis-estimate raw pixel coordinates
on full-page manga or miss colored/handwritten SFX) can achieve 100% pixel-accurate
manga translation & redraw through a closed-loop visual confirmation protocol inspired by
`galgame-mcp`'s `_draw_marker` + `_mark_crop`:

  1. `init`   : Run fast Vulkan manga OCR+BubbleSeg auto-seeding (32.8 MB, ~150 ms; optional
                PaddleOCR-VL fallback or `--ocr none`) + render `01_grid_overview.png`
                with original-pixel coordinate rulers and auto-detected boxes.
  2. `mark`   : Normalize AI-submitted boxes (supports `[x0,y0,x1,y1]`, center `point+size`,
                `nudge`, `expand`) and render:
                  - `02_confirm_full.png`  (full page with red boxes + galgame-mcp center
                                            red ring/crosshair + green dashed DiT crop boxes)
                  - `02_confirm_sheet.png` (magnified 2-3x per-box contact sheet with local
                                            original-pixel rulers so the VLM spots any 10px
                                            cutoff or overlap immediately!)
  3. `render` : Load Qwen-Image-2.1-Turbo (8-step INT8 ConvRot, ~2.5s/box) ONCE and redraw
                each confirmed box locally (or optional `"mode": "vector"` for plain boxes),
                stitch tightly onto the original image (`04_output.png`), and generate a
                magnified side-by-side BEFORE|AFTER QA sheet (`03_qa_sheet.png`).
                Re-run `render --ids B04 --seed 109` to retry ONLY individual bad boxes!
  4. `stitch` : Instantly re-composite `04_output.png` from saved per-box edits (0 GPU).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Font & Drawing Helpers (galgame-mcp visual marker style)
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend([r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"])
    repo_font = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "manga_vt", "assets", "fonts", "NotoSansCJKsc-Regular.otf",
    )
    candidates.extend([repo_font, r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\arial.ttf"])
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, max(10, int(size)))
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=max(10, int(size)))
    except Exception:
        return ImageFont.load_default()


def _text_halo(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    fill: Tuple[int, int, int],
    font: ImageFont.ImageFont,
    halo: Tuple[int, int, int] = (255, 255, 255),
    radius: int = 1,
) -> None:
    x, y = int(pos[0]), int(pos[1])
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            draw.text((x + dx, y + dy), text, fill=halo, font=font)
    draw.text((x, y), text, fill=fill, font=font)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    step = dash + gap
    for x in range(x0, x1, step):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, step):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)


def _draw_galgame_marker(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    label: str = "",
    color: Tuple[int, int, int] = (255, 42, 42),
    r: int = 12,
    font: Optional[ImageFont.ImageFont] = None,
) -> None:
    """Draw galgame-mcp style red ring + crosshair + white-halo label at (cx, cy)."""
    lw = max(2, r // 5)
    # White backing for visibility on dark artwork
    draw.ellipse([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], outline=(255, 255, 255), width=lw + 2)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=lw)
    arm = r + 6
    draw.line([cx - arm, cy, cx + arm, cy], fill=(255, 255, 255), width=lw + 2)
    draw.line([cx, cy - arm, cx, cy + arm], fill=(255, 255, 255), width=lw + 2)
    draw.line([cx - arm, cy, cx + arm, cy], fill=color, width=lw)
    draw.line([cx, cy - arm, cx, cy + arm], fill=color, width=lw)
    if label:
        f = font or _load_font(14, bold=True)
        _text_halo(draw, (cx + r + 5, max(2, cy - r)), label, fill=color, font=f, radius=2)


def _add_pixel_rulers(
    img: Image.Image,
    ox: int = 0,
    oy: int = 0,
    scale: float = 1.0,
    major_step: int = 100,
    minor_step: int = 50,
    draw_grid: bool = False,
    ruler_w: int = 40,
    ruler_h: int = 28,
) -> Tuple[Image.Image, int, int]:
    """Wrap image with crisp top & left rulers showing ORIGINAL image pixel coordinates."""
    w, h = img.size
    canvas = Image.new("RGB", (w + ruler_w, h + ruler_h), (245, 246, 250))
    canvas.paste(img, (ruler_w, ruler_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(12, bold=True)
    grid_font = _load_font(11, bold=False)

    # Ruler borders
    draw.line([(ruler_w, ruler_h), (ruler_w + w, ruler_h)], fill=(60, 60, 70), width=1)
    draw.line([(ruler_w, ruler_h), (ruler_w, ruler_h + h)], fill=(60, 60, 70), width=1)

    orig_x0, orig_x1 = ox, ox + int(round(w / scale))
    orig_y0, orig_y1 = oy, oy + int(round(h / scale))

    first_mx = (orig_x0 // minor_step) * minor_step
    for gx in range(first_mx, orig_x1 + 1, minor_step):
        if gx < orig_x0:
            continue
        px = ruler_w + int(round((gx - ox) * scale))
        if px < ruler_w or px >= ruler_w + w:
            continue
        is_major = (gx % major_step == 0)
        tick = 11 if is_major else 6
        draw.line([(px, ruler_h - tick), (px, ruler_h)], fill=(40, 40, 50), width=2 if is_major else 1)
        if is_major:
            draw.text((px + 2, 2), str(gx), fill=(25, 25, 35), font=font)
            if draw_grid and px > ruler_w:
                for y in range(ruler_h, ruler_h + h, 14):
                    draw.line([(px, y), (px, min(y + 5, ruler_h + h - 1))], fill=(255, 255, 255), width=2)
                    draw.line([(px, y), (px, min(y + 5, ruler_h + h - 1))], fill=(0, 120, 215), width=1)

    first_my = (orig_y0 // minor_step) * minor_step
    for gy in range(first_my, orig_y1 + 1, minor_step):
        if gy < orig_y0:
            continue
        py = ruler_h + int(round((gy - oy) * scale))
        if py < ruler_h or py >= ruler_h + h:
            continue
        is_major = (gy % major_step == 0)
        tick = 11 if is_major else 6
        draw.line([(ruler_w - tick, py), (ruler_w, py)], fill=(40, 40, 50), width=2 if is_major else 1)
        if is_major:
            draw.text((2, py + 1), str(gy), fill=(25, 25, 35), font=font)
            if draw_grid and py > ruler_h:
                for x in range(ruler_w, ruler_w + w, 14):
                    draw.line([(x, py), (min(x + 5, ruler_w + w - 1), py)], fill=(255, 255, 255), width=2)
                    draw.line([(x, py), (min(x + 5, ruler_w + w - 1), py)], fill=(0, 120, 215), width=1)

    if draw_grid:
        tag_step = major_step * 2
        for gy in range(((orig_y0 // tag_step) + 1) * tag_step, orig_y1, tag_step):
            py = ruler_h + int(round((gy - oy) * scale))
            for gx in range(((orig_x0 // tag_step) + 1) * tag_step, orig_x1, tag_step):
                px = ruler_w + int(round((gx - ox) * scale))
                if ruler_w + 10 < px < ruler_w + w - 60 and ruler_h + 10 < py < ruler_h + h - 18:
                    _text_halo(draw, (px + 3, py + 2), f"{gx},{gy}", fill=(0, 100, 200), font=grid_font, radius=1)

    return canvas, ruler_w, ruler_h


# ---------------------------------------------------------------------------
# Box Normalization, Geometry & Prompt Construction
# ---------------------------------------------------------------------------

def _compute_crop_box(
    box: Sequence[int],
    img_w: int,
    img_h: int,
    crop_pad: int = 40,
    min_side: int = 160,
) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cx0 = max(0, x0 - crop_pad)
    cy0 = max(0, y0 - crop_pad)
    cx1 = min(img_w, x1 + crop_pad)
    cy1 = min(img_h, y1 + crop_pad)
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < min_side:
        ex = (min_side - cw) // 2
        cx0 = max(0, cx0 - ex)
        cx1 = min(img_w, cx0 + min_side)
        cx0 = max(0, cx1 - min_side)
    if ch < min_side:
        ey = (min_side - ch) // 2
        cy0 = max(0, cy0 - ey)
        cy1 = min(img_h, cy0 + min_side)
        cy0 = max(0, cy1 - min_side)
    return cx0, cy0, cx1, cy1


def _normalize_box_entry(entry: dict, idx: int, img_w: int, img_h: int) -> dict:
    """Normalize a single box record (supports box, point+size, nudge, expand)."""
    b = dict(entry)
    b.setdefault("id", f"B{idx + 1:02d}")
    if "box" not in b and "point" in b:
        cx, cy = [float(v) for v in b["point"]]
        sz = b.get("size", [120, 160])
        bw = float(sz[0]) if isinstance(sz, (list, tuple)) else float(b.get("w", 120))
        bh = float(sz[1]) if isinstance(sz, (list, tuple)) else float(b.get("h", 160))
        b["box"] = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]
        b.pop("point", None)
        b.pop("size", None)
        b.pop("w", None)
        b.pop("h", None)

    if "box" not in b or len(b["box"]) != 4:
        raise ValueError(f"Box {b['id']} missing valid 'box': [x0, y0, x1, y1] or 'point': [cx, cy]")

    x0, y0, x1, y1 = [float(v) for v in b["box"]]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    if "nudge" in b and b["nudge"]:
        dx, dy = [float(v) for v in b.pop("nudge")]
        x0 += dx; x1 += dx
        y0 += dy; y1 += dy

    if "expand" in b and b["expand"]:
        exp = b.pop("expand")
        if isinstance(exp, (int, float)):
            el = et = er = eb = float(exp)
        elif len(exp) == 2:
            el = er = float(exp[0])
            et = eb = float(exp[1])
        else:
            el, et, er, eb = [float(v) for v in exp]
        x0 -= el; y0 -= et; x1 += er; y1 += eb

    x0 = max(0, min(img_w - 2, int(round(x0))))
    y0 = max(0, min(img_h - 2, int(round(y0))))
    x1 = max(x0 + 2, min(img_w, int(round(x1))))
    y1 = max(y0 + 2, min(img_h, int(round(y1))))
    b["box"] = [x0, y0, x1, y1]

    # Auto-infer vertical if unspecified
    if "vertical" not in b:
        b["vertical"] = (y1 - y0) > (x1 - x0) * 1.15
    b.setdefault("src", "")
    b.setdefault("dst", "")
    b.setdefault("mode", "turbo")
    b.setdefault("crop_pad", 40)
    b.setdefault("mask_pad", 8)
    b.setdefault("feather", 8)
    b.setdefault("style_hint", "")
    b.setdefault("prompt", "")
    b.setdefault("enabled", True)
    return b


def build_box_prompt(entry: dict) -> str:
    """Build a focused, high-precision prompt for redrawing one single text box."""
    custom = (entry.get("prompt") or "").strip()
    if custom:
        return custom
    src = (entry.get("src") or "").strip()
    dst = (entry.get("dst") or "").strip()
    vertical = bool(entry.get("vertical", True))
    orient = "竖排（从上到下、从右到左）" if vertical else "横排（从左到右）"
    style = (entry.get("style_hint") or "").strip()

    char_count = len(dst.replace(" ", "").replace("\n", ""))
    if src:
        core = (
            f"将图中这处日文“{src}”彻底擦除（不要残留任何日文假名、小字或多余笔画），"
            f"在完全相同的位置替换为{orient}简体中文“{dst}”（共{char_count}个字/标点，字形端正清晰、不缺字不漏标点）。"
        )
    else:
        core = (
            f"将图中这处原有日文彻底擦除（不要残留任何日文假名或多余笔画），"
            f"在原位替换为{orient}简体中文“{dst}”（共{char_count}个字/标点，字形端正清晰、不缺字不漏标点）。"
        )
    tail = (
        f"{style}。" if style else ""
    ) + "严格保持原有字体手写/漫画风格、配色、描边、气泡边框、人物、线条和背景完全不变。"
    return core + tail


def _make_box_mask(
    crop_w: int,
    crop_h: int,
    crop_box: Tuple[int, int, int, int],
    text_box: Sequence[int],
    img_w: int,
    img_h: int,
    mask_pad: int = 8,
    feather: int = 8,
    poly: Optional[Sequence[Sequence[float]]] = None,
) -> np.ndarray:
    """Build tight [crop_h, crop_w, 1] alpha mask covering ONLY text_box (+mask_pad) or polygon `poly`."""
    cx0, cy0, cx1, cy1 = crop_box
    mask = np.zeros((crop_h, crop_w), dtype=np.float32)

    if poly and len(poly) >= 3:
        pts = np.array([[int(round(pt[0] - cx0)), int(round(pt[1] - cy0))] for pt in poly], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 1.0)
        if mask_pad > 0:
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mask_pad * 2 + 1, mask_pad * 2 + 1))
            mask = cv2.dilate(mask, k_dil)
    else:
        bx0, by0, bx1, by1 = [int(v) for v in text_box]
        lx0 = max(0, bx0 - cx0 - mask_pad)
        ly0 = max(0, by0 - cy0 - mask_pad)
        lx1 = min(crop_w, bx1 - cx0 + mask_pad)
        ly1 = min(crop_h, by1 - cy0 + mask_pad)
        if lx1 > lx0 and ly1 > ly0:
            mask[ly0:ly1, lx0:lx1] = 1.0

    # Keep interior crop edges smooth so no hard boundary ever appears
    border = min(max(2, feather), crop_w // 6, crop_h // 6)
    if border > 1:
        ramp = np.linspace(0.0, 1.0, border, dtype=np.float32)
        if cy0 > 0:
            mask[:border, :] = np.minimum(mask[:border, :], ramp[:, None])
        if cy1 < img_h:
            mask[-border:, :] = np.minimum(mask[-border:, :], ramp[::-1, None])
        if cx0 > 0:
            mask[:, :border] = np.minimum(mask[:, :border], ramp[None, :])
        if cx1 < img_w:
            mask[:, -border:] = np.minimum(mask[:, -border:], ramp[None, ::-1])

    if feather >= 2:
        k = (feather // 2) * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask[:, :, None]


def _find_box_overlaps(boxes: List[dict]) -> List[dict]:
    """Detect any intersecting enabled red boxes (which can overwrite each other on stitch)."""
    active = [b for b in boxes if b.get("enabled", True)]
    overlaps = []
    for i in range(len(active)):
        a = active[i]
        ax0, ay0, ax1, ay1 = a["box"]
        for j in range(i + 1, len(active)):
            b = active[j]
            bx0, by0, bx1, by1 = b["box"]
            ix0, iy0 = max(ax0, bx0), max(ay0, by0)
            ix1, iy1 = min(ax1, bx1), min(ay1, by1)
            if ix1 - ix0 > 4 and iy1 - iy0 > 4:
                overlaps.append({
                    "a": a["id"],
                    "b": b["id"],
                    "inter": [ix0, iy0, ix1, iy1],
                    "hint": (
                        f"{a['id']} 与 {b['id']} 红框重叠 {(ix1-ix0)}x{(iy1-iy0)}px！"
                        "同句/同风格请合框；若斜排异风格紧邻，请收紧边界、用 poly 多边形遮罩，或渲染后用 patch 精修重叠区。"
                    ),
                })
    return overlaps


def _color_match_and_blend(
    canvas: np.ndarray,
    ed_arr: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    text_box: Sequence[int],
    img_w: int,
    img_h: int,
    mask_pad: int = 8,
    feather: int = 8,
    poly: Optional[Sequence[Sequence[float]]] = None,
) -> None:
    """In-place border-ring color/white match + feathered alpha composite onto canvas."""
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = cx1 - cx0, cy1 - cy0
    orig_patch = canvas[cy0:cy1, cx0:cx1]
    bx0, by0, bx1, by1 = [int(v) for v in text_box]
    lx0, ly0 = max(0, bx0 - cx0 - mask_pad), max(0, by0 - cy0 - mask_pad)
    lx1, ly1 = min(cw, bx1 - cx0 + mask_pad), min(ch, by1 - cy0 + mask_pad)
    ring = np.ones((ch, cw), dtype=bool)
    ring[ly0:ly1, lx0:lx1] = False
    ed_adj = ed_arr.copy()
    if int(ring.sum()) >= 64:
        orig_r = orig_patch[ring]
        edit_r = ed_adj[ring]
        # Compute per-channel DC offset from pixel-wise differences on matched ring pixels
        # (prevents bimodal hair+white rings from shifting median by -12 and greying white paper!)
        diff = orig_r - edit_r
        good = np.max(np.abs(diff), axis=-1) < 20.0
        if int(good.sum()) >= 32:
            dc = np.clip(np.median(diff[good], axis=0), -8.0, 8.0)
            ed_adj = np.clip(ed_adj + dc[None, None, :], 0.0, 255.0)
        # Snap near-white paper pixels to pure 255 whenever >=25% of the ring is pure white paper
        white_frac = float(np.mean(np.min(orig_r, axis=-1) >= 252.0))
        if white_frac >= 0.25:
            near_white = (ed_adj[:, :, 0] >= 245.0) & (ed_adj[:, :, 1] >= 245.0) & (ed_adj[:, :, 2] >= 245.0)
            ed_adj[near_white] = 255.0

    alpha = _make_box_mask(
        cw, ch, crop_box, text_box, img_w, img_h,
        mask_pad=mask_pad, feather=feather, poly=poly,
    )
    canvas[cy0:cy1, cx0:cx1] = orig_patch * (1.0 - alpha) + ed_adj * alpha


# ---------------------------------------------------------------------------
# Session Persistence & Visual Sheets
# ---------------------------------------------------------------------------

def _session_path(work_dir: str) -> str:
    return os.path.join(work_dir, "session.json")


def _boxes_path(work_dir: str) -> str:
    return os.path.join(work_dir, "boxes.json")


def _save_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pack_contact_sheet(
    cells: List[Image.Image],
    cols: int = 3,
    pad: int = 12,
    bg: Tuple[int, int, int] = (232, 235, 242),
) -> Image.Image:
    if not cells:
        return Image.new("RGB", (320, 120), bg)
    n_cols = min(max(1, cols), len(cells))
    rows = [cells[i:i + n_cols] for i in range(0, len(cells), n_cols)]
    col_w = [0] * n_cols
    row_h = []
    for r in rows:
        rh = 0
        for ci, im in enumerate(r):
            col_w[ci] = max(col_w[ci], im.width)
            rh = max(rh, im.height)
        row_h.append(rh)

    total_w = sum(col_w) + pad * (n_cols + 1)
    total_h = sum(row_h) + pad * (len(rows) + 1)
    sheet = Image.new("RGB", (total_w, total_h), bg)
    y = pad
    for ri, r in enumerate(rows):
        x = pad
        for ci, im in enumerate(r):
            sheet.paste(im, (x, y))
            x += col_w[ci] + pad
        y += row_h[ri] + pad
    return sheet


def render_confirm_images(
    orig: Image.Image,
    boxes: List[dict],
    work_dir: str,
    only_ids: Optional[set] = None,
) -> Tuple[str, str]:
    """Generate `02_confirm_full.png` and zoomed `02_confirm_sheet.png` (+ per-box PNGs)."""
    img_w, img_h = orig.size
    confirm_dir = os.path.join(work_dir, "confirm")
    os.makedirs(confirm_dir, exist_ok=True)

    active = [b for b in boxes if b.get("enabled", True) and (not only_ids or b["id"] in only_ids)]

    # 1. Full-page overview with galgame-mcp markers + red text boxes + green crop boxes
    full = orig.copy()
    d = ImageDraw.Draw(full)
    f_id = _load_font(max(16, int(min(img_w, img_h) * 0.017)), bold=True)
    f_pt = _load_font(max(13, int(min(img_w, img_h) * 0.013)), bold=True)

    for b in active:
        x0, y0, x1, y1 = b["box"]
        crop_box = _compute_crop_box(b["box"], img_w, img_h, int(b.get("crop_pad", 40)))
        _draw_dashed_rect(d, crop_box, color=(0, 170, 75), width=2, dash=8, gap=6)
        if b.get("poly") and len(b["poly"]) >= 3:
            pts = [(int(round(p[0])), int(round(p[1]))) for p in b["poly"]]
            d.polygon(pts, outline=(255, 36, 36), width=3)
        else:
            d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(255, 255, 255), width=5)
            d.rectangle([x0, y0, x1, y1], outline=(255, 36, 36), width=3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        _draw_galgame_marker(d, cx, cy, label=f"{b['id']}", color=(255, 36, 36), r=10, font=f_id)
        _text_halo(d, (x0 + 2, max(2, y0 - 18)), f"({x0},{y0})", fill=(210, 20, 20), font=f_pt, radius=1)
        _text_halo(d, (max(2, x1 - 76), min(img_h - 18, y1 + 2)), f"({x1},{y1})", fill=(210, 20, 20), font=f_pt, radius=1)

    # Highlight any overlapping red boxes in bright magenta warning hatch!
    for ov in _find_box_overlaps(active):
        ix0, iy0, ix1, iy1 = ov["inter"]
        d.rectangle([ix0, iy0, ix1, iy1], outline=(220, 0, 220), width=4)
        for s in range(ix0, ix1 + (iy1 - iy0), 12):
            d.line([(max(ix0, s - (iy1 - iy0)), min(iy1, iy0 + (s - ix0))), (min(ix1, s), max(iy0, iy0 + (s - ix1)))], fill=(235, 0, 235), width=2)
        _text_halo(d, (ix0 + 2, max(2, iy0 + 2)), f"OVERLAP {ov['a']}&{ov['b']}", fill=(200, 0, 200), font=f_pt, radius=2)

    major = 100 if max(img_w, img_h) <= 1600 else 200
    full_ruled, _, _ = _add_pixel_rulers(full, 0, 0, 1.0, major_step=major, minor_step=major // 2, draw_grid=False)
    full_path = os.path.join(work_dir, "02_confirm_full.png")
    full_ruled.save(full_path)

    # 2. Per-box zoomed confirmation crops (with local original-pixel rulers!)
    cells: List[Image.Image] = []
    f_hdr = _load_font(14, bold=True)
    f_small = _load_font(12, bold=True)

    for b in active:
        x0, y0, x1, y1 = b["box"]
        cpad = int(b.get("crop_pad", 40))
        crop_box = _compute_crop_box(b["box"], img_w, img_h, cpad)
        # View window slightly wider than crop_box so AI sees surrounding context too
        vx0 = max(0, crop_box[0] - 28)
        vy0 = max(0, crop_box[1] - 28)
        vx1 = min(img_w, crop_box[2] + 28)
        vy1 = min(img_h, crop_box[3] + 28)
        vw, vh = vx1 - vx0, vy1 - vy0

        # Scale small crops UP (up to 2.5x, target max side ~380px) so tiny text is crystal-clear!
        scale = min(2.5, max(0.85, 360.0 / max(vw, vh, 1)))
        sw, sh = max(120, int(round(vw * scale))), max(120, int(round(vh * scale)))
        sub = orig.crop((vx0, vy0, vx1, vy1)).resize((sw, sh), Image.LANCZOS)
        sd = ImageDraw.Draw(sub)

        # Green dashed DiT crop box
        gc_box = (
            int(round((crop_box[0] - vx0) * scale)),
            int(round((crop_box[1] - vy0) * scale)),
            int(round((crop_box[2] - vx0) * scale)),
            int(round((crop_box[3] - vy0) * scale)),
        )
        _draw_dashed_rect(sd, gc_box, color=(0, 175, 75), width=2, dash=7, gap=5)

        # Red solid text mask box
        rx0 = int(round((x0 - vx0) * scale))
        ry0 = int(round((y0 - vy0) * scale))
        rx1 = int(round((x1 - vx0) * scale))
        ry1 = int(round((y1 - vy0) * scale))
        sd.rectangle([rx0 - 1, ry0 - 1, rx1 + 1, ry1 + 1], outline=(255, 255, 255), width=4)
        sd.rectangle([rx0, ry0, rx1, ry1], outline=(255, 36, 36), width=2)

        # Center crosshair (galgame-mcp style)
        rcx, rcy = (rx0 + rx1) // 2, (ry0 + ry1) // 2
        _draw_galgame_marker(sd, rcx, rcy, label=f"{(x0 + x1) // 2},{(y0 + y1) // 2}", color=(255, 36, 36), r=9, font=f_small)
        _text_halo(sd, (rx0 + 2, max(2, ry0 - 16)), f"({x0},{y0})", fill=(210, 20, 20), font=f_small, radius=1)
        _text_halo(sd, (max(2, rx1 - 68), min(sh - 16, ry1 + 2)), f"({x1},{y1})", fill=(210, 20, 20), font=f_small, radius=1)

        step_maj = 50 if max(vw, vh) <= 280 else 100
        ruled, _, _ = _add_pixel_rulers(sub, vx0, vy0, scale, major_step=step_maj, minor_step=step_maj // 2, draw_grid=False)

        # Add clean info header above each zoomed crop
        hdr_h = 40
        card = Image.new("RGB", (max(ruled.width, 320), ruled.height + hdr_h), (255, 255, 255))
        cd = ImageDraw.Draw(card)
        cd.rectangle([0, 0, card.width, hdr_h], fill=(35, 42, 56))
        orient = "竖" if b.get("vertical") else "横"
        dst_preview = (b.get("dst") or b.get("src") or "")[:18]
        cd.text((8, 4), f"{b['id']} [{orient}|{b.get('mode','turbo')}] box={b['box']}", fill=(255, 220, 100), font=f_hdr)
        cd.text((8, 22), f"-> {dst_preview}", fill=(230, 240, 255), font=f_small)
        card.paste(ruled, (0, hdr_h))

        card.save(os.path.join(confirm_dir, f"{b['id']}.png"))
        cells.append(card)

    sheet = _pack_contact_sheet(cells, cols=3, pad=12)
    sheet_path = os.path.join(work_dir, "02_confirm_sheet.png")
    sheet.save(sheet_path)
    return full_path, sheet_path


def render_qa_sheet(
    orig: Image.Image,
    stitched: Image.Image,
    boxes: List[dict],
    render_stats: Dict[str, dict],
    work_dir: str,
) -> str:
    """Generate magnified side-by-side [ORIG | EDITED] QA contact sheet (`03_qa_sheet.png`)."""
    img_w, img_h = orig.size
    cells: List[Image.Image] = []
    f_hdr = _load_font(14, bold=True)
    f_sm = _load_font(12, bold=True)

    for b in boxes:
        bid = b["id"]
        if not b.get("enabled", True):
            continue
        if bid not in render_stats and not os.path.isfile(os.path.join(work_dir, "boxes", f"{bid}_edit.png")):
            continue
        x0, y0, x1, y1 = b["box"]
        pad = 24
        vx0, vy0 = max(0, x0 - pad), max(0, y0 - pad)
        vx1, vy1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
        vw, vh = vx1 - vx0, vy1 - vy0
        scale = min(2.4, max(0.9, 260.0 / max(vw, vh, 1)))
        sw, sh = max(96, int(round(vw * scale))), max(96, int(round(vh * scale)))

        c_orig = orig.crop((vx0, vy0, vx1, vy1)).resize((sw, sh), Image.LANCZOS)
        c_edit = stitched.crop((vx0, vy0, vx1, vy1)).resize((sw, sh), Image.LANCZOS)

        gap = 6
        hdr_h = 42
        card_w = max(sw * 2 + gap, 280)
        card = Image.new("RGB", (card_w, hdr_h + sh), (255, 255, 255))
        cd = ImageDraw.Draw(card)
        st = render_stats.get(bid, {})
        acc = st.get("ocr_acc", None)
        hdr_bg = (30, 62, 42) if (acc is None or acc >= 0.92) else (120, 35, 35)
        cd.rectangle([0, 0, card_w, hdr_h], fill=hdr_bg)

        t_str = f"{st['gen_s']:.1f}s" if "gen_s" in st else "cached"
        acc_str = f" acc={acc:.2f}" if acc is not None else ""
        seed_str = f" s={st['seed']}" if "seed" in st else ""
        cd.text((8, 4), f"{bid} ({t_str}{seed_str}{acc_str})", fill=(255, 230, 120), font=f_hdr)
        dst_s = (b.get("dst") or "")[:22]
        cd.text((8, 23), f"目标: {dst_s}", fill=(240, 245, 255), font=f_sm)

        card.paste(c_orig, (0, hdr_h))
        card.paste(c_edit, (sw + gap, hdr_h))
        # Divider line
        cd.line([(sw + gap // 2, hdr_h), (sw + gap // 2, hdr_h + sh)], fill=(255, 80, 80), width=2)
        cells.append(card)

    sheet = _pack_contact_sheet(cells, cols=2, pad=12)
    qa_path = os.path.join(work_dir, "03_qa_sheet.png")
    sheet.save(qa_path)
    return qa_path


# ---------------------------------------------------------------------------
# Manga OCR + BubbleSeg Backend (32.8 MB, ~150 ms, default) & Fallback Helpers
# ---------------------------------------------------------------------------

def _resolve_manga_model_dir(explicit_dir: Optional[str] = None, models_dir: Optional[str] = None) -> Optional[str]:
    """Locate directory containing manga_det.f32.gguf + manga_rec.f32.gguf + ppocrv6_dict.txt."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    py_root = os.path.dirname(pkg_dir)
    candidates: List[str] = []
    if explicit_dir:
        candidates.append(explicit_dir)
    for env_k in ("MANGA_MODEL_DIR", "MANGA_OCR_MODEL_DIR"):
        v = os.environ.get(env_k, "").strip()
        if v:
            candidates.append(v)
    if models_dir:
        candidates.append(os.path.join(models_dir, "manga"))
    try:
        from .pipeline import default_models_dir
        candidates.append(os.path.join(default_models_dir(), "manga"))
    except Exception:
        pass
    # Bundled portable runtime layout: runtime/python/qwen_image21_vt -> runtime/models/manga
    candidates.append(os.path.join(os.path.dirname(py_root), "models", "manga"))
    candidates.append(os.path.join(os.path.dirname(os.path.dirname(py_root)), "models", "manga"))
    # Dev repo layout: example/python/qwen_image21_vt -> <repo>/model/manga
    candidates.append(os.path.join(os.path.dirname(os.path.dirname(py_root)), "model", "manga"))

    req = ("manga_det.f32.gguf", "manga_rec.f32.gguf", "ppocrv6_dict.txt")
    seen = set()
    for d in candidates:
        if not d:
            continue
        ad = os.path.abspath(d)
        if ad in seen:
            continue
        seen.add(ad)
        if all(os.path.isfile(os.path.join(ad, f)) for f in req):
            return ad
    return None


def _order_manga_lines(lines: List[dict], vertical: bool) -> List[dict]:
    """Manga reading order inside one box: vertical right->left top->bottom; horizontal top->bottom left->right."""
    if len(lines) <= 1:
        return list(lines)
    if vertical:
        ls = sorted(lines, key=lambda l: -l["bbox"][2])
        cols: List[List[dict]] = []
        for l in ls:
            placed = False
            for col in cols:
                cb = col[-1]["bbox"]
                ov = min(cb[2], l["bbox"][2]) - max(cb[0], l["bbox"][0])
                if ov > 0.4 * min(cb[2] - cb[0], l["bbox"][2] - l["bbox"][0]):
                    col.append(l)
                    placed = True
                    break
            if not placed:
                cols.append([l])
        out: List[dict] = []
        for col in cols:
            col.sort(key=lambda l: l["bbox"][1])
            out.extend(col)
        return out
    ls = sorted(lines, key=lambda l: l["bbox"][1])
    rows: List[List[dict]] = []
    for l in ls:
        placed = False
        for row in rows:
            rb = row[-1]["bbox"]
            ov = min(rb[3], l["bbox"][3]) - max(rb[1], l["bbox"][1])
            if ov > 0.4 * min(rb[3] - rb[1], l["bbox"][3] - l["bbox"][1]):
                row.append(l)
                placed = True
                break
        if not placed:
            rows.append([l])
    out = []
    for row in rows:
        row.sort(key=lambda l: l["bbox"][0])
        out.extend(row)
    return out


def _smart_join_text(parts: Sequence[str]) -> str:
    out = ""
    for p in parts:
        p = (p or "").strip()
        if not p:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            out += " "
        out += p
    return out


def _xy_reading_order(boxes: List[Tuple[float, float, float, float]]) -> List[int]:
    """Recursive XY-cut reading order: top->bottom tiers, then right->left columns."""
    def order(ids: List[int]) -> List[int]:
        if len(ids) <= 1:
            return ids
        ids_y = sorted(ids, key=lambda i: boxes[i][1])
        best = None
        max_y1 = boxes[ids_y[0]][3]
        for k in range(1, len(ids_y)):
            gap = boxes[ids_y[k]][1] - max_y1
            if gap > 0 and (best is None or gap > best[0]):
                best = (gap, k)
            max_y1 = max(max_y1, boxes[ids_y[k]][3])
        if best is not None:
            k = best[1]
            return order(ids_y[:k]) + order(ids_y[k:])
        ids_x = sorted(ids, key=lambda i: boxes[i][0])
        best = None
        max_x1 = boxes[ids_x[0]][2]
        for k in range(1, len(ids_x)):
            gap = boxes[ids_x[k]][0] - max_x1
            if gap > 0 and (best is None or gap > best[0]):
                best = (gap, k)
            max_x1 = max(max_x1, boxes[ids_x[k]][2])
        if best is not None:
            k = best[1]
            return order(ids_x[k:]) + order(ids_x[:k])
        return sorted(ids, key=lambda i: (boxes[i][1], -boxes[i][0]))
    return order(list(range(len(boxes))))


def _detect_boxes_manga(orig: Image.Image, manga_dir: str) -> List[dict]:
    """Fast (~150 ms) manga OCR + BubbleSeg auto-seeding tailored for box_edit.

    - Speech bubbles (BubbleSeg): merges all lines inside the same bubble into ONE tight text box.
    - Unframed text (bubble-less illustrations / SFX / captions): clusters only tightly-adjacent
      same-orientation lines (capped <= 460 px) so half-page illustrations never collapse into 1 giant box.
    """
    import threading
    import vulkantorch as mt
    from ocr_vt.manga_ocr import MangaOcr

    bgr = np.asarray(orig.convert("RGB"))[:, :, ::-1].copy()
    h, w = bgr.shape[:2]

    rt = mt.Runtime()
    dev = rt.gpu()
    ocr = MangaOcr(
        device=dev,
        runtime=rt,
        det_path=os.path.join(manga_dir, "manga_det.f32.gguf"),
        rec_path=os.path.join(manga_dir, "manga_rec.f32.gguf"),
        dict_path=os.path.join(manga_dir, "ppocrv6_dict.txt"),
    )

    bub_path = os.path.join(manga_dir, "bubble.f32.gguf")
    bub_items = []
    seg = None
    if os.path.isfile(bub_path):
        from manga_vt.bubble_seg import BubbleSeg
        if hasattr(rt, "create_stream"):
            bstream = rt.create_stream()
            seg = BubbleSeg(rt=rt, device=bstream.gpu(), stream=bstream, model_path=bub_path)
            holder = [None, None]
            def _run_bub():
                try:
                    holder[0] = seg.segment(bgr)
                except Exception as exc:
                    holder[1] = exc
            t_b = threading.Thread(target=_run_bub)
            t_b.start()
            recs = ocr.read_page(bgr)
            t_b.join()
            if holder[1] is not None:
                raise holder[1]
            bub_items = holder[0] or []
        else:
            recs = ocr.read_page(bgr)
            seg = BubbleSeg(rt=rt, device=dev, model_path=bub_path)
            bub_items = seg.segment(bgr)
    else:
        recs = ocr.read_page(bgr)

    del ocr, seg, rt
    gc.collect()

    lines: List[dict] = []
    for r in recs:
        q = np.asarray(r["box"], dtype=np.float32)
        bb = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
        lines.append({
            "bbox": bb,
            "text": (r.get("text") or "").strip(),
            "score": float(r.get("score", 0.0)),
            "conf": float(r.get("rec_score", 0.0)),
            "bubble": -1,
        })

    bubbles = [
        {"box": tuple(float(v) for v in it["box"]), "score": float(it["score"]), "mask": m}
        for it, m in bub_items
    ]

    # Assign lines to bubbles by mask overlap
    for l in lines:
        x0, y0, x1, y1 = [int(round(v)) for v in l["bbox"]]
        x0 = max(0, min(w - 1, x0)); x1 = max(x0 + 1, min(w, x1))
        y0 = max(0, min(h - 1, y0)); y1 = max(y0 + 1, min(h, y1))
        area = float((x1 - x0) * (y1 - y0))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        best, bi = 0.0, -1
        for i, b in enumerate(bubbles):
            bx = b["box"]
            if x1 <= bx[0] or x0 >= bx[2] or y1 <= bx[1] or y0 >= bx[3]:
                continue
            frac = float((b["mask"][y0:y1, x0:x1] > 0).sum()) / area
            if frac > best:
                best, bi = frac, i
        if bi >= 0 and (best >= 0.5 or (best >= 0.2 and bubbles[bi]["mask"][cy, cx] > 0)):
            l["bubble"] = bi

    raw_groups: List[dict] = []

    def _infer_vertical(ls: List[dict], box: Tuple[float, float, float, float]) -> bool:
        vt = sum(1 for l in ls if (l["bbox"][3] - l["bbox"][1]) > (l["bbox"][2] - l["bbox"][0]) * 1.2)
        hz = sum(1 for l in ls if (l["bbox"][2] - l["bbox"][0]) > (l["bbox"][3] - l["bbox"][1]) * 1.2)
        if vt > hz:
            return True
        if hz > vt:
            return False
        return (box[3] - box[1]) > (box[2] - box[0]) * 1.15

    # 1. Bubble regions: tight union of text lines inside each speech bubble
    for bi, b in enumerate(bubbles):
        if b["score"] < 0.30:
            continue
        assigned = [l for l in lines if l["bubble"] == bi]
        kept = [l for l in assigned if l["conf"] >= 0.40 and l["text"]]
        if not kept:
            continue
        if len(kept) == 1 and kept[0]["score"] < 0.55 and kept[0]["conf"] < 0.80:
            continue
        ux0 = min(l["bbox"][0] for l in kept)
        uy0 = min(l["bbox"][1] for l in kept)
        ux1 = max(l["bbox"][2] for l in kept)
        uy1 = max(l["bbox"][3] for l in kept)
        pad = max(4.0, min(10.0, 0.06 * min(ux1 - ux0, uy1 - uy0)))
        bx0, by0, bx1, by1 = b["box"]
        tx0 = max(0.0, max(bx0 - 4.0, ux0 - pad))
        ty0 = max(0.0, max(by0 - 4.0, uy0 - pad))
        tx1 = min(float(w), min(bx1 + 4.0, ux1 + pad))
        ty1 = min(float(h), min(by1 + 4.0, uy1 + pad))
        vert = _infer_vertical(kept, (tx0, ty0, tx1, ty1))
        ordered = _order_manga_lines(kept, vert)
        src = _smart_join_text([l["text"] for l in ordered])
        if src:
            raw_groups.append({
                "box": (tx0, ty0, tx1, ty1),
                "src": src,
                "vertical": vert,
                "kind": "bubble",
            })

    # 2. Unframed lines: conservative proximity clustering (never merges distant half-page annotations)
    page_min = min(h, w)
    unframed = []
    for l in lines:
        if l["bubble"] >= 0 or not l["text"] or l["conf"] < 0.40:
            continue
        bw = l["bbox"][2] - l["bbox"][0]
        bh = l["bbox"][3] - l["bbox"][1]
        if min(bw, bh) < 0.015 * page_min and l["score"] < 0.50:
            continue
        unframed.append(l)

    n = len(unframed)
    parent = list(range(n))
    comp_box = [list(l["bbox"]) for l in unframed]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _can_pair_unframed(a: dict, b: dict) -> bool:
        ax0, ay0, ax1, ay1 = a["bbox"]
        bx0, by0, bx1, by1 = b["bbox"]
        aw, ah = max(1.0, ax1 - ax0), max(1.0, ay1 - ay0)
        bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
        av = ah > aw * 1.15
        bv = bh > bw * 1.15
        ahz = aw > ah * 1.15
        bhz = bw > bh * 1.15
        if (av and bhz) or (ahz and bv):
            return False
        xgap = max(0.0, max(ax0, bx0) - min(ax1, bx1))
        ygap = max(0.0, max(ay0, by0) - min(ay1, by1))
        xov = min(ax1, bx1) - max(ax0, bx0)
        yov = min(ay1, by1) - max(ay0, by0)
        if av or bv:
            w_min, w_max = min(aw, bw), max(aw, bw)
            if w_max / w_min > 2.2:
                return False
            # Side-by-side vertical columns in the same phrase
            if xgap <= max(14.0, 0.85 * w_min) and yov >= 0.25 * min(ah, bh):
                return True
            # Split segments of the exact same vertical column
            if ygap <= max(12.0, 0.45 * w_min) and xov >= 0.50 * w_min:
                return True
            return False
        else:
            h_min, h_max = min(ah, bh), max(ah, bh)
            if h_max / h_min > 2.2:
                return False
            # Stacked horizontal lines in the same phrase
            if ygap <= max(14.0, 0.85 * h_min) and xov >= 0.25 * min(aw, bw):
                return True
            # Split segments of the exact same horizontal line
            if xgap <= max(12.0, 0.45 * h_min) and yov >= 0.50 * h_min:
                return True
            return False

    max_unframed_span = 460.0
    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            if not _can_pair_unframed(unframed[i], unframed[j]):
                continue
            bi, bj = comp_box[ri], comp_box[rj]
            ux0, uy0 = min(bi[0], bj[0]), min(bi[1], bj[1])
            ux1, uy1 = max(bi[2], bj[2]), max(bi[3], bj[3])
            if max(ux1 - ux0, uy1 - uy0) > max_unframed_span:
                continue
            parent[rj] = ri
            comp_box[ri] = [ux0, uy0, ux1, uy1]

    clusters: Dict[int, List[dict]] = {}
    for i, l in enumerate(unframed):
        clusters.setdefault(find(i), []).append(l)

    for grp in clusters.values():
        ux0 = min(l["bbox"][0] for l in grp)
        uy0 = min(l["bbox"][1] for l in grp)
        ux1 = max(l["bbox"][2] for l in grp)
        uy1 = max(l["bbox"][3] for l in grp)
        pad = 4.0
        box = (max(0.0, ux0 - pad), max(0.0, uy0 - pad), min(float(w), ux1 + pad), min(float(h), uy1 + pad))
        vert = _infer_vertical(grp, box)
        ordered = _order_manga_lines(grp, vert)
        src = _smart_join_text([l["text"] for l in ordered])
        if src:
            raw_groups.append({
                "box": box,
                "src": src,
                "vertical": vert,
                "kind": "unframed",
            })

    order = _xy_reading_order([g["box"] for g in raw_groups])
    out_boxes: List[dict] = []
    for idx, gi in enumerate(order):
        g = raw_groups[gi]
        out_boxes.append(_normalize_box_entry({
            "id": f"B{idx + 1:02d}",
            "box": list(g["box"]),
            "src": g["src"],
            "dst": "",
            "vertical": bool(g["vertical"]),
            "kind": g["kind"],
            "mode": "turbo",
            "crop_pad": 40,
            "mask_pad": 8,
            "feather": 8,
            "style_hint": "",
            "prompt": "",
            "enabled": True,
        }, idx, w, h))
    return out_boxes


def _verify_char_acc(ocr_txt: str, expected: str) -> float:
    """Fuzzy substring character match ratio (same semantics as tiled_edit.verify_blocks_acc)."""
    import re
    from difflib import SequenceMatcher
    clean = lambda s: re.sub(r"[\s\u3000.,。，、!！?？:：;；'\"“”‘’「」『』()（）【】\[\]~～\-—…·・]+", "", s or "")
    exp = clean(expected)
    if not exp:
        return 1.0
    got = clean(ocr_txt)
    if not got:
        return 0.0
    if exp in got:
        return 1.0
    m = len(exp)
    if len(got) <= m + 4:
        return SequenceMatcher(None, got, exp).ratio()
    best = 0.0
    win = m + 2
    for i in range(0, max(1, len(got) - m + 2)):
        r = SequenceMatcher(None, got[i:i + win], exp).ratio()
        if r > best:
            best = r
    return best


def _verify_boxes_manga(
    stitched: Image.Image,
    boxes: List[dict],
    only_ids: Optional[set],
    render_stats: Dict[str, dict],
    manga_dir: str,
) -> None:
    """Fast (~150 ms) Simplified-Chinese OCR readback verification using MangaOcr."""
    import vulkantorch as mt
    from ocr_vt.manga_ocr import MangaOcr

    bgr = np.asarray(stitched.convert("RGB"))[:, :, ::-1].copy()
    img_h, img_w = bgr.shape[:2]

    rt = mt.Runtime()
    ocr = MangaOcr(
        device=rt.gpu(),
        runtime=rt,
        det_path=os.path.join(manga_dir, "manga_det.f32.gguf"),
        rec_path=os.path.join(manga_dir, "manga_rec.f32.gguf"),
        dict_path=os.path.join(manga_dir, "ppocrv6_dict.txt"),
    )
    recs = ocr.read_page(bgr)
    page_lines = []
    for r in recs:
        q = np.asarray(r["box"], dtype=np.float32)
        bb = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
        page_lines.append({"bbox": bb, "text": (r.get("text") or "").strip()})

    for b in boxes:
        bid = b["id"]
        if not b.get("enabled", True) or not (b.get("dst") or "").strip():
            continue
        if only_ids is not None and bid not in only_ids:
            continue
        x0, y0, x1, y1 = b["box"]
        ex0, ey0, ex1, ey1 = x0 - 12, y0 - 12, x1 + 12, y1 + 12
        matched = []
        for l in page_lines:
            lx0, ly0, lx1, ly1 = l["bbox"]
            cx, cy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
            ix = max(0.0, min(ex1, lx1) - max(ex0, lx0))
            iy = max(0.0, min(ey1, ly1) - max(ey0, ly0))
            larea = max(1.0, (lx1 - lx0) * (ly1 - ly0))
            if (ex0 <= cx <= ex1 and ey0 <= cy <= ey1) or (ix * iy / larea >= 0.45):
                matched.append(l)

        # Fallback: cropped box readback if full-page scan missed a tiny/tight box
        if not matched:
            cx0, cy0 = max(0, x0 - 16), max(0, y0 - 16)
            cx1, cy1 = min(img_w, x1 + 16), min(img_h, y1 + 16)
            crop_bgr = bgr[cy0:cy1, cx0:cx1].copy()
            for r in ocr.read_page(crop_bgr):
                q = np.asarray(r["box"], dtype=np.float32)
                bb = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))
                matched.append({"bbox": bb, "text": (r.get("text") or "").strip()})

        ordered = _order_manga_lines(matched, bool(b.get("vertical", True)))
        ocr_txt = _smart_join_text([l["text"] for l in ordered])
        acc = _verify_char_acc(ocr_txt, b["dst"])
        render_stats.setdefault(bid, {})["ocr_txt"] = ocr_txt
        render_stats[bid]["ocr_acc"] = round(acc, 3)

    del ocr, rt
    gc.collect()


# ---------------------------------------------------------------------------
# Subcommands: init / mark / render / stitch
# ---------------------------------------------------------------------------

def cmd_init(args) -> dict:
    work_dir = os.path.abspath(args.work)
    os.makedirs(work_dir, exist_ok=True)
    img_path = os.path.abspath(args.image)
    orig = Image.open(img_path).convert("RGB")
    img_w, img_h = orig.size

    ocr_req = "none" if args.no_ocr else (args.ocr or "auto")
    ocr_backend = "none"
    boxes: List[dict] = []
    t_ocr = 0.0
    ocr_note = ""

    def _try_manga() -> bool:
        nonlocal boxes, t_ocr, ocr_backend, ocr_note
        mdir = _resolve_manga_model_dir(getattr(args, "manga_model_dir", None))
        if not mdir:
            ocr_note = "manga OCR models (manga_det/rec + ppocrv6_dict) not found."
            return False
        t0 = time.perf_counter()
        boxes = _detect_boxes_manga(orig, mdir)
        t_ocr = time.perf_counter() - t0
        ocr_backend = "manga"
        return True

    def _try_paddle() -> bool:
        nonlocal boxes, t_ocr, ocr_backend, ocr_note
        t0 = time.perf_counter()
        from .tiled_edit import detect_blocks_spotting, load_paddleocr_vl
        vl = load_paddleocr_vl()
        blocks = detect_blocks_spotting(orig, vl=vl)
        del vl
        gc.collect()
        t_ocr = time.perf_counter() - t0
        for idx, blk in enumerate(blocks):
            src_txt = "".join(blk.lines_src) if blk.vertical else " ".join(blk.lines_src)
            boxes.append(_normalize_box_entry({
                "id": f"B{idx + 1:02d}",
                "box": list(blk.box),
                "src": src_txt,
                "dst": "",
                "vertical": bool(blk.vertical),
                "plain": bool(blk.is_plain_printed),
                "mode": "turbo",
                "crop_pad": 40,
                "mask_pad": 8,
                "feather": 8,
                "style_hint": "",
                "prompt": "",
                "enabled": True,
            }, idx, img_w, img_h))
        ocr_backend = "paddle"
        return True

    if ocr_req in ("auto", "manga"):
        try:
            if not _try_manga() and ocr_req == "auto":
                try:
                    _try_paddle()
                except Exception as exc2:
                    ocr_note = f"{ocr_note} PaddleOCR-VL also unavailable ({exc2}); using pure visual coordinate grid."
                    print(f"[box_edit] {ocr_note}", file=sys.stderr, flush=True)
            elif ocr_backend == "none":
                print(f"[box_edit] {ocr_note}", file=sys.stderr, flush=True)
        except Exception as exc:
            if ocr_req == "auto":
                try:
                    _try_paddle()
                except Exception as exc2:
                    ocr_note = f"manga OCR failed ({exc}); PaddleOCR-VL unavailable ({exc2}); using pure visual coordinate grid."
                    print(f"[box_edit] {ocr_note}", file=sys.stderr, flush=True)
            else:
                ocr_note = f"manga OCR failed ({exc}); continuing with pure visual coordinate grid."
                print(f"[box_edit] {ocr_note}", file=sys.stderr, flush=True)
    elif ocr_req == "paddle":
        try:
            _try_paddle()
        except Exception as exc:
            ocr_note = f"PaddleOCR-VL unavailable ({exc}); continuing with pure visual coordinate grid."
            print(f"[box_edit] {ocr_note}", file=sys.stderr, flush=True)

    # Render 01_grid_overview.png with pixel rulers, grid, and auto-detected boxes
    ov = orig.copy()
    d = ImageDraw.Draw(ov)
    palette = [
        (235, 45, 45), (0, 145, 225), (220, 110, 0), (160, 40, 210),
        (0, 165, 85), (210, 30, 130),
    ]
    f_id = _load_font(max(15, int(min(img_w, img_h) * 0.016)), bold=True)
    for idx, b in enumerate(boxes):
        col = palette[idx % len(palette)]
        x0, y0, x1, y1 = b["box"]
        d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(255, 255, 255), width=5)
        d.rectangle([x0, y0, x1, y1], outline=col, width=3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=col, outline=(255, 255, 255), width=1)
        _text_halo(d, (x0 + 2, max(2, y0 - 18)), b["id"], fill=col, font=f_id, radius=2)

    grid_step = int(args.grid_step) if args.grid_step else (100 if max(img_w, img_h) <= 1600 else 200)
    grid_img, _, _ = _add_pixel_rulers(ov, 0, 0, 1.0, major_step=grid_step, minor_step=grid_step // 2, draw_grid=True)
    grid_path = os.path.join(work_dir, "01_grid_overview.png")
    grid_img.save(grid_path)

    sess = {
        "image_path": img_path,
        "image_size": [img_w, img_h],
        "render_stats": {},
    }
    _save_json(_session_path(work_dir), sess)
    _save_json(_boxes_path(work_dir), boxes)

    res = {
        "ok": True,
        "work_dir": work_dir,
        "image_path": img_path,
        "image_size": [img_w, img_h],
        "ocr_backend": ocr_backend,
        "ocr_s": round(t_ocr, 2),
        "grid_overview": grid_path,
        "boxes_json": _boxes_path(work_dir),
        "boxes": [{"id": b["id"], "box": b["box"], "src": b["src"], "vertical": b["vertical"], "kind": b.get("kind", "unknown")} for b in boxes],
    }
    if ocr_note:
        res["ocr_note"] = ocr_note
    return res


def cmd_mark(args) -> dict:
    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    orig = Image.open(sess["image_path"]).convert("RGB")
    img_w, img_h = orig.size

    src_boxes_path = os.path.abspath(args.boxes) if args.boxes else _boxes_path(work_dir)
    raw_boxes = _load_json(src_boxes_path)
    boxes = [_normalize_box_entry(b, i, img_w, img_h) for i, b in enumerate(raw_boxes)]
    _save_json(_boxes_path(work_dir), boxes)

    only_ids = set(x.strip() for x in args.ids.split(",") if x.strip()) if args.ids else None
    full_path, sheet_path = render_confirm_images(orig, boxes, work_dir, only_ids=only_ids)
    overlaps = _find_box_overlaps(boxes)

    return {
        "ok": True,
        "count": len(boxes),
        "overlaps": overlaps,
        "confirm_full": full_path,
        "confirm_sheet": sheet_path,
        "boxes_json": _boxes_path(work_dir),
        "boxes": [{"id": b["id"], "box": b["box"], "dst": b["dst"], "mode": b["mode"], "enabled": b["enabled"]} for b in boxes],
    }


def _stitch_all(orig: Image.Image, boxes: List[dict], work_dir: str, out_path: str) -> Image.Image:
    img_w, img_h = orig.size
    canvas = np.asarray(orig.convert("RGB"), dtype=np.float32).copy()
    box_dir = os.path.join(work_dir, "boxes")

    # Apply vector-mode boxes first if any
    vec_boxes = [b for b in boxes if b.get("enabled", True) and b.get("mode") == "vector" and (b.get("dst") or "").strip()]
    if vec_boxes:
        from .tiled_edit import TextBlock, render_plain_blocks_vector
        pil_cur = Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="RGB")
        tblocks = []
        for idx, b in enumerate(vec_boxes):
            x0, y0, x1, y1 = b["box"]
            dst_lines = b["dst"].splitlines() if "\n" in b["dst"] else [b["dst"]]
            # Sample outer border median for background color
            ring = []
            if y0 > 2: ring.append(canvas[max(0, y0 - 4):y0, x0:x1].reshape(-1, 3))
            if y1 < img_h - 2: ring.append(canvas[y1:min(img_h, y1 + 4), x0:x1].reshape(-1, 3))
            bg = tuple(int(v) for v in np.median(np.concatenate(ring, axis=0), axis=0)) if ring else (255, 255, 255)
            tblocks.append(TextBlock(
                id=idx,
                box=(x0, y0, x1, y1),
                line_boxes=[(x0, y0, x1, y1)],
                lines_src=[b.get("src", "")],
                vertical=bool(b.get("vertical", True)),
                is_plain_printed=True,
                bg_color=bg,
                fg_color=(18, 18, 18),
                dst_lines=dst_lines,
            ))
        pil_cur = render_plain_blocks_vector(pil_cur, tblocks)
        canvas = np.asarray(pil_cur, dtype=np.float32).copy()

    # Composite every Turbo/DiT edited crop strictly inside its confirmed text mask box!
    for b in boxes:
        if not b.get("enabled", True) or b.get("mode") == "vector":
            continue
        edit_path = os.path.join(box_dir, f"{b['id']}_edit.png")
        meta_path = os.path.join(box_dir, f"{b['id']}_meta.json")
        if not os.path.isfile(edit_path) or not os.path.isfile(meta_path):
            continue
        meta = _load_json(meta_path)
        crop_box = tuple(int(v) for v in meta["crop_box"])
        cx0, cy0, cx1, cy1 = crop_box
        cw, ch = cx1 - cx0, cy1 - cy0
        ed_pil = Image.open(edit_path).convert("RGB")
        if ed_pil.size != (cw, ch):
            ed_pil = ed_pil.resize((cw, ch), Image.LANCZOS)
        ed_arr = np.asarray(ed_pil, dtype=np.float32)
        _color_match_and_blend(
            canvas, ed_arr, crop_box, b["box"], img_w, img_h,
            mask_pad=int(b.get("mask_pad", 8)),
            feather=int(b.get("feather", 8)),
            poly=b.get("poly"),
        )

    out_img = Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="RGB")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_img.save(out_path)
    return out_img


def cmd_render(args) -> dict:
    from .pipeline import QwenImage21Pipeline, resolve_default_paths

    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    orig = Image.open(sess["image_path"]).convert("RGB")
    img_w, img_h = orig.size

    raw_boxes = _load_json(_boxes_path(work_dir))
    boxes = [_normalize_box_entry(b, i, img_w, img_h) for i, b in enumerate(raw_boxes)]
    _save_json(_boxes_path(work_dir), boxes)

    only_ids = set(x.strip() for x in args.ids.split(",") if x.strip()) if args.ids else None
    box_dir = os.path.join(work_dir, "boxes")
    os.makedirs(box_dir, exist_ok=True)

    to_run = []
    for b in boxes:
        if not b.get("enabled", True):
            continue
        if only_ids is not None and b["id"] not in only_ids:
            continue
        if b.get("mode") == "vector":
            continue
        dst = (b.get("dst") or "").strip()
        if not dst and not (b.get("prompt") or "").strip():
            continue
        if only_ids is None and not args.force and os.path.isfile(os.path.join(box_dir, f"{b['id']}_edit.png")):
            # Skip already rendered boxes unless --ids or --force
            continue
        to_run.append(b)

    render_stats: Dict[str, dict] = sess.get("render_stats", {})
    t_total0 = time.perf_counter()

    if to_run:
        use_turbo = not args.base
        dit_p, llm_p, mmp_p, vae_p = resolve_default_paths(args.models_dir, turbo=use_turbo)
        pipe = QwenImage21Pipeline(
            dit_p, llm_p, mmp_p, vae_p,
            f32acc=True, fa_f16acc=not args.fa_f32acc, keep_te_loaded=False,
        )
        n_steps = 8 if pipe.is_turbo else 25
        cache_mode = "none" if pipe.is_turbo else "fbcache"

        jobs = []
        job_meta = []
        max_res = min(int(args.tile_res), 512)
        for b in to_run:
            crop_box = _compute_crop_box(b["box"], img_w, img_h, int(b.get("crop_pad", 40)))
            cx0, cy0, cx1, cy1 = crop_box
            cw, ch = cx1 - cx0, cy1 - cy0
            crop_pil = orig.crop(crop_box)

            diag = math.sqrt(cw * ch)
            res = int(round(min(max(diag * 1.35, 384), max_res) / 32.0)) * 32
            res = max(384, min(max_res, res))

            prompt = build_box_prompt(b)
            seed = int(b.get("seed", args.seed)) if (args.ids is None and "seed" in b) else int(args.seed)
            jobs.append({
                "prompt": prompt,
                "images": [crop_pil],
                "resolution": res,
                "steps": n_steps,
                "cfg": 1.0,
                "seed": seed,
                "cache_mode": cache_mode,
                "cache_thresh": 0.18,
                "cache_interval": 3,
            })
            job_meta.append((b, crop_box, res, seed, prompt))

        def _log_sampled(idx: int, tinfo: dict):
            b_cur, _, res_cur, seed_cur, _ = job_meta[idx]
            print(
                f"  [{b_cur['id']}] res={res_cur} steps={n_steps} seed={seed_cur} "
                f"sample={tinfo.get('dit_sample_s', 0):.2f}s (te={tinfo.get('text_encode_s', 0):.2f}s) "
                f"dst={b_cur.get('dst','')!r}",
                file=sys.stderr, flush=True,
            )

        batch_out = pipe.generate_batch(jobs, on_sampled=_log_sampled)

        for (out_tile, tinfo), (b, crop_box, res, seed, prompt) in zip(batch_out, job_meta):
            bid = b["id"]
            dt = float(tinfo.get("total_s", 0.0))

            # Save active edit + numbered retry archive
            edit_path = os.path.join(box_dir, f"{bid}_edit.png")
            out_tile.save(edit_path)
            try_idx = 1
            while os.path.isfile(os.path.join(box_dir, f"{bid}_try{try_idx}.png")):
                try_idx += 1
            out_tile.save(os.path.join(box_dir, f"{bid}_try{try_idx}.png"))

            _save_json(os.path.join(box_dir, f"{bid}_meta.json"), {
                "id": bid,
                "box": b["box"],
                "crop_box": list(crop_box),
                "res": res,
                "seed": seed,
                "steps": n_steps,
                "turbo": pipe.is_turbo,
                "prompt": prompt,
                "gen_s": round(dt, 2),
                "try_idx": try_idx,
            })
            render_stats[bid] = {
                "gen_s": round(dt, 2),
                "sample_s": round(tinfo.get("dit_sample_s", 0.0), 2),
                "seed": seed,
                "res": res,
                "try_idx": try_idx,
            }

        del pipe
        gc.collect()

    out_path = os.path.abspath(args.out) if args.out else os.path.join(work_dir, "04_output.png")
    stitched = _stitch_all(orig, boxes, work_dir, out_path)

    # Optional OCR readback check (runs AFTER DiT is unloaded so VRAM stays super safe!)
    verify_backend = None
    if args.verify and getattr(args, "ocr", "auto") != "none":
        ocr_req = getattr(args, "ocr", "auto")
        done_verify = False
        if ocr_req in ("auto", "manga"):
            try:
                mdir = _resolve_manga_model_dir(getattr(args, "manga_model_dir", None), args.models_dir)
                if mdir:
                    _verify_boxes_manga(stitched, boxes, only_ids, render_stats, mdir)
                    verify_backend = "manga"
                    done_verify = True
                elif ocr_req == "manga":
                    print("[box_edit] --verify skipped (manga OCR models not found)", file=sys.stderr, flush=True)
            except Exception as exc:
                print(f"[box_edit] --verify manga OCR failed ({exc})", file=sys.stderr, flush=True)
        if not done_verify and ocr_req in ("auto", "paddle"):
            try:
                from .tiled_edit import load_paddleocr_vl, verify_blocks_acc
                vl = load_paddleocr_vl()
                for b in boxes:
                    bid = b["id"]
                    if not b.get("enabled", True) or not (b.get("dst") or "").strip():
                        continue
                    if only_ids is not None and bid not in only_ids:
                        continue
                    x0, y0, x1, y1 = b["box"]
                    crop_chk = stitched.crop((max(0, x0 - 16), max(0, y0 - 16), min(img_w, x1 + 16), min(img_h, y1 + 16)))
                    ocr_txt, _, _ = vl.read(crop_chk, prompt="OCR:", max_new_tokens=96)
                    acc = verify_blocks_acc(ocr_txt, [b["dst"]])
                    render_stats.setdefault(bid, {})["ocr_txt"] = ocr_txt
                    render_stats[bid]["ocr_acc"] = round(acc, 3)
                del vl
                gc.collect()
                verify_backend = "paddle"
            except Exception as exc:
                print(f"[box_edit] --verify skipped (OCR unavailable: {exc})", file=sys.stderr, flush=True)

    qa_path = render_qa_sheet(orig, stitched, boxes, render_stats, work_dir)
    sess["render_stats"] = render_stats
    sess["output_path"] = out_path
    _save_json(_session_path(work_dir), sess)

    return {
        "ok": True,
        "rendered_ids": [b["id"] for b in to_run],
        "total_s": round(time.perf_counter() - t_total0, 2),
        "qa_sheet": qa_path,
        "output": out_path,
        "stats": render_stats,
    }


def cmd_stitch(args) -> dict:
    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    orig = Image.open(sess["image_path"]).convert("RGB")
    img_w, img_h = orig.size

    raw_boxes = _load_json(_boxes_path(work_dir))
    boxes = [_normalize_box_entry(b, i, img_w, img_h) for i, b in enumerate(raw_boxes)]
    _save_json(_boxes_path(work_dir), boxes)

    out_path = os.path.abspath(args.out) if args.out else os.path.join(work_dir, "04_output.png")
    stitched = _stitch_all(orig, boxes, work_dir, out_path)
    qa_path = render_qa_sheet(orig, stitched, boxes, sess.get("render_stats", {}), work_dir)
    sess["output_path"] = out_path
    _save_json(_session_path(work_dir), sess)
    return {"ok": True, "output": out_path, "qa_sheet": qa_path}


def _get_current_output_path(work_dir: str, sess: dict, override: Optional[str] = None) -> str:
    if override:
        return os.path.abspath(override)
    p = sess.get("output_path")
    if p and os.path.isfile(p):
        return p
    return os.path.join(work_dir, "04_output.png")


def _push_history(work_dir: str, cur_path: str) -> Optional[str]:
    if not os.path.isfile(cur_path):
        return None
    hist_dir = os.path.join(work_dir, "history")
    os.makedirs(hist_dir, exist_ok=True)
    idx = 1
    while os.path.isfile(os.path.join(hist_dir, f"v{idx:02d}.png")):
        idx += 1
    snap = os.path.join(hist_dir, f"v{idx:02d}.png")
    Image.open(cur_path).save(snap)
    return snap


def cmd_inspect_out(args) -> dict:
    """Split current finished output into 4 overlapping high-res quadrants with pixel rulers.

    Lets a nearsighted VLM audit EVERY corner of the actual stitched page at crisp resolution
    (catches cross-box cuts, stray kana, seam artifacts, and font breaks that isolated box QA misses).
    """
    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    cur_path = _get_current_output_path(work_dir, sess, args.image)
    if not os.path.isfile(cur_path):
        raise FileNotFoundError(f"Output image not found: {cur_path}")
    img = Image.open(cur_path).convert("RGB")
    w, h = img.size

    ov = int(min(w, h) * 0.06)
    mx, my = w // 2, h // 2
    quads = [
        ("q1_TL", (0, 0, min(w, mx + ov), min(h, my + ov))),
        ("q2_TR", (max(0, mx - ov), 0, w, min(h, my + ov))),
        ("q3_BL", (0, max(0, my - ov), min(w, mx + ov), h)),
        ("q4_BR", (max(0, mx - ov), max(0, my - ov), w, h)),
    ]
    audit_dir = os.path.join(work_dir, "audit")
    os.makedirs(audit_dir, exist_ok=True)

    out_paths = {}
    step = 100 if max(w, h) <= 1800 else 200
    for name, (x0, y0, x1, y1) in quads:
        sub = img.crop((x0, y0, x1, y1))
        ruled, _, _ = _add_pixel_rulers(sub, x0, y0, 1.0, major_step=step, minor_step=step // 2, draw_grid=False)
        qp = os.path.join(audit_dir, f"{name}.png")
        ruled.save(qp)
        out_paths[name] = {"path": qp, "box": [x0, y0, x1, y1]}

    return {
        "ok": True,
        "inspected": cur_path,
        "image_size": [w, h],
        "quadrants": out_paths,
        "hint": "逐张检查 q1_TL..q4_BR，列出任何错字/切边/残余假名/字体断层，并用 `box_edit patch` 在当前成品上直接局部精修！",
    }


def cmd_patch(args) -> dict:
    """Gemini-App / Nano-Banana style iterative local edit ON TOP OF current `04_output.png`.

    Crops from the current finished canvas (preserving all previously accepted translations!),
    runs Qwen-Image-2.1-Turbo 8-step to fix a specific defect, snapshots history for rollback,
    blends seamlessly back onto `04_output.png`, and saves a zoomed [BEFORE | AFTER] diff image.
    """
    from .pipeline import QwenImage21Pipeline, resolve_default_paths

    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    cur_path = _get_current_output_path(work_dir, sess, args.target)
    if not os.path.isfile(cur_path):
        raise FileNotFoundError(f"Current output image not found: {cur_path}")

    cur_img = Image.open(cur_path).convert("RGB")
    img_w, img_h = cur_img.size

    x0, y0, x1, y1 = [int(round(float(v))) for v in args.box.split(",")]
    x0, x1 = max(0, min(x0, x1)), min(img_w, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(img_h, max(y0, y1))
    text_box = [x0, y0, x1, y1]
    crop_box = _compute_crop_box(text_box, img_w, img_h, int(args.crop_pad))
    cx0, cy0, cx1, cy1 = crop_box
    cw, ch = cx1 - cx0, cy1 - cy0

    snap_path = _push_history(work_dir, cur_path)
    crop_pil = cur_img.crop(crop_box)

    max_res = min(int(args.tile_res), 512)
    diag = math.sqrt(cw * ch)
    res = int(round(min(max(diag * 1.35, 384), max_res) / 32.0)) * 32
    res = max(384, min(max_res, res))

    use_turbo = not args.base
    dit_p, llm_p, mmp_p, vae_p = resolve_default_paths(args.models_dir, turbo=use_turbo)
    pipe = QwenImage21Pipeline(
        dit_p, llm_p, mmp_p, vae_p,
        f32acc=True, fa_f16acc=not args.fa_f32acc, keep_te_loaded=False,
    )
    n_steps = 8 if pipe.is_turbo else 25
    t0 = time.perf_counter()
    ed_pil, tinfo = pipe.generate(
        prompt=args.prompt,
        images=[crop_pil],
        resolution=res,
        steps=n_steps,
        cfg=1.0,
        seed=int(args.seed),
        cache_mode="none" if pipe.is_turbo else "fbcache",
    )
    dt = time.perf_counter() - t0
    del pipe
    gc.collect()

    if ed_pil.size != (cw, ch):
        ed_pil = ed_pil.resize((cw, ch), Image.LANCZOS)
    ed_arr = np.asarray(ed_pil.convert("RGB"), dtype=np.float32)

    canvas = np.asarray(cur_img, dtype=np.float32).copy()
    _color_match_and_blend(
        canvas, ed_arr, crop_box, text_box, img_w, img_h,
        mask_pad=int(args.mask_pad), feather=int(args.feather),
    )
    out_path = os.path.abspath(args.out) if args.out else cur_path
    new_img = Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="RGB")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    new_img.save(out_path)

    # Save zoomed [BEFORE | AFTER] patch comparison image
    patch_dir = os.path.join(work_dir, "patches")
    os.makedirs(patch_dir, exist_ok=True)
    pidx = 1
    while os.path.isfile(os.path.join(patch_dir, f"patch_{pidx:02d}_cmp.png")):
        pidx += 1
    vx0, vy0 = max(0, cx0 - 16), max(0, cy0 - 16)
    vx1, vy1 = min(img_w, cx1 + 16), min(img_h, cy1 + 16)
    vw, vh = vx1 - vx0, vy1 - vy0
    sc = min(2.2, max(1.0, 380.0 / max(vw, vh, 1)))
    sw, sh = int(round(vw * sc)), int(round(vh * sc))
    b_im = cur_img.crop((vx0, vy0, vx1, vy1)).resize((sw, sh), Image.LANCZOS)
    a_im = new_img.crop((vx0, vy0, vx1, vy1)).resize((sw, sh), Image.LANCZOS)
    cmp_im = Image.new("RGB", (sw * 2 + 8, sh + 34), (255, 255, 255))
    cd = ImageDraw.Draw(cmp_im)
    cd.rectangle([0, 0, cmp_im.width, 34], fill=(32, 46, 68))
    cd.text((8, 8), f"PATCH #{pidx:02d} box={text_box} seed={args.seed} ({dt:.1f}s) | LEFT=BEFORE  RIGHT=AFTER", fill=(255, 230, 120), font=_load_font(13, bold=True))
    cmp_im.paste(b_im, (0, 34))
    cmp_im.paste(a_im, (sw + 8, 34))
    cd.line([(sw + 4, 34), (sw + 4, cmp_im.height)], fill=(255, 70, 70), width=2)
    cmp_path = os.path.join(patch_dir, f"patch_{pidx:02d}_cmp.png")
    cmp_im.save(cmp_path)

    sess["output_path"] = out_path
    sess.setdefault("patches", []).append({
        "idx": pidx,
        "box": text_box,
        "crop_box": list(crop_box),
        "seed": int(args.seed),
        "prompt": args.prompt,
        "gen_s": round(dt, 2),
        "backup": snap_path,
        "cmp": cmp_path,
    })
    _save_json(_session_path(work_dir), sess)

    return {
        "ok": True,
        "patch_idx": pidx,
        "output": out_path,
        "backup": snap_path,
        "patch_cmp": cmp_path,
        "gen_s": round(dt, 2),
        "sample_s": round(tinfo.get("dit_sample_s", 0.0), 2),
    }


def cmd_rollback(args) -> dict:
    """Restore the most recent history snapshot into current output."""
    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    cur_path = _get_current_output_path(work_dir, sess, args.target)
    hist_dir = os.path.join(work_dir, "history")
    snaps = sorted(f for f in os.listdir(hist_dir) if f.endswith(".png")) if os.path.isdir(hist_dir) else []
    if not snaps:
        raise FileNotFoundError("No history snapshots available to rollback.")
    snap = os.path.join(hist_dir, snaps[-1])
    Image.open(snap).save(cur_path)
    os.remove(snap)
    return {"ok": True, "restored_from": snaps[-1], "output": cur_path}


def cmd_zoom(args) -> dict:
    """Quick 2-3x magnified crop with original-pixel rulers for reading tiny/blurry text."""
    work_dir = os.path.abspath(args.work)
    sess = _load_json(_session_path(work_dir))
    orig = Image.open(sess["image_path"]).convert("RGB")
    img_w, img_h = orig.size
    x0, y0, x1, y1 = [int(round(float(v))) for v in args.box.split(",")]
    x0, x1 = max(0, min(x0, x1)), min(img_w, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(img_h, max(y0, y1))
    vw, vh = max(8, x1 - x0), max(8, y1 - y0)
    scale = float(args.scale) if args.scale > 0 else min(3.0, max(1.0, 560.0 / max(vw, vh)))
    sub = orig.crop((x0, y0, x1, y1)).resize((int(round(vw * scale)), int(round(vh * scale))), Image.LANCZOS)
    step = 50 if max(vw, vh) <= 400 else 100
    ruled, _, _ = _add_pixel_rulers(sub, x0, y0, scale, major_step=step, minor_step=step // 2, draw_grid=True)
    out_path = os.path.abspath(args.out) if args.out else os.path.join(work_dir, f"zoom_{x0}_{y0}_{x1}_{y1}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ruled.save(out_path)
    return {"ok": True, "box": [x0, y0, x1, y1], "scale": round(scale, 2), "zoom_image": out_path}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Visual-Confirm Box Grounding + Per-Box Qwen-Image-2.1-Turbo Local Redraw Tool"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Init workspace, fast manga OCR+BubbleSeg auto-seeding & 01_grid_overview.png")
    p_init.add_argument("--image", required=True, help="Source manga image path")
    p_init.add_argument("--work", required=True, help="Session working directory")
    p_init.add_argument("--ocr", choices=["auto", "manga", "paddle", "none"], default="auto",
                        help="OCR backend (default: auto -> manga 32.8MB first, fallback paddle, else pure grid)")
    p_init.add_argument("--manga-model-dir", default=None, help="Optional explicit directory for manga OCR/bubble GGUFs")
    p_init.add_argument("--no-ocr", action="store_true", help="Alias for --ocr none (manual boxes only)")
    p_init.add_argument("--grid-step", type=int, default=0, help="Major grid spacing in px (default auto 100/200)")

    p_mark = sub.add_parser("mark", help="Draw red boxes + galgame-mcp crosshairs & zoomed confirm sheet")
    p_mark.add_argument("--work", required=True, help="Session working directory")
    p_mark.add_argument("--boxes", default=None, help="Optional path to boxes JSON (synced into work/boxes.json)")
    p_mark.add_argument("--ids", default=None, help="Optional comma-separated box IDs to include in confirm view")

    from .pipeline import default_models_dir
    def_models = default_models_dir()

    p_ren = sub.add_parser("render", help="Per-box Turbo 8-step local redraw + tight stitch + zoomed QA sheet")
    p_ren.add_argument("--work", required=True, help="Session working directory")
    p_ren.add_argument("--ids", default=None, help="Comma-separated box IDs to render/retry (default: all unrendered)")
    p_ren.add_argument("--force", action="store_true", help="Re-render even already-rendered boxes")
    p_ren.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    p_ren.add_argument("--tile-res", type=int, default=512, help="Max tile resolution (default 512, keep <=512)")
    p_ren.add_argument("--base", action="store_true", help="Use Base 25-step model instead of default Turbo 8-step")
    p_ren.add_argument("--fa-f32acc", action="store_true", help="Use F32 accumulation in FlashAttention")
    p_ren.add_argument("--verify", action="store_true", help="Run fast manga OCR (or paddle) readback verification after render")
    p_ren.add_argument("--ocr", choices=["auto", "manga", "paddle", "none"], default="auto",
                       help="OCR backend for --verify (default: auto -> manga first)")
    p_ren.add_argument("--manga-model-dir", default=None, help="Optional explicit directory for manga OCR GGUFs")
    p_ren.add_argument("--models-dir", default=def_models)
    p_ren.add_argument("--out", default=None, help="Override output PNG path (default: <work>/04_output.png)")

    p_st = sub.add_parser("stitch", help="Re-composite 04_output.png from saved per-box edits (0 GPU)")
    p_st.add_argument("--work", required=True, help="Session working directory")
    p_st.add_argument("--out", default=None, help="Override output PNG path")

    p_zm = sub.add_parser("zoom", help="Magnified crop with original-pixel rulers for reading blurry/small text")
    p_zm.add_argument("--work", required=True, help="Session working directory")
    p_zm.add_argument("--box", required=True, help="Crop box 'x0,y0,x1,y1' in original image pixels")
    p_zm.add_argument("--scale", type=float, default=0.0, help="Zoom factor (0 = auto up to 3x)")
    p_zm.add_argument("--out", default=None, help="Optional output PNG path")

    p_io = sub.add_parser("inspect-out", help="Split current output into 4 overlapping high-res quadrants with pixel rulers")
    p_io.add_argument("--work", required=True, help="Session working directory")
    p_io.add_argument("--image", default=None, help="Optional explicit output image path to audit")

    p_pa = sub.add_parser("patch", help="Iterative local Turbo edit ON TOP OF current output (Gemini-App / Nano-Banana loop)")
    p_pa.add_argument("--work", required=True, help="Session working directory")
    p_pa.add_argument("--box", required=True, help="Target defect box 'x0,y0,x1,y1' in original image pixels")
    p_pa.add_argument("--prompt", required=True, help="Focused Chinese edit prompt describing the exact local fix")
    p_pa.add_argument("--target", default=None, help="Current canvas image to patch (default: session output)")
    p_pa.add_argument("--out", default=None, help="Output path (default: overwrite target after saving history backup)")
    p_pa.add_argument("--seed", type=int, default=42, help="Random seed")
    p_pa.add_argument("--tile-res", type=int, default=512, help="Max tile resolution (default 512)")
    p_pa.add_argument("--crop-pad", type=int, default=48, help="Context padding around box (default 48)")
    p_pa.add_argument("--mask-pad", type=int, default=2, help="Mask padding around box (default 2)")
    p_pa.add_argument("--feather", type=int, default=8, help="Feather radius (default 8)")
    p_pa.add_argument("--base", action="store_true", help="Use Base 25-step model instead of default Turbo 8-step")
    p_pa.add_argument("--fa-f32acc", action="store_true", help="Use F32 accumulation in FlashAttention")
    p_pa.add_argument("--models-dir", default=def_models)

    p_rb = sub.add_parser("rollback", help="Undo the most recent `patch` from history snapshot")
    p_rb.add_argument("--work", required=True, help="Session working directory")
    p_rb.add_argument("--target", default=None, help="Target output path to restore")

    args = ap.parse_args(argv)
    if args.cmd == "init":
        res = cmd_init(args)
    elif args.cmd == "mark":
        res = cmd_mark(args)
    elif args.cmd == "render":
        res = cmd_render(args)
    elif args.cmd == "stitch":
        res = cmd_stitch(args)
    elif args.cmd == "zoom":
        res = cmd_zoom(args)
    elif args.cmd == "inspect-out":
        res = cmd_inspect_out(args)
    elif args.cmd == "patch":
        res = cmd_patch(args)
    elif args.cmd == "rollback":
        res = cmd_rollback(args)
    else:
        ap.error(f"Unknown command {args.cmd}")
        return
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
