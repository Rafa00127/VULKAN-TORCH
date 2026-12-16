"""Typesetting for the manga translator: font loading, horizontal wrapping and
vertical columns, font-size autofit, text colour choice, Pillow rendering.

The bundled font is Noto Sans CJK SC (SIL OFL 1.1, see assets/fonts/LICENSE.txt).
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import _paths

FONT_CANDIDATES = (
    "NotoSansCJKsc-Regular.otf",
    "NotoSansSC-Regular.otf",
    "NotoSansCJK-Regular.ttc",
)

# metrics (multiples of the font size)
LINE_HEIGHT_RATIO = 1.18     # horizontal line pitch
V_ADV_RATIO = 1.06           # vertical character pitch inside a column
COL_ADV_RATIO = 1.16         # horizontal pitch between vertical columns
MIN_FONT = 8
MAX_FONT = 160

# 中文/日文禁则: 不能出现在行/列首的标点，和不能出现在行/列尾的标点
NO_START = set("、。，．：；！？）］｝」』】〉》”’,.:;!?)]}…ー")
NO_END = set("（［｛「『【〈《“‘([{")
# 竖排时需要旋转 90° 的字符
V_ROTATE = set("ー—～~…‥")

DEFAULT_FILL = (0, 0, 0)


def find_font(font_path=None):
    if font_path and os.path.isfile(font_path):
        return font_path
    for name in FONT_CANDIDATES:
        p = os.path.join(_paths.font_dir(), name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"No CJK font found (looked in {_paths.font_dir()}); "
        f"pass font_path or set MANGA_FONT_DIR")


def pick_text_color(bgr, rect):
    """Light background -> near-black text, dark background -> white text."""
    x0, y0, x1, y1 = [int(round(v)) for v in rect]
    h, w = bgr.shape[:2]
    x0, x1 = max(0, min(w - 1, x0)), max(1, min(w, x1))
    y0, y1 = max(0, min(h - 1, y0)), max(1, min(h, y1))
    patch = bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return (0, 0, 0)
    gray = patch.mean(axis=2) if patch.ndim == 3 else patch
    # use the median of the brighter/darker half? median is robust to leftover ink
    med = float(np.median(gray))
    return (20, 20, 20) if med >= 118 else (250, 250, 250)


def _wrap_horizontal(text, font, max_w):
    lines = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        cur = ""
        for ch in para:
            cand = cur + ch
            if not cur or font.getlength(cand) <= max_w:
                cur = cand
                continue
            if ch in NO_START or cur[-1] in NO_END:
                # kinsoku: push out the last character together with the
                # punctuation so no line exceeds max_w (keeps fit monotone)
                if len(cur) > 1:
                    lines.append(cur[:-1])
                    cur = cur[-1] + ch
                else:
                    lines.append(cur)
                    cur = ch
            else:
                lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return lines


def _wrap_vertical(text, font, max_h):
    """Chars flow top->bottom; returns columns in reading order (right to left)."""
    s = font.size
    adv = s * V_ADV_RATIO
    per_col = max(1, int(max_h // adv))
    cols = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        cur = ""
        for ch in para:
            if len(cur) < per_col:
                cur += ch
                continue
            if ch in NO_START or cur[-1] in NO_END:
                if len(cur) > 1:
                    cols.append(cur[:-1])
                    cur = cur[-1] + ch
                else:
                    cols.append(cur)
                    cur = ch
            else:
                cols.append(cur)
                cur = ch
        if cur:
            cols.append(cur)
    return cols


class Layout:
    """Result of a fit: the chosen font size, text pieces and block metrics."""

    __slots__ = ("text", "font", "size", "vertical", "lines", "adv", "col_adv",
                 "block_w", "block_h")

    def __init__(self, text, font, vertical, lines, adv, col_adv, block_w, block_h):
        self.text = text
        self.font = font
        self.size = font.size
        self.vertical = vertical
        self.lines = lines          # horizontal: lines; vertical: columns (R->L)
        self.adv = adv              # horizontal: line pitch; vertical: char pitch
        self.col_adv = col_adv      # vertical only
        self.block_w = block_w
        self.block_h = block_h


class Typesetter:
    def __init__(self, font_path=None):
        self.font_path = find_font(font_path)
        self._fonts = {}

    def font(self, size):
        f = self._fonts.get(size)
        if f is None:
            f = ImageFont.truetype(self.font_path, size)
            self._fonts[size] = f
        return f

    # ---- layout -----------------------------------------------------------

    def _try_layout(self, text, size, vertical, max_w, max_h):
        font = self.font(size)
        if vertical:
            cols = _wrap_vertical(text, font, max_h)
            if not cols:
                return None
            adv = size * V_ADV_RATIO
            col_adv = size * COL_ADV_RATIO
            block_w = len(cols) * col_adv
            block_h = max(len(c) for c in cols) * adv
            if block_w <= max_w + 0.5 and block_h <= max_h + 0.5:
                return Layout(text, font, True, cols, adv, col_adv, block_w, block_h)
            return None
        lines = _wrap_horizontal(text, font, max_w)
        if not lines:
            return None
        line_h = size * LINE_HEIGHT_RATIO
        block_w = max(font.getlength(l) for l in lines)
        block_h = len(lines) * line_h
        if block_w <= max_w + 0.5 and block_h <= max_h + 0.5:
            return Layout(text, font, False, lines, line_h, 0.0, block_w, block_h)
        return None

    def fit(self, text, rect, vertical, *, rect_ok=None, min_size=MIN_FONT,
            max_size=MAX_FONT):
        """Largest font size whose layout fits ``rect`` (and optional ``rect_ok``
        callback on the centred block box); None if even min_size doesn't fit."""
        x0, y0, x1, y1 = rect
        rw, rh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5

        def feasible(size):
            lay = self._try_layout(text, size, vertical, rw, rh)
            if lay is None:
                return None
            if rect_ok is not None:
                bx = (cx - lay.block_w * 0.5, cy - lay.block_h * 0.5,
                      cx + lay.block_w * 0.5, cy + lay.block_h * 0.5)
                if not rect_ok(bx):
                    return None
            return lay

        hi = int(min(rw / COL_ADV_RATIO, rh / V_ADV_RATIO)) if vertical else \
            int(min(rh / LINE_HEIGHT_RATIO, rw))
        hi = min(max_size, max(min_size, hi))
        # feasibility is not strictly monotone in size (wrap column counts
        # jump), so scan downward and take the first size that fits
        for size in range(hi, min_size - 1, -1):
            lay = feasible(size)
            if lay is not None:
                return lay
        return None

    # ---- drawing ----------------------------------------------------------

    def _paste_rotated(self, img, ch, font, cx, cy, fill):
        bbox = font.getbbox(ch)
        w = max(4, bbox[2] - bbox[0] + 6)
        h = max(4, bbox[3] - bbox[1] + 6)
        side = max(w, h) + 4
        tmp = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        d.text((side / 2, side / 2), ch, font=font, fill=fill + (255,), anchor="mm")
        tmp = tmp.rotate(90)
        img.paste(tmp, (int(round(cx - side / 2)), int(round(cy - side / 2))), tmp)

    def render(self, img, rect, layout, fill=DEFAULT_FILL):
        """Draw ``layout`` centred in ``rect`` onto PIL RGB image ``img``."""
        draw = ImageDraw.Draw(img)
        x0, y0, x1, y1 = rect
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        font = layout.font
        if not layout.vertical:
            top = cy - layout.block_h * 0.5
            for i, line in enumerate(layout.lines):
                y = top + (i + 0.5) * layout.adv
                draw.text((cx, y), line, font=font, fill=fill, anchor="mm")
            return
        # vertical: columns right -> left
        right = cx + layout.block_w * 0.5
        top = cy - layout.block_h * 0.5
        for i, col in enumerate(layout.lines):
            x = right - (i + 0.5) * layout.col_adv
            for j, ch in enumerate(col):
                y = top + (j + 0.5) * layout.adv
                if ch in V_ROTATE:
                    self._paste_rotated(img, ch, font, x, y, fill)
                else:
                    draw.text((x, y), ch, font=font, fill=fill, anchor="mm")


def block_box(rect, layout):
    """Pixel bbox of the centred text block inside rect."""
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    return (cx - layout.block_w * 0.5, cy - layout.block_h * 0.5,
            cx + layout.block_w * 0.5, cy + layout.block_h * 0.5)
