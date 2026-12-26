"""Manga translation pipeline: scan -> group/order -> translate -> erase ->
typeset -> render.

All models run on vulkantorch (one shared Runtime/Device):
  ocr    ocr_vt.manga_ocr.MangaOcr   (PP-OCRv6-Manga det + rec)
  bubble manga_vt.bubble_seg.BubbleSeg (YOLO11n-seg, balloon)
  erase  solid fill (sampled background colour) or manga_vt.lama_inpaint.LamaInpaint
  type   manga_vt.typeset.Typesetter (Pillow + bundled Noto Sans CJK SC)

    tr = MangaTranslator()
    res = tr.process(bgr, translator=Translator(...))
    tr.render(tr.erase(bgr, regions), regions)     # re-typeset after edits
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

import vulkantorch as mt

from ocr_vt.manga_ocr import MangaOcr

from . import _paths
from .bubble_seg import BubbleSeg
from .lama_inpaint import LamaInpaint
from .typeset import Typesetter, block_box, pick_text_color

# ---- tuning ---------------------------------------------------------------
SOLID_BIN, SOLID_DIST, SOLID_COVERAGE = 8, 12, 0.80
RING_SOLID_COVERAGE = 0.85
INSET_RATIO, INSET_MIN, INSET_MAX = 0.008, 2, 6
CONTEXT_RATIO, CONTEXT_MIN, INPUT_EDGE = 0.35, 64, 1024
BUBBLE_SOLID_COVERAGE = 0.72
MIN_BUBBLE_SCORE = 0.30
MIN_LINE_CONF = 0.45          # rec confidence under this = junk
SUSPECT_SINGLE_BUBBLE_DET = 0.55
SUSPECT_SINGLE_BUBBLE_CONF = 0.80
SUSPECT_UNFRAMED_SHORT = 0.02  # of min(page w, h)
SUSPECT_UNFRAMED_DET = 0.55
BUBBLE_RECT_INSET = 0.04
BUBBLE_BLOCK_IN_MASK = 0.97


# ---- data -----------------------------------------------------------------


@dataclass
class Line:
    box: np.ndarray            # (4, 2) float32 quad in image pixels
    bbox: tuple                # (x0, y0, x1, y1) floats
    text: str
    score: float               # detector score
    conf: float                # recognizer confidence
    bubble: int = -1


@dataclass
class Bubble:
    box: tuple                 # (x0, y0, x1, y1) floats
    score: float
    mask: np.ndarray           # uint8 HxW, 0 / 255


@dataclass
class Region:
    id: int = 0
    kind: str = "bubble"       # "bubble" | "unframed"
    bubble: int = -1
    lines: list = field(default_factory=list)
    box: tuple = (0, 0, 0, 0)  # region bbox (bubble box or union of lines)
    rect: tuple = (0, 0, 0, 0)  # typeset rectangle (x0, y0, x1, y1)
    vertical: bool = False
    src: str = ""
    dst: str = ""
    skip: bool = False
    suspect: bool = False
    # filled by erase():
    erase_mask: Optional[np.ndarray] = None   # full-page uint8 0/255
    fill_color: Optional[tuple] = None        # BGR tuple for solid fill, or None
    # typeset info (for UI / debugging)
    font_size: int = 0
    # non-serialized references
    bubble_mask: Optional[np.ndarray] = field(default=None, repr=False)


# ---- geometry / grouping helpers ------------------------------------------


def _quad_bbox(q):
    q = np.asarray(q, np.float32)
    return (float(q[:, 0].min()), float(q[:, 1].min()),
            float(q[:, 0].max()), float(q[:, 1].max()))


def _union_bbox(boxes):
    a = np.asarray(boxes, np.float64)
    return (float(a[:, 0].min()), float(a[:, 1].min()),
            float(a[:, 2].max()), float(a[:, 3].max()))


def _expand_box(b, pad):
    return (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)


def _is_vertical(lines, box):
    vt = sum(1 for l in lines if (l.bbox[3] - l.bbox[1]) > (l.bbox[2] - l.bbox[0]) * 1.25)
    hz = sum(1 for l in lines if (l.bbox[2] - l.bbox[0]) > (l.bbox[3] - l.bbox[1]) * 1.25)
    if vt > hz:
        return True
    if hz > vt:
        return False
    bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    return bh > bw * 1.25


def _order_lines(lines, vertical):
    """Manga reading order inside one group: vertical = columns right->left and
    top->bottom inside each column; horizontal = rows top->bottom, left->right."""
    if vertical:
        ls = sorted(lines, key=lambda l: -l.bbox[2])
        cols = []
        for l in ls:
            placed = False
            for col in cols:
                cb = col[-1].bbox
                ov = min(cb[2], l.bbox[2]) - max(cb[0], l.bbox[0])
                if ov > 0.4 * min(cb[2] - cb[0], l.bbox[2] - l.bbox[0]):
                    col.append(l)
                    placed = True
                    break
            if not placed:
                cols.append([l])
        out = []
        for col in cols:
            col.sort(key=lambda l: l.bbox[1])
            out.extend(col)
        return out
    ls = sorted(lines, key=lambda l: l.bbox[1])
    rows = []
    for l in ls:
        placed = False
        for row in rows:
            rb = row[-1].bbox
            ov = min(rb[3], l.bbox[3]) - max(rb[1], l.bbox[1])
            if ov > 0.4 * min(rb[3] - rb[1], l.bbox[3] - l.bbox[1]):
                row.append(l)
                placed = True
                break
        if not placed:
            rows.append([l])
    out = []
    for row in rows:
        row.sort(key=lambda l: l.bbox[0])
        out.extend(row)
    return out


def _smart_join(parts):
    out = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            out += " "
        out += p
    return out


def _reading_order(boxes):
    """Recursive XY-cut reading order: top->bottom tiers first (horizontal
    cut at the largest clean gap), then right->left (vertical cut). Returns
    indices into ``boxes``."""
    def order(ids):
        if len(ids) <= 1:
            return ids
        # horizontal cut: sort by y0, sweep the largest clean gap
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
        # vertical cut: right side first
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


# ---- background analysis --------------------------------------------------


def _solid_color(bgr, sel_mask):
    """(coverage, BGR median colour) of the dominant colour bin inside sel_mask."""
    px = bgr[sel_mask > 0]
    if px.size == 0:
        return 0.0, None
    bins = (px // SOLID_BIN).astype(np.int64)
    keys = (bins[:, 0] << 10) | (bins[:, 1] << 5) | bins[:, 2]
    counts = np.bincount(keys)
    dom = int(np.argmax(counts))
    pix = px.astype(np.int16)
    seed = np.median(pix[keys == dom], axis=0)
    near = pix[np.max(np.abs(pix - seed), axis=1) <= SOLID_DIST]
    if near.size == 0:
        near = pix
    color = np.round(np.median(near, axis=0)).astype(np.uint8)
    cov = float(np.mean(
        np.max(np.abs(pix - color.astype(np.int16)), axis=1) <= SOLID_DIST))
    return cov, tuple(int(c) for c in color)


def _dist_in_mask(mask):
    """Euclidean distance to the mask boundary; the array border counts as
    outside (pad 1 zero first), so bubbles clipped by the page edge keep a
    margin instead of treating the cut as interior."""
    m = (mask > 0).astype(np.uint8)
    mp = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    mp[1:-1, 1:-1] = m
    return cv2.distanceTransform(mp, cv2.DIST_L2, 5)[1:-1, 1:-1]


# ---- pipeline -------------------------------------------------------------


class MangaTranslator:
    def __init__(self, *, runtime=None, device=None, model_dir=None, font_path=None,
                 load_lama=True, load_bubbles=True, load_ocr=True):
        self.rt = runtime or mt.Runtime()
        self.dev = device or self.rt.gpu()
        self.model_dir = model_dir or _paths.model_dir()
        self.typesetter = Typesetter(font_path)
        self._load_bubbles = load_bubbles
        self._load_lama = load_lama
        self._load_ocr = load_ocr
        self._ocr = None
        self._bubbles = None
        self._lama = None
        if load_ocr:
            self._init_ocr()
        if load_bubbles:
            self._init_bubbles()
        if load_lama:
            self._init_lama()

    # -- lazy model init ----------------------------------------------------

    def _init_ocr(self):
        if self._ocr is None:
            import os
            self._ocr = MangaOcr(device=self.dev, runtime=self.rt,
                                 det_path=os.path.join(self.model_dir, _paths.DET_GGUF),
                                 rec_path=os.path.join(self.model_dir, _paths.REC_GGUF),
                                 dict_path=os.path.join(self.model_dir, _paths.DICT_TXT))
        return self._ocr

    def _init_bubbles(self):
        if self._bubbles is None:
            import os
            stream = self.rt.create_stream() if hasattr(self.rt, "create_stream") else None
            self._bubbles = BubbleSeg(
                rt=self.rt, device=(stream.gpu() if stream is not None else self.dev),
                stream=stream,
                model_path=os.path.join(self.model_dir, _paths.BUBBLE_GGUF))
        return self._bubbles

    def _init_lama(self):
        if self._lama is None:
            import os
            self._lama = LamaInpaint(
                rt=self.rt, device=self.dev,
                model_path=os.path.join(self.model_dir, _paths.LAMA_GGUF))
        return self._lama

    @property
    def ocr(self):
        return self._init_ocr()

    @property
    def bubbles(self):
        return self._init_bubbles()

    @property
    def lama(self):
        return self._init_lama()

    # -- 1. scan ------------------------------------------------------------

    def scan(self, bgr):
        h, w = bgr.shape[:2]
        use_bub = bool(self._load_bubbles or self._bubbles)
        if use_bub and hasattr(self.rt, "create_stream"):
            # Run OCR (det+rec) and BubbleSeg concurrently on separate Vulkan queues
            bub_holder = [None, None]
            bub_seg = self.bubbles

            def _run_bub():
                try:
                    bub_holder[0] = bub_seg.segment(bgr)
                except Exception as exc:
                    bub_holder[1] = exc

            t_bub = threading.Thread(target=_run_bub)
            t_bub.start()
            recs = self.ocr.read_page(bgr)
            t_bub.join()
            if bub_holder[1] is not None:
                raise bub_holder[1]
            bub_items = bub_holder[0]
        else:
            recs = self.ocr.read_page(bgr)
            bub_items = self.bubbles.segment(bgr) if use_bub else []
        lines = [Line(box=np.asarray(r["box"], np.float32),
                      bbox=_quad_bbox(r["box"]),
                      text=r["text"],
                      score=float(r["score"]),
                      conf=float(r.get("rec_score", 0.0)))
                 for r in recs]
        bubbles = [Bubble(box=tuple(float(v) for v in it["box"]),
                          score=float(it["score"]),
                          mask=m) for it, m in bub_items]
        return lines, bubbles

    # -- 2. group / order ---------------------------------------------------

    def group(self, bgr, lines, bubbles):
        h, w = bgr.shape[:2]
        # assign each line to the bubble whose mask covers most of it
        for l in lines:
            x0, y0, x1, y1 = [int(round(v)) for v in l.bbox]
            x0 = max(0, min(w - 1, x0))
            x1 = max(x0 + 1, min(w, x1))
            y0 = max(0, min(h - 1, y0))
            y1 = max(y0 + 1, min(h, y1))
            area = float((x1 - x0) * (y1 - y0))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            best, bi = 0.0, -1
            for i, b in enumerate(bubbles):
                bx = b.box
                if x1 <= bx[0] or x0 >= bx[2] or y1 <= bx[1] or y0 >= bx[3]:
                    continue
                frac = float((b.mask[y0:y1, x0:x1] > 0).sum()) / area
                if frac > best:
                    best, bi = frac, i
            if bi >= 0 and (best >= 0.5 or (best >= 0.2 and bubbles[bi].mask[cy, cx] > 0)):
                l.bubble = bi

        regions = []
        # --- bubble regions ---
        for bi, b in enumerate(bubbles):
            if b.score < MIN_BUBBLE_SCORE:
                continue
            assigned = [l for l in lines if l.bubble == bi]
            kept = [l for l in assigned if l.conf >= MIN_LINE_CONF and l.text.strip()]
            if not kept:
                if assigned:
                    # all text inside was junk (e.g. mascot eyes/grass): skip bubble
                    pass
                continue
            if len(kept) == 1:
                l0 = kept[0]
                if l0.score < SUSPECT_SINGLE_BUBBLE_DET and l0.conf < SUSPECT_SINGLE_BUBBLE_CONF:
                    # single dubious line in a bubble-like blob (e.g. a mascot): skip
                    continue
            x0, y0, x1, y1 = b.box
            bw, bh = x1 - x0, y1 - y0
            vertical = _is_vertical(kept, b.box)
            ordered = _order_lines(kept, vertical)
            src = _smart_join([l.text for l in ordered])
            if not src:
                continue
            m = max(4, round(BUBBLE_RECT_INSET * min(bw, bh)))
            rect = (x0 + m, y0 + m, x1 - m, y1 - m)
            if rect[2] - rect[0] < 8 or rect[3] - rect[1] < 8:
                continue
            regions.append(Region(kind="bubble", bubble=bi, lines=ordered,
                                  box=b.box, rect=rect, vertical=vertical, src=src,
                                  bubble_mask=b.mask))
        # --- unframed lines ---
        unframed = [l for l in lines if l.bubble < 0 and l.text.strip()
                    and l.conf >= MIN_LINE_CONF]
        # drop obvious tiny detector junk outside bubbles
        page_min = min(h, w)
        kept_unframed = []
        for l in unframed:
            bw = l.bbox[2] - l.bbox[0]
            bh = l.bbox[3] - l.bbox[1]
            if min(bw, bh) < SUSPECT_UNFRAMED_SHORT * page_min and l.score < SUSPECT_UNFRAMED_DET:
                continue
            kept_unframed.append(l)
        unframed = kept_unframed
        # cluster nearby lines (connected components on gap distance)
        n = len(unframed)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        def gap(a, b):
            dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
            return (dx * dx + dy * dy) ** 0.5

        sizes = [min(l.bbox[2] - l.bbox[0], l.bbox[3] - l.bbox[1]) for l in unframed]
        for i in range(n):
            for j in range(i + 1, n):
                lim = max(10.0, 0.8 * max(sizes[i], sizes[j]))
                if gap(unframed[i].bbox, unframed[j].bbox) <= lim:
                    union(i, j)
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(unframed[i])
        for grp in groups.values():
            box = _union_bbox([l.bbox for l in grp])
            bw, bh = box[2] - box[0], box[3] - box[1]
            vertical = _is_vertical(grp, box)
            ordered = _order_lines(grp, vertical)
            src = _smart_join([l.text for l in ordered])
            if not src:
                continue
            pad = max(3, min(14, round(0.15 * min(bw, bh))))
            rect = _expand_box(box, pad)
            regions.append(Region(kind="unframed", bubble=-1, lines=ordered,
                                  box=box, rect=rect, vertical=vertical, src=src))

        # reading order across the page
        order = _reading_order([r.box for r in regions])
        regions = [regions[i] for i in order]
        for i, r in enumerate(regions, 1):
            r.id = i
        return regions

    # -- 3. translate -------------------------------------------------------

    def translate(self, regions, *, translator=None, fake_translate=False):
        todo = [r for r in regions if not r.skip and r.src.strip()]
        if fake_translate or translator is None:
            if translator is None and not fake_translate:
                raise ValueError("no translator given; pass translator= or fake_translate=True")
            for r in todo:
                r.dst = r.src
            return
        mapping = translator.translate([(r.id, r.src) for r in todo])
        for r in todo:
            r.dst = mapping.get(r.id, "")

    # -- 4. erase -----------------------------------------------------------

    def _bubble_inset_radius(self, b):
        bw, bh = b[2] - b[0], b[3] - b[1]
        return int(max(INSET_MIN, min(INSET_MAX, round(min(bw, bh) * INSET_RATIO))))

    def _unframed_roi(self, region, h, w):
        """ROI rect + local erase mask (dilated quads) + ring band for an unframed region."""
        bx = region.box
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        shorts = [min(l.bbox[2] - l.bbox[0], l.bbox[3] - l.bbox[1]) for l in region.lines]
        pad = int(max(3, min(14, round(0.30 * float(np.median(shorts))))))
        band = int(max(4, min(10, round(0.15 * min(bw, bh)))))
        rx0 = max(0, int(np.floor(bx[0])) - pad - band - 2)
        ry0 = max(0, int(np.floor(bx[1])) - pad - band - 2)
        rx1 = min(w, int(np.ceil(bx[2])) + pad + band + 2)
        ry1 = min(h, int(np.ceil(bx[3])) + pad + band + 2)
        m = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
        quads = [np.round(l.box - [rx0, ry0]).astype(np.int32) for l in region.lines]
        cv2.fillPoly(m, quads, 255)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        em = cv2.dilate(m, k)
        kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
        ring = cv2.dilate(em, kb)
        ring[em > 0] = 0
        return rx0, ry0, rx1, ry1, em, ring

    def lama_fill(self, bgr, mask):
        """Erase pixels where full-page mask>0 with LaMa."""
        return self._lama_patch(bgr, 0, 0, mask)

    def _extract_lama_crop(self, bgr, ox, oy, mask):
        """Build a (y0, y1, x0, x1, crop_s, sub_s, scale, ch, cw, sub_bool) descriptor
        for one LaMa region without copying the whole page."""
        h, w = bgr.shape[:2]
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return None
        my0, my1 = oy + int(ys.min()), oy + int(ys.max()) + 1
        mx0, mx1 = ox + int(xs.min()), ox + int(xs.max()) + 1
        margin = max(CONTEXT_MIN, round(max(my1 - my0, mx1 - mx0) * CONTEXT_RATIO))
        x0, y0 = max(0, mx0 - margin), max(0, my0 - margin)
        x1, y1 = min(w, mx1 + margin), min(h, my1 + margin)
        crop = bgr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        sub_full = np.zeros((ch, cw), np.uint8)
        ix0, iy0 = max(ox, x0), max(oy, y0)
        ix1, iy1 = min(ox + mask.shape[1], x1), min(oy + mask.shape[0], y1)
        if ix1 > ix0 and iy1 > iy0:
            sub_full[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = \
                mask[iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox]
        sub = sub_full > 0
        if not sub.any():
            return None
        scale = min(1.0, INPUT_EDGE / max(ch, cw))
        if scale < 1.0:
            sh, sw = max(1, round(ch * scale)), max(1, round(cw * scale))
            crop_s = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
            sub_s = (cv2.resize(sub.astype(np.float32), (sw, sh),
                                interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        else:
            crop_s, sub_s = crop, sub.astype(np.uint8)
        return (y0, y1, x0, x1, crop_s, sub_s, scale, ch, cw, sub)

    def _lama_patch(self, bgr, ox, oy, mask):
        """LaMa-inpaint pixels where local mask>0 (mask is aligned at page offset (ox, oy))."""
        job = self._extract_lama_crop(bgr, ox, oy, mask)
        if job is None:
            return bgr
        y0, y1, x0, x1, crop_s, sub_s, scale, ch, cw, sub = job
        patched = self.lama.inpaint(crop_s, sub_s)
        if scale < 1.0:
            patched = cv2.resize(patched, (cw, ch), interpolation=cv2.INTER_LINEAR)
        result = bgr.copy()
        dst = result[y0:y1, x0:x1]
        dst[sub] = patched[sub]
        return result

    def erase(self, bgr, regions):
        """Erase all regions that have a translation; returns a new BGR image.
        Solid-fill bubbles are filled immediately; LaMa regions are collected and
        dispatched together via ``inpaint_batch`` (atlas-packing small crops)."""
        h, w = bgr.shape[:2]
        out = bgr.copy()
        lama_jobs = []
        for r in regions:
            if r.skip or not r.dst.strip():
                r.erase_mask = None
                r.fill_color = None
                continue
            if r.kind == "bubble" and r.bubble_mask is not None:
                bx0, by0 = max(0, int(np.floor(r.box[0]))), max(0, int(np.floor(r.box[1])))
                bx1, by1 = min(w, int(np.ceil(r.box[2]))), min(h, int(np.ceil(r.box[3])))
                inset = self._bubble_inset_radius(r.box)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                              (2 * inset + 1, 2 * inset + 1))
                er = cv2.erode(r.bubble_mask[by0:by1, bx0:bx1], k)
                em = np.zeros((h, w), np.uint8)
                em[by0:by1, bx0:bx1] = er
                # text rectangle = largest rect (bubble inner aspect) centred on the
                # deepest interior point that stays ~fully inside the bubble mask
                dtr = _dist_in_mask(er)
                iy, ix = np.unravel_index(int(np.argmax(dtr)), dtr.shape)
                lcx, lcy = ix + 0.5, iy + 0.5
                cx, cy = bx0 + lcx, by0 + lcy
                rw, rh = r.rect[2] - r.rect[0], r.rect[3] - r.rect[1]
                ih, iw = er.shape
                integ = cv2.integral((er > 0).astype(np.uint8))

                def inside(s):
                    w, h = rw * s, rh * s
                    x0 = int(round(lcx - w * 0.5))
                    x1 = int(round(lcx + w * 0.5))
                    y0 = int(round(lcy - h * 0.5))
                    y1 = int(round(lcy + h * 0.5))
                    if x0 < 0 or y0 < 0 or x1 > iw or y1 > ih:
                        return False
                    if x1 - x0 < 4 or y1 - y0 < 4:
                        return x1 - x0 >= 2 and y1 - y0 >= 2
                    if bx0 + x0 < 0 or by0 + y0 < 0 or bx0 + x1 > w_page or by0 + y1 > h_page:
                        return False
                    total = (x1 - x0) * (y1 - y0)
                    got = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
                    return got >= 0.98 * total

                w_page, h_page = w, h
                lo, hi = 0.05, 1.0
                for _ in range(16):
                    mid = (lo + hi) * 0.5
                    if inside(mid):
                        lo = mid
                    else:
                        hi = mid
                ww, hh = rw * lo, rh * lo
                r.rect = (cx - ww * 0.5, cy - hh * 0.5, cx + ww * 0.5, cy + hh * 0.5)
                cov, color = _solid_color(bgr[by0:by1, bx0:bx1], er)
                r.erase_mask = em
                if cov >= BUBBLE_SOLID_COVERAGE:
                    r.fill_color = color
                    out[em > 0] = color
                else:
                    r.fill_color = None
                    job = self._extract_lama_crop(out, bx0, by0, er)
                    if job is not None:
                        lama_jobs.append(job)
                continue
            # unframed: union of dilated quads; background sampled on a band just
            # outside the erase mask, all inside a local ROI
            rx0, ry0, rx1, ry1, em, ring = self._unframed_roi(r, h, w)
            cov, color = _solid_color(bgr[ry0:ry1, rx0:rx1], ring)
            r.erase_mask = None
            if cov >= RING_SOLID_COVERAGE and color is not None:
                r.fill_color = color
                sub = out[ry0:ry1, rx0:rx1]
                sub[em > 0] = color
            else:
                r.fill_color = None
                job = self._extract_lama_crop(out, rx0, ry0, em)
                if job is not None:
                    lama_jobs.append(job)

        if lama_jobs:
            patched_list = self.lama.inpaint_batch([(j[4], j[5]) for j in lama_jobs])
            for job, patched in zip(lama_jobs, patched_list):
                y0, y1, x0, x1, _, _, scale, ch, cw, sub = job
                if scale < 1.0:
                    patched = cv2.resize(patched, (cw, ch), interpolation=cv2.INTER_LINEAR)
                dst = out[y0:y1, x0:x1]
                dst[sub] = patched[sub]
        return out

    # -- 5. typeset / render ------------------------------------------------

    def _fit_region(self, erased_bgr, r):
        text = r.dst.strip()
        if not text:
            return None
        rect = r.rect
        vertical = r.vertical
        lay = self.typesetter.fit(text, rect, vertical)
        if lay is None:
            lay = self.typesetter.fit(text, rect, not vertical)
            if lay is not None:
                r.vertical = not vertical
        if lay is None:
            lay = self.typesetter.fit(text, rect, vertical, min_size=5)
        if lay is None:
            lay = self.typesetter.fit(text, rect, not vertical, min_size=5)
            if lay is not None:
                r.vertical = not vertical
        return lay

    def render(self, erased_bgr, regions):
        """Draw every translated region onto erased_bgr; returns BGR uint8."""
        pil = Image.fromarray(np.ascontiguousarray(erased_bgr[:, :, ::-1]))
        for r in regions:
            if r.skip or not r.dst.strip():
                continue
            lay = self._fit_region(erased_bgr, r)
            if lay is None:
                continue
            r.font_size = lay.size
            bb = block_box(r.rect, lay)
            color = pick_text_color(erased_bgr, bb)
            self.typesetter.render(pil, r.rect, lay, fill=color)
        return np.ascontiguousarray(np.asarray(pil)[:, :, ::-1])

    # -- full pipeline ------------------------------------------------------

    def process(self, bgr, *, translator=None, fake_translate=False,
                progress=None):
        bgr = np.ascontiguousarray(bgr)
        timings = {}

        def tick(name, t0):
            timings[name] = round((time.perf_counter() - t0) * 1000.0, 1)

        t = time.perf_counter()
        lines, bubbles = self.scan(bgr)
        tick("scan", t)
        if progress:
            progress("scan", len(lines), len(bubbles))

        t = time.perf_counter()
        regions = self.group(bgr, lines, bubbles)
        tick("group", t)
        if progress:
            progress("group", len(regions), 0)

        t = time.perf_counter()
        self.translate(regions, translator=translator, fake_translate=fake_translate)
        tick("translate", t)
        if progress:
            progress("translate", len(regions), 0)

        t = time.perf_counter()
        erased = self.erase(bgr, regions)
        tick("erase", t)
        if progress:
            progress("erase", len(regions), 0)

        t = time.perf_counter()
        out = self.render(erased, regions)
        tick("typeset", t)
        if progress:
            progress("typeset", len(regions), 0)
        return {
            "image": out,
            "erased": erased,
            "regions": regions,
            "lines": lines,
            "bubbles": bubbles,
            "timings": timings,
        }
