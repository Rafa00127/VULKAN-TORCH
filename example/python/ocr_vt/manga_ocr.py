"""PP-OCRv6-Manga inference on vulkan-torch (manga text detection + recognition).

Weights: `model/manga/manga_{det,rec}.f32.gguf` + `ppocrv6_dict.txt` (convert the
ONNX downloads with `tools/convert/convert_manga_ocr_to_gguf.py`).

The preprocessing/postprocessing is a faithful port of LinguaGacha's image skill
(`builtin/skills/image/scripts/ocr.py`, which runs the same ONNX models with
onnxruntime):

  detection   ratio-limited resize (long side 1280; tall pages use the
              sqrt(0.75*1280^2/area) budget), ImageNet normalization
              (mean [.485,.456,.406]*255 on BGR), DB prob map -> quads with
              threshold 0.15 / box 0.25 / unclip 1.4, 2x2 dilation, pyclipper offset
  recognition perspective-crop each quad, rotate vertical lines 90 deg CCW,
              resize height to 48 with dynamic width, (px/255-0.5)/0.5, CTC greedy
              decode over the dict (index 0 = blank, len(chars)+1 = space)

    ocr = MangaOcr()
    recs = ocr.read_page(bgr)          # [(box (4x2), text, score)...]
    text = ocr.read_crop(bgr, box)     # recognition only
"""
import os

import cv2
import numpy as np

import vulkantorch as mt

from ocr_vt import manga_det, manga_rec, postproc, weights

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_DIR = os.environ.get("MANGA_OCR_MODEL_DIR") or os.path.join(ROOT, "model", "manga")
DEFAULT_DET = os.path.join(DEFAULT_DIR, "manga_det.f32.gguf")
DEFAULT_REC = os.path.join(DEFAULT_DIR, "manga_rec.f32.gguf")
DEFAULT_DICT = os.path.join(DEFAULT_DIR, "ppocrv6_dict.txt")

# ---- detection pre/post (LinguaGacha builtin/skills/image/scripts/ocr.py) ----

_DETECTION_MEAN_255 = np.array([0.485, 0.456, 0.406], np.float32) * 255
_DETECTION_INV_STD_255 = 1.0 / (np.array([0.229, 0.224, 0.225], np.float32) * 255)
_DETECTION_MIN_SIZE = 3
_DETECTION_CANDIDATES = 1000
_IMAGE_SIDE = 1280
_IMAGE_THRESHOLD, _IMAGE_BOX_THRESHOLD, _IMAGE_UNCLIP = 0.15, 0.25, 1.4
_RECOGNITION_HEIGHT = 48


_DETECTION_MEAN_TUPLE = (0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0)
_DETECTION_INV_STD_CHW = (1.0 / (np.array([0.229, 0.224, 0.225], np.float32) * 255.0))[:, None, None]


def _detection_input(image, ratio):
    """按模型步长缩放并执行 ImageNet 原地融合归一化 (BGR uint8 -> [3,h,w])."""
    height, width = image.shape[:2]
    target_h = max(32, int(round(height * ratio / 32) * 32))
    target_w = max(32, int(round(width * ratio / 32) * 32))
    resized = cv2.resize(image, (target_w, target_h))
    blob = cv2.dnn.blobFromImage(resized, 1.0, mean=_DETECTION_MEAN_TUPLE, swapRB=False)[0]
    blob *= _DETECTION_INV_STD_CHW
    return blob


def image_detection_input(image):
    """按页面比例控制 1280 像素预算；超长页面不放大。"""
    height, width = image.shape[:2]
    if max(height, width) / min(height, width) > 2:
        ratio = min(1.0, (0.75 * _IMAGE_SIDE * _IMAGE_SIDE / (height * width)) ** 0.5)
    else:
        ratio = _IMAGE_SIDE / max(height, width)
    return _detection_input(image, ratio)


def _mini_box(contour):
    rect = cv2.minAreaRect(contour)
    points = sorted(cv2.boxPoints(rect).tolist(), key=lambda point: point[0])
    left = sorted(points[:2], key=lambda point: point[1])
    right = sorted(points[2:], key=lambda point: point[1])
    return np.array([left[0], right[0], right[1], left[1]], np.float32), min(rect[1])


def _clockwise(points):
    ordered = points[np.argsort(points[:, 0], kind="stable")]
    left = ordered[:2][np.argsort(ordered[:2, 1], kind="stable")]
    right = ordered[2:][np.argsort(ordered[2:, 1], kind="stable")]
    return np.array([left[0], right[0], right[1], left[1]], np.float32)


def _sort_boxes(boxes):
    if not boxes:
        return boxes
    by_y = sorted(boxes, key=lambda box: box[0, 1])
    lines = np.concatenate([[0], np.cumsum(np.diff([box[0, 1] for box in by_y]) >= 10)])
    return [by_y[i] for i in np.lexsort(([box[0, 0] for box in by_y], lines))]


def _detection_records(prediction, height, width, *, threshold, box_threshold, unclip_ratio):
    """DB 后处理同时保留文字主体框与外扩框。"""
    import pyclipper

    bitmap = cv2.dilate((prediction > threshold).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(bitmap * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    map_h, map_w = prediction.shape
    records = []
    for contour in contours[:_DETECTION_CANDIDATES]:
        points, side = _mini_box(contour)
        if side < _DETECTION_MIN_SIZE:
            continue
        x0, x1 = np.clip([int(np.floor(points[:, 0].min())), int(np.ceil(points[:, 0].max()))],
                         0, map_w - 1)
        y0, y1 = np.clip([int(np.floor(points[:, 1].min())), int(np.ceil(points[:, 1].max()))],
                         0, map_h - 1)
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(mask, (points - [x0, y0]).reshape(1, -1, 2).astype(np.int32), 1)
        score = cv2.mean(prediction[y0:y1 + 1, x0:x1 + 1], mask)[0]
        if score < box_threshold:
            continue
        perimeter = cv2.arcLength(points, True)
        if perimeter <= 0:
            continue
        distance = cv2.contourArea(points) * unclip_ratio / perimeter
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(points.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        executed = offset.Execute(distance)
        if not executed:
            continue
        largest = max(executed, key=lambda path: cv2.contourArea(np.array(path, np.float32)))
        expanded, side = _mini_box(np.array(largest, np.float32).reshape(-1, 1, 2))
        if side < _DETECTION_MIN_SIZE + 2:
            continue

        def project(source):
            box = np.empty_like(source)
            box[:, 0] = np.clip(np.round(source[:, 0] / map_w * width), 0, width - 1)
            box[:, 1] = np.clip(np.round(source[:, 1] / map_h * height), 0, height - 1)
            return _clockwise(box)

        box = project(expanded)
        core_box = project(points)
        edge_w = np.linalg.norm(box[0] - box[1])
        edge_h = np.linalg.norm(box[0] - box[3])
        if int(edge_w) > _DETECTION_MIN_SIZE and int(edge_h) > _DETECTION_MIN_SIZE:
            records.append(dict(box=box, coreBox=core_box, score=float(score)))
    ordered = _sort_boxes([record["box"] for record in records])
    by_box = {record["box"].tobytes(): record for record in records}
    return [by_box[box.tobytes()] for box in ordered]


def image_detection_records(prediction, height, width):
    return _detection_records(prediction, height, width, threshold=_IMAGE_THRESHOLD,
                              box_threshold=_IMAGE_BOX_THRESHOLD, unclip_ratio=_IMAGE_UNCLIP)


def recognition_input(image, points, *, vertical_ratio=1.0, bucket=0, return_width=False):
    """四点透视旋正 + 竖排转横 + 高 48 动态宽输入 -> float32 [3, 48, W].

    ``bucket`` rounds the input width up to a multiple of that many pixels with
    edge replication (so graph shapes repeat across lines with different widths);
    decode only the first ``rec_frames(target_width)`` CTC steps then."""
    quad = np.asarray(points, np.float32)
    width = round(max(float(np.linalg.norm(quad[0] - quad[1])),
                      float(np.linalg.norm(quad[2] - quad[3]))))
    height = round(max(float(np.linalg.norm(quad[0] - quad[3])),
                       float(np.linalg.norm(quad[1] - quad[2]))))
    if width < 2 or height < 2:
        return None
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(quad, target)
    crop = cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    if height > width * vertical_ratio:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        height, width = width, height
    target_width = max(16, round(_RECOGNITION_HEIGHT * width / height))
    resized = cv2.resize(crop, (target_width, _RECOGNITION_HEIGHT)).astype(np.float32)
    out = ((resized / 255 - 0.5) / 0.5).transpose(2, 0, 1)
    if bucket > 1:
        # Pad with 0.0 in the normalised domain: it extends the conv boundary
        # zero-padding, so the real frames stay close to the unpadded run.
        wb = ((target_width + bucket - 1) // bucket) * bucket
        if wb > target_width:
            out = np.pad(out, ((0, 0), (0, 0), (0, wb - target_width)), mode="constant")
    out = np.ascontiguousarray(out)
    if return_width:
        return out, target_width
    return out


def line_input(crop_bgr, *, bucket=0, return_width=False):
    """Already-cropped line image (BGR uint8 HWC) -> [3, 48, W] rec input."""
    h, w = crop_bgr.shape[:2]
    quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return recognition_input(crop_bgr, quad, bucket=bucket, return_width=return_width)


def rec_frames(width):
    """CTC time steps produced by a rec input of the given (unpadded) width:
    stem stride-2 convs (x2) and the head's avgpool(2, stride 2)."""
    s1 = (width + 1) // 2
    s3 = (s1 + 1) // 2
    return s3 // 2


_REC_BUCKET = 0  # width bucketing off: padding perturbs the last CTC frames
                 # (e.g. "チン" -> "チンン", lost "。"), not worth ~25% rec speed


class MangaOcr:
    def __init__(self, device=None, *, runtime=None, stream=None, model_dir=None, det_path=None,
                 rec_path=None, dict_path=None, shared_wdet=None, shared_wrec=None, chars=None):
        self.rt = stream or runtime or mt.Runtime()
        self.dev = device or self.rt.gpu()
        d = model_dir or DEFAULT_DIR
        self._det_path = det_path or os.path.join(d, "manga_det.f32.gguf")
        self._rec_path = rec_path or os.path.join(d, "manga_rec.f32.gguf")
        self._dict_path = dict_path or os.path.join(d, "ppocrv6_dict.txt")
        if shared_wdet is not None:
            self.wdet = shared_wdet
        else:
            if not os.path.isfile(self._det_path):
                raise FileNotFoundError(f"Manga OCR model not found: {self._det_path}")
            self.wdet = weights.Weights(self._det_path, self.dev)
        if shared_wrec is not None:
            self.wrec = shared_wrec
        else:
            if not os.path.isfile(self._rec_path):
                raise FileNotFoundError(f"Manga OCR model not found: {self._rec_path}")
            self.wrec = weights.Weights(self._rec_path, self.dev)
        if chars is not None:
            self.chars = chars
        else:
            if not os.path.isfile(self._dict_path):
                raise FileNotFoundError(f"Manga OCR model not found: {self._dict_path}")
            with open(self._dict_path, encoding="utf-8") as f:
                self.chars = f.read().splitlines()     # file has a trailing newline
        self._cache = {}

    def fork(self, stream):
        """Return a new MangaOcr bound to `stream`, sharing read-only GPU weights
        with an independent per-stream static graph cache."""
        clone = object.__new__(type(self))
        clone.rt = stream
        clone.dev = stream.gpu()
        clone._det_path = self._det_path
        clone._rec_path = self._rec_path
        clone._dict_path = self._dict_path
        clone.wdet = self.wdet
        clone.wrec = self.wrec
        clone.chars = self.chars
        clone._cache = {}
        return clone

    _CACHE_MAX = 24

    def _run(self, net, arr, dtype=np.float32):
        arr = np.ascontiguousarray(arr, np.float32)
        key = (net, arr.shape)
        if net == "det":
            fn, w = manga_det.forward, self.wdet
        elif net == "rec_ids":
            fn, w = manga_rec.forward_ids, self.wrec
        else:
            fn, w = manga_rec.forward, self.wrec

        ent = self._cache.get(key)
        if ent is not None:
            g, x, out, mem = ent
            g.upload_input(x, arr)
            g.compute_static()
            res = np.empty(list(out.shape), dtype)
            out.read_into(res)
            return res

        mem = mt.Memory(self.dev, arr.nbytes)
        x = mem.tensor(list(arr.shape), arr.tobytes())
        g = mt.Graph(self.rt, self.dev)
        g.enter()
        out = fn(x, w)
        out.mark_output()
        g.exit()

        # Static (gallocr) allocation + replay: allocate once, then only re-upload
        # inputs. The scheduler-alloc path (to_bytes() on an un-allocated graph) is
        # kept only as a fallback when the single-buffer allocation does not fit.
        try:
            g.alloc_static()
        except RuntimeError:
            return np.frombuffer(out.to_bytes(), dtype).reshape(list(out.shape))
        g.upload_input(x, arr)
        g.compute_static()
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (g, x, out, mem)
        res = np.empty(list(out.shape), dtype)
        out.read_into(res)
        return res

    # ---- public ---------------------------------------------------------------

    def detect(self, bgr):
        """BGR uint8 HWC -> list of dicts {box (4x2), coreBox, score} (image pixels)."""
        h, w = bgr.shape[:2]
        inp = image_detection_input(bgr)
        out = self._run("det", inp)
        prob = out[0] if out.ndim == 3 else out          # [H', W']
        return image_detection_records(prob, h, w)

    def _recog(self, prepared):
        """(prepared input, unpadded width) -> (text, confidence)."""
        if prepared is None:
            return "", 0.0
        inp, w0 = prepared
        probs = self._run("rec", inp)        # [T, n_classes] softmax
        t0 = rec_frames(w0)
        probs = probs[:t0]
        ids = probs.argmax(axis=1)
        keep = np.ones(len(ids), bool)
        keep[1:] = ids[1:] != ids[:-1]
        sel = keep & (ids != 0)
        conf = float(probs.max(axis=1)[sel].mean()) if sel.any() else 0.0
        return postproc.ctc_decode_ids(ids, self.chars), conf

    def read_crop(self, bgr, box):
        return self._recog(recognition_input(
            bgr, box, bucket=_REC_BUCKET, return_width=True))[0]

    def read_crop_conf(self, bgr, box):
        """(text, mean token confidence) for one quad."""
        return self._recog(recognition_input(
            bgr, box, bucket=_REC_BUCKET, return_width=True))

    def read_line(self, crop_bgr):
        """Already-cropped line (BGR uint8) -> text."""
        return self._recog(line_input(
            crop_bgr, bucket=_REC_BUCKET, return_width=True))[0]

    def read_page(self, bgr):
        """BGR uint8 page -> list of dicts {box, text, score, rec_score} in reading order."""
        out = []
        for rec in self.detect(bgr):
            text, conf = self._recog(recognition_input(
                bgr, rec["box"], bucket=_REC_BUCKET, return_width=True))
            out.append(dict(box=rec["box"], text=text, score=rec["score"],
                            rec_score=conf))
        return out
