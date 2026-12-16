"""PyQt6 desktop UI for the manga translator (single page).

    python example/python/manga_vt/app.py

Top bar: open / paste / translate page / re-typeset / save / settings.
Left: original with region boxes (click a box to select a row).
Right: translated preview.
Bottom: editable region table (source, translation, skip).
Settings (api_base / api_key / model / temperature / lang / font) are stored in
config.json next to the exe (frozen) or repo root (dev); see manga_vt/_paths.py.
"""
import json
import os
import queue
import sys
import time
import traceback

if __package__ in (None, ""):  # allow: python example/python/manga_vt/app.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "manga_vt"
    if "manga_vt" not in sys.modules:
        import manga_vt  # noqa: F401

import cv2
import numpy as np

from PyQt6.QtCore import Qt, QPoint, QRect, QSize, QThread, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QImage, QPainter, QColor, QPen, QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog, QMessageBox,
    QHBoxLayout, QVBoxLayout, QSplitter, QTableWidget, QTableWidgetItem, QHeaderView,
    QDialog, QFormLayout, QLineEdit, QDoubleSpinBox, QComboBox, QScrollArea, QStatusBar,
    QAbstractItemView, QCheckBox,
)

from manga_vt import _paths
from manga_vt.pipeline import MangaTranslator
from manga_vt.translate import Translator, env_ref_name, expand_env_ref

# Environment variables override config.json when set (an empty config.json is fine).
ENV_API = {
    "api_base": "OPENAI_BASE_URL",
    "api_key": "OPENAI_API_KEY",
    "model": "OPENAI_MODEL",
}


def resolve_setting(cfg, key):
    """Return (value, source).  Precedence: environment variable > config.json
    (a config.json value that is itself an env reference like "${DSKEY}" is
    expanded when the env variable exists)."""
    env = ENV_API.get(key)
    if env:
        val = os.environ.get(env, "").strip()
        if val:
            return val, f"环境变量 {env}"
    raw = cfg.get(key, "")
    name = env_ref_name(raw)
    val = (expand_env_ref(raw) if name is not None else str(raw or "")).strip()
    if val:
        src = (f"环境变量 {name}" if name is not None else "config.json")
        return val, src
    return "", ("环境变量 " + env + " 未设置" if env else "未配置")


def effective_setting(cfg, key):
    return resolve_setting(cfg, key)[0]


# --------------------------------------------------------------------------- utils


def bgr_to_qimage(bgr):
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def qimage_to_bgr(qimg):
    qimg = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    ptr.setsize(qimg.sizeInBytes())
    arr = np.frombuffer(ptr, np.uint8).reshape((h, qimg.bytesPerLine()))[:, :w]
    return np.ascontiguousarray(arr[:, :, ::-1])


def load_config():
    path = _paths.config_path()
    cfg = {}
    if path and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}
    return cfg, path


def save_config(cfg, path):
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
    except Exception as e:
        QMessageBox.warning(None, "配置保存失败", str(e))


# --------------------------------------------------------------------------- widgets


class ImageView(QWidget):
    """Scaled image preview with optional region rectangles; click selects."""

    clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 300)
        self.setMouseTracking(False)
        self._img = None
        self._boxes = []        # list of (id, (x0,y0,x1,y1), color)
        self._selected = -1
        self._fit = (0, 0, 1.0)  # offset x, y, scale

    def set_image(self, qimg):
        self._img = qimg
        self.update()

    def set_boxes(self, boxes, selected=-1):
        self._boxes = boxes
        self._selected = selected
        self.update()

    def _scale(self):
        if self._img is None or self._img.isNull():
            return 0, 0, 1.0
        iw, ih = self._img.width(), self._img.height()
        ww, wh = max(1, self.width()), max(1, self.height())
        s = min(ww / iw, wh / ih)
        ox = (ww - iw * s) * 0.5
        oy = (wh - ih * s) * 0.5
        return ox, oy, s

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        if self._img is None or self._img.isNull():
            p.setPen(QColor(180, 180, 180))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "打开或粘贴一张漫画图片")
            return
        ox, oy, s = self._scale()
        self._fit = (ox, oy, s)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(QRect(int(ox), int(oy), int(self._img.width() * s),
                          int(self._img.height() * s)), self._img)
        for rid, box, color in self._boxes:
            sel = rid == self._selected
            pen = QPen(QColor(color), 3 if sel else 2)
            if sel:
                pen = QPen(QColor(255, 60, 60), 4)
            p.setPen(pen)
            x0 = ox + box[0] * s
            y0 = oy + box[1] * s
            x1 = ox + box[2] * s
            y1 = oy + box[3] * s
            p.drawRect(QRect(int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
            p.fillRect(QRect(int(x0), int(y0) - 18, 30, 18), QColor(0, 0, 0, 160))
            p.setPen(QColor(255, 255, 0))
            p.drawText(QPoint(int(x0) + 4, int(y0) - 4), str(rid))

    def mousePressEvent(self, ev):
        if self._img is None:
            return
        ox, oy, s = self._fit
        x = (ev.position().x() - ox) / s
        y = (ev.position().y() - oy) / s
        best, bid = None, -1
        for rid, box, _ in self._boxes:
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                area = (box[2] - box[0]) * (box[3] - box[1])
                if best is None or area < best:
                    best, bid = area, rid
        if bid >= 0:
            self.clicked.emit(bid)


class SettingsDialog(QDialog):
    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.cfg = dict(cfg)
        form = QFormLayout(self)
        self.base = QLineEdit(cfg.get("api_base", "https://api.openai.com/v1"))
        self.key = QLineEdit(cfg.get("api_key", ""))
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.model = QLineEdit(cfg.get("model", ""))
        eff_b, src_b = resolve_setting(cfg, "api_base")
        eff_k, src_k = resolve_setting(cfg, "api_key")
        eff_m, src_m = resolve_setting(cfg, "model")
        key_show = ("****" + eff_k[-4:]) if len(eff_k) >= 4 else ("(空)" if not eff_k else "****")
        env_tip = (
            "当前生效（环境变量 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL 优先于本文件）：\n"
            f"  base = {eff_b or '(空)'}  [{src_b}]\n"
            f"  key  = {key_show}  [{src_k}]\n"
            f"  model= {eff_m or '(空)'}  [{src_m}]\n"
            "config.json 里写 \"${ENV_NAME}\" 可引用环境变量；PowerShell 的 $VAR 普通变量不会传进来。")
        hint = QLabel(env_tip)
        hint.setWordWrap(True)
        form.addRow(hint)
        self.temp = QDoubleSpinBox()
        self.temp.setRange(0.0, 2.0)
        self.temp.setSingleStep(0.1)
        self.temp.setValue(float(cfg.get("temperature", 0.3)))
        self.lang = QComboBox()
        self.lang.addItem("简体中文", "zh")
        idx = self.lang.findData(cfg.get("lang", "zh"))
        self.lang.setCurrentIndex(max(0, idx))
        self.font_edit = QLineEdit(cfg.get("font", ""))
        self.font_edit.setPlaceholderText("留空 -> 使用随包 Noto Sans CJK SC")
        form.addRow("API Base", self.base)
        form.addRow("API Key", self.key)
        form.addRow("模型", self.model)
        form.addRow("温度", self.temp)
        form.addRow("目标语言", self.lang)
        form.addRow("字体文件", self.font_edit)
        btns = QHBoxLayout()
        ok = QPushButton("保存")
        cancel = QPushButton("取消")
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(ok)
        btns.addWidget(cancel)
        form.addRow(btns)

    def result_config(self):
        self.cfg["api_base"] = self.base.text().strip()
        self.cfg["api_key"] = self.key.text().strip()
        self.cfg["model"] = self.model.text().strip()
        self.cfg["temperature"] = float(self.temp.value())
        self.cfg["lang"] = self.lang.currentData()
        self.cfg["font"] = self.font_edit.text().strip()
        return self.cfg


# --------------------------------------------------------------------------- worker


class PipelineWorker(QThread):
    """Lives in its own thread; owns the MangaTranslator (Vulkan graphs stay
    on the thread that created them). Tasks run one at a time."""

    done = pyqtSignal(object)
    failed = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(self, font_path=None):
        super().__init__()
        self._q = queue.Queue()
        self._font_path = font_path or None
        self._tr = None
        self._initialized = False

    def submit(self, kind, payload):
        self._q.put((kind, payload))

    def stop(self):
        self._q.put((None, None))

    def run(self):
        try:
            self._tr = MangaTranslator(font_path=self._font_path)
            self.status.emit("模型已加载")
        except Exception:
            self.failed.emit("模型加载失败:\n" + traceback.format_exc())
            return
        while True:
            kind, payload = self._q.get()
            if kind is None:
                break
            try:
                if kind == "process":
                    bgr, translator, fake = payload
                    res = self._tr.process(bgr, translator=translator,
                                           fake_translate=fake,
                                           progress=lambda *a: None)
                elif kind == "rerender":
                    bgr, regions = payload
                    erased = self._tr.erase(bgr, regions)
                    out = self._tr.render(erased, regions)
                    res = {"image": out, "erased": erased, "regions": regions}
                else:
                    raise ValueError(kind)
                self.done.emit((kind, res))
            except Exception:
                self.failed.emit(traceback.format_exc())


# --------------------------------------------------------------------------- main window


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("漫画翻译 (vulkantorch)")
        self.resize(1500, 950)
        self.cfg, self.cfg_path = load_config()
        self.bgr = None
        self.result = None
        self.project_path = None
        self.worker = PipelineWorker(font_path=self.cfg.get("font") or None)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.busy = False
        self._build_ui()
        self.worker.start()
        self._refresh_translate_enabled()

    # -- ui ---------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        bar = QHBoxLayout()
        self.btn_open = QPushButton("打开图片")
        self.btn_paste = QPushButton("粘贴")
        self.btn_run = QPushButton("翻译本页")
        self.btn_retype = QPushButton("重新排版并刷新")
        self.btn_save = QPushButton("保存译图")
        self.btn_settings = QPushButton("设置...")
        for b in (self.btn_open, self.btn_paste, self.btn_run, self.btn_retype,
                  self.btn_save, self.btn_settings):
            bar.addWidget(b)
        bar.addStretch(1)
        self.chk_fake = QCheckBox("不翻译(仅排版测试)")
        bar.addWidget(self.chk_fake)
        root.addLayout(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.view_src = ImageView()
        self.view_out = ImageView()
        self.view_src.clicked.connect(self._select_region)
        split.addWidget(self.view_src)
        split.addWidget(self.view_out)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        root.addWidget(split, stretch=4)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["#", "类型", "原文", "译文（可编辑）", "跳过", "字号"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        root.addWidget(self.table, stretch=2)
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("就绪")

        self.btn_open.clicked.connect(self.open_image)
        self.btn_paste.clicked.connect(self.paste_image)
        self.btn_run.clicked.connect(self.run_translate)
        self.btn_retype.clicked.connect(self.rerender)
        self.btn_save.clicked.connect(self.save_image)
        self.btn_settings.clicked.connect(self.open_settings)

        # shortcuts
        a = QAction(self)
        a.setShortcut(QKeySequence("Ctrl+O"))
        a.triggered.connect(self.open_image)
        self.addAction(a)
        a2 = QAction(self)
        a2.setShortcut(QKeySequence("Ctrl+V"))
        a2.triggered.connect(self.paste_image)
        self.addAction(a2)
        a3 = QAction(self)
        a3.setShortcut(QKeySequence("Ctrl+S"))
        a3.triggered.connect(self.save_image)
        self.addAction(a3)

    # -- config -----------------------------------------------------------

    def _refresh_translate_enabled(self):
        self.btn_run.setEnabled(self.bgr is not None and not self.busy)

    def open_settings(self):
        dlg = SettingsDialog(self.cfg, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.cfg = dlg.result_config()
            save_config(self.cfg, self.cfg_path)
            self.statusBar().showMessage(f"设置已保存到 {self.cfg_path}；字体将在下次启动生效")

    def _make_translator(self):
        base = effective_setting(self.cfg, "api_base")
        model = effective_setting(self.cfg, "model")
        key = effective_setting(self.cfg, "api_key")
        if not (base and model):
            QMessageBox.information(
                self, "需要配置 API",
                "请在“设置...”里填写 API Base 和模型名称（OpenAI 兼容接口），"
                "或设置环境变量 OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY。")
            return None
        cache = os.path.join(os.path.dirname(os.path.abspath(self.cfg_path)),
                             "manga_translate_cache.json")
        return Translator(base, key, model,
                          temperature=float(self.cfg.get("temperature", 0.3)),
                          target_lang=self.cfg.get("lang", "zh"),
                          glossary=self.cfg.get("glossary") or {},
                          cache_path=cache)

    # -- image io ---------------------------------------------------------

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)")
        if not path:
            return
        try:
            data = np.fromfile(path, dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("无法解码图片")
        except Exception as e:
            QMessageBox.warning(self, "打开失败", str(e))
            return
        self.project_path = path
        self._set_image(bgr)

    def paste_image(self):
        qimg = QGuiApplication.clipboard().image()
        if qimg is None or qimg.isNull():
            self.statusBar().showMessage("剪贴板里没有图片")
            return
        self.project_path = None
        self._set_image(qimage_to_bgr(qimg))

    def _set_image(self, bgr):
        self.bgr = np.ascontiguousarray(bgr)
        self.result = None
        self.view_src.set_image(bgr_to_qimage(self.bgr))
        self.view_src.set_boxes([])
        self.view_out.set_image(None)
        self.table.setRowCount(0)
        self._refresh_translate_enabled()
        self.statusBar().showMessage(f"已加载 {self.bgr.shape[1]}x{self.bgr.shape[0]}")

    # -- actions ----------------------------------------------------------

    def run_translate(self):
        if self.bgr is None or self.busy:
            return
        fake = self.chk_fake.isChecked()
        translator = None
        if not fake:
            translator = self._make_translator()
            if translator is None:
                return
        self._set_busy(True, "识别 / 分组 / 翻译 / 消字 / 排版中...")
        self.worker.submit("process", (self.bgr.copy(), translator, fake))

    def rerender(self):
        if self.bgr is None or self.result is None or self.busy:
            return
        self._set_busy(True, "重新消字并排版...")
        self.worker.submit("rerender", (self.bgr.copy(), self.result["regions"]))

    def save_image(self):
        if self.result is None or self.result.get("image") is None:
            self.statusBar().showMessage("还没有可保存的译图")
            return
        default = "translated.png"
        if self.project_path:
            stem = os.path.splitext(os.path.basename(self.project_path))[0]
            default = os.path.join(os.path.dirname(os.path.abspath(self.project_path)),
                                   f"{stem}_translated.png")
        path, _ = QFileDialog.getSaveFileName(self, "保存译图", default,
                                              "PNG (*.png);;JPEG (*.jpg *.jpeg);;WebP (*.webp)")
        if not path:
            return
        ext = os.path.splitext(path)[1] or ".png"
        ok, buf = cv2.imencode(ext, self.result["image"])
        if not ok:
            QMessageBox.warning(self, "保存失败", "图片编码失败")
            return
        buf.tofile(path)
        self.statusBar().showMessage(f"已保存 {path}")

    def _set_busy(self, busy, msg=None):
        self.busy = busy
        for b in (self.btn_open, self.btn_paste, self.btn_run, self.btn_retype,
                  self.btn_save, self.btn_settings):
            b.setEnabled(not busy)
        self._refresh_translate_enabled()
        if msg:
            self.statusBar().showMessage(msg)

    # -- worker callbacks -------------------------------------------------

    def _on_done(self, payload):
        kind, res = payload
        self._set_busy(False)
        if kind == "process":
            self.result = res
            self.table.blockSignals(True)
            self.table.setRowCount(len(res["regions"]))
            for row, r in enumerate(res["regions"]):
                kind_s = ("气泡" if r.kind == "bubble" else "无框") + ("·竖" if r.vertical else "·横")
                it0 = QTableWidgetItem(str(r.id))
                it0.setFlags(it0.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it1 = QTableWidgetItem(kind_s)
                it1.setFlags(it1.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it2 = QTableWidgetItem(r.src)
                it2.setFlags(it2.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it3 = QTableWidgetItem(r.dst)
                it4 = QTableWidgetItem("")
                it4.setFlags((it4.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                             & ~Qt.ItemFlag.ItemIsEditable)
                it4.setCheckState(Qt.CheckState.Checked if r.skip else Qt.CheckState.Unchecked)
                it5 = QTableWidgetItem(str(r.font_size or ""))
                it5.setFlags(it5.flags() & ~Qt.ItemFlag.ItemIsEditable)
                for col, it in enumerate((it0, it1, it2, it3, it4, it5)):
                    self.table.setItem(row, col, it)
            self.table.blockSignals(False)
            self._update_previews()
            t = res.get("timings", {})
            self.statusBar().showMessage(
                f"完成：{len(res['regions'])} 个区域  " +
                "  ".join(f"{k} {v:.0f}ms" for k, v in t.items()))
        else:
            # rerender: keep regions (same objects), update images
            if self.result is not None:
                self.result["image"] = res["image"]
                self.result["erased"] = res["erased"]
            self._update_table_font_sizes()
            self._update_previews()
            self.statusBar().showMessage("重新排版完成")

    def _friendly_error(self, msg):
        key, key_src = resolve_setting(self.cfg, "api_key")
        base, base_src = resolve_setting(self.cfg, "api_base")
        model, model_src = resolve_setting(self.cfg, "model")
        tail = ("****" + key[-4:]) if len(key) >= 4 else ("(空)" if not key else "****")
        head = (f"当前生效配置：base={base or '(空)'} [{base_src}]，"
                f"key={tail} [{key_src}]，model={model or '(空)'} [{model_src}]\n\n")
        if "HTTP 401" in msg or "HTTP 403" in msg:
            return (
                "API 鉴权失败（401/403）。\n\n" + head +
                "请检查：\n"
                "1) API Key 是否正确：config.json 不会展开手写的 $VAR —— 要么直接填真实 key，"
                "要么写 \"${ENV_NAME}\" 并在启动 exe 前设置好环境变量（PowerShell 里 $VAR 普通变量"
                "不会传给 exe，需要 $env:VAR 或 setx）；\n"
                "2) API Base 与 Key 是否属于同一个服务商；\n"
                "3) 若在设置里填了 key，但系统里有旧的 OPENAI_API_KEY 环境变量，环境变量会优先。\n\n"
                "原始信息：\n" + msg[:1500])
        if "HTTP 400" in msg or "HTTP 404" in msg:
            return ("请求被拒绝（400/404），常见原因是模型名不存在或 API Base 写错。\n\n" + head +
                    "原始信息：\n" + msg[:1500])
        if "HTTP 402" in msg:
            return "余额不足（402）。\n\n" + head + "原始信息：\n" + msg[:1500]
        if "HTTP 429" in msg:
            return ("请求过于频繁或额度受限（429），稍后重试。\n\n" + head +
                    "原始信息：\n" + msg[:1500])
        return msg[:3000]

    def _on_failed(self, msg):
        self._set_busy(False)
        self.statusBar().showMessage("出错")
        QMessageBox.critical(self, "出错", self._friendly_error(msg))

    # -- table / preview sync ---------------------------------------------

    def _update_table_font_sizes(self):
        if self.result is None:
            return
        self.table.blockSignals(True)
        for row, r in enumerate(self.result["regions"]):
            it = self.table.item(row, 5)
            if it is not None:
                it.setText(str(r.font_size or ""))
        self.table.blockSignals(False)

    def _update_previews(self):
        if self.result is None:
            return
        regions = self.result["regions"]
        boxes = []
        for r in regions:
            color = "#2f9e44" if r.kind == "unframed" else "#3b82f6"
            if r.skip or not r.dst.strip():
                color = "#9ca3af"
            boxes.append((r.id, r.box, color))
        self.view_src.set_boxes(boxes, self._selected_id())
        self.view_out.set_image(bgr_to_qimage(self.result["image"]))

    def _selected_id(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return -1
        it = self.table.item(rows[0].row(), 0)
        try:
            return int(it.text())
        except Exception:
            return -1

    def _select_region(self, rid):
        if self.result is None:
            return
        for row, r in enumerate(self.result["regions"]):
            if r.id == rid:
                self.table.selectRow(row)
                break

    def _on_row_selected(self):
        if self.result is None:
            return
        self._update_previews()

    def _on_item_changed(self, item):
        if self.result is None:
            return
        row, col = item.row(), item.column()
        if row >= len(self.result["regions"]):
            return
        r = self.result["regions"][row]
        if col == 3:
            r.dst = item.text()
        elif col == 4:
            r.skip = item.checkState() == Qt.CheckState.Checked
        self._update_previews()

    def closeEvent(self, ev):
        self.worker.stop()
        self.worker.wait(15000)
        super().closeEvent(ev)


def selftest(paths):
    """Headless smoke test (used to verify the frozen build):
    MangaTranslator.exe --selftest in.png out.png"""
    if len(paths) < 2:
        return 2
    inp, outp = paths[0], paths[1]
    data = np.fromfile(inp, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return 3
    tr = MangaTranslator()
    res = tr.process(bgr, fake_translate=True)
    ok, buf = cv2.imencode(os.path.splitext(outp)[1] or ".png", res["image"])
    if not ok:
        return 4
    buf.tofile(outp)
    return 0


def main():
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        return selftest(sys.argv[i + 1:])
    app = QApplication(sys.argv)
    app.setApplicationName("MangaTranslator")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
