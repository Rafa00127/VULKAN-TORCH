"""ACE Music Studio — PyQt6 GUI for ACE Music V1 Flash generation + SheetSage2 transcription.

One window, four tabs:
  1. 生成歌曲      caption/lyrics + every official generation parameter, ABC score editor
                   with semitone/octave transposition, plan/score preview and WAV output.
  2. 扒谱          SheetSage2 transcription (preset, overlap/lookahead, prompts, melody-only,
                   tensor exports) with an editable ABC result and a "send to generation" action.
  3. 模型管理      load/unload each weight bundle, "常驻载入权重" (keep weights between jobs),
                   and "扒谱时自动卸载音乐模型权重" (free VRAM before transcribing).
  4. 设置          model paths, defaults, license/about.

All Vulkan/model work runs on one persistent worker thread (ModelWorker) that owns
the vulkantorch Runtime and ModelManager, so graph/device state always stays on the
same thread. The UI thread only reads widgets and posts jobs.

Run:
    python -m acemusic_vt.gui
    or double-click this file directly (Windows .py association / py launcher)
"""
from __future__ import annotations

import json
import os
import queue
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    # Direct double-click / script execution: add the repo paths, then re-enter
    # through the package (relative imports only work in package context).
    _repo = Path(__file__).resolve().parents[3]
    _example = Path(__file__).resolve().parents[1]
    for _p in (str(_repo), str(_example)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    try:
        os.chdir(_repo)
        from acemusic_vt.gui import main as _gui_main

        raise SystemExit(_gui_main())
    except SystemExit:
        raise
    except BaseException:
        _text = traceback.format_exc()
        _log = _repo / "data" / "acemusic" / "gui_error.log"
        try:
            _log.parent.mkdir(parents=True, exist_ok=True)
            _log.write_text(_text, encoding="utf-8")
        except Exception:
            pass
        if sys.platform == "win32" and not os.environ.get("ACEMUSIC_GUI_SELFTEST"):
            try:
                import ctypes

                ctypes.windll.user32.MessageBoxW(
                    0,
                    "ACE Music Studio 启动失败：\n\n" + _text[-1500:] + f"\n\n详细日志: {_log}",
                    "ACE Music Studio",
                    0x10,
                )
            except Exception:
                pass
        raise SystemExit(1)

from PyQt6.QtCore import QSettings, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFont, QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QSlider,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from ._paths import DATA, DECODER_GGUF, DIT_GGUF, LM_GGUF, ROOT, setup
from .player import SAMPLE_RATE, StreamPlayer, preview_pcm_bytes

setup()
DATA_DIR = Path(DATA)

SAMPLERS = ("midpoint", "ab3", "euler", "euler16", "euler50")
LANGUAGES = ("", "en", "zh", "ja", "ko", "fr", "de", "es", "it", "pt", "ru")
# "指定调性" drop-down: 12 roots x major/minor (same spelling the model writes in the plan).
KEYSCALE_ROOTS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
KEYSCALES = tuple(f"{root} {mode}" for root in KEYSCALE_ROOTS for mode in ("major", "minor"))


# Value widgets that ignore the mouse wheel: scrolling the form with the cursor
# over a spin box / combo box / slider must never edit its value.  The ignored
# event is propagated by Qt to the parent scroll area, so the page still scrolls.
# Values stay editable by typing, the arrow keys, or the combo box popup.
class _SpinBox(QSpinBox):
    def wheelEvent(self, event):  # noqa: N802 - Qt override
        event.ignore()


class _DoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):  # noqa: N802 - Qt override
        event.ignore()


class _ComboBox(QComboBox):
    def wheelEvent(self, event):  # noqa: N802 - Qt override
        event.ignore()


class _Slider(QSlider):
    def wheelEvent(self, event):  # noqa: N802 - Qt override
        event.ignore()


def _fmt_time(seconds: float) -> str:
    """Playback clock: 0:07.3 / 3:28.0."""
    try:
        s = max(0.0, float(seconds))
    except (TypeError, ValueError):
        s = 0.0
    minutes = int(s // 60)
    return f"{minutes}:{s - minutes * 60:04.1f}"


STAGE_SAMPLING_EXAMPLE = (
    '{\n  "plan":  {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},\n'
    '  "abc":   {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},\n'
    '  "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50}\n}'
)


# ---------------------------------------------------------------------------
# worker thread: owns Runtime + ModelManager, executes jobs sequentially
# ---------------------------------------------------------------------------

class ModelWorker(QThread):
    sig_log = pyqtSignal(str, str)        # job_id, line
    sig_progress = pyqtSignal(str, int)   # job_id, 0..100
    sig_busy = pyqtSignal(str)            # job_id -> started
    sig_done = pyqtSignal(str, object)    # job_id, result
    sig_error = pyqtSignal(str, str)      # job_id, message
    sig_state = pyqtSignal(dict)          # model manager snapshot
    sig_audio = pyqtSignal(str, bytes)    # job_id, streaming preview Int16 PCM
    sig_stream = pyqtSignal(str, int, int)  # job_id, committed samples, target samples

    def __init__(self, paths: dict):
        super().__init__()
        self._queue: "queue.Queue" = queue.Queue()
        self._paths = dict(paths)
        self._paths_dirty = False
        self._manager = None
        self._current_job = ""
        self.resident = False
        self.auto_unload = True
        self.default_context = 4096

    # -- callbacks handed to the model code (worker thread) --
    def log(self, *args):
        text = " ".join(str(a) for a in args)
        for line in text.splitlines() or [""]:
            self.sig_log.emit(self._current_job, line)

    def progress(self, value):
        self.sig_progress.emit(self._current_job, int(value))

    # -- manager --
    def manager(self):
        if self._manager is None:
            import vulkantorch as vt
            from .models import ModelManager

            self.log("初始化 Vulkan 运行时…")
            rt = vt.Runtime()
            device = rt.gpu()
            self._manager = ModelManager(rt, device, resident=self.resident,
                                         auto_unload_music_for_transcribe=self.auto_unload,
                                         log=self.log, paths=self._paths)
            self.log(f"设备: {device.name()}")
        if self._paths_dirty:
            self._manager.paths.update(self._paths)
            self._paths_dirty = False
        self._manager.resident = bool(self.resident)
        self._manager.auto_unload_music_for_transcribe = bool(self.auto_unload)
        return self._manager

    def emit_state(self):
        m = self._manager
        if m is None:
            self.sig_state.emit({"loaded": [], "gib": 0.0, "device": "", "resident": self.resident,
                                 "auto_unload": self.auto_unload, "load_seconds": {}})
            return
        try:
            dev_name = m.device.name()
        except Exception:
            dev_name = str(m.device)
        self.sig_state.emit({
            "loaded": m.loaded_kinds(),
            "gib": m.loaded_gib(),
            "device": dev_name,
            "resident": m.resident,
            "auto_unload": m.auto_unload_music_for_transcribe,
            "load_seconds": dict(m.load_seconds),
        })

    # -- queue --
    def submit(self, job_id: str, fn, sticky: bool = False):
        self._queue.put((job_id, fn))

    def update_paths(self, paths: dict):
        # keep explicit None (e.g. sheetsage2_gguf cleared back to the default path)
        for key in ("lm_path", "dit_path", "decoder_path", "sheetsage2_gguf"):
            if key in paths:
                self._paths[key] = paths[key]
        self._paths_dirty = True

    def run(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                job_id, fn = item
                self._current_job = job_id
                self.sig_busy.emit(job_id)
                try:
                    result = fn(self)
                    self.sig_done.emit(job_id, result)
                except Exception as exc:  # noqa: BLE001
                    self.log(traceback.format_exc())
                    self.sig_error.emit(job_id, f"{type(exc).__name__}: {exc}")
                self._current_job = ""
                self.emit_state()
        except BaseException:  # noqa: BLE001
            self.sig_log.emit("worker", traceback.format_exc())
        finally:
            if self._manager is not None:
                try:
                    self._manager.close()
                except Exception:
                    pass

    def shutdown(self):
        self._queue.put(None)
        self.wait(8000)


# ---------------------------------------------------------------------------
# job functions (run on the worker thread)
# ---------------------------------------------------------------------------

def _job_state(w: ModelWorker):
    w.emit_state()
    return None


def _job_load(w: ModelWorker, kinds, context):
    mgr = w.manager()
    for kind in kinds:
        w.log(f"载入 {kind} …")
        if kind == "lm":
            mgr.load(kind, context=context)
        else:
            mgr.load(kind)
    return list(mgr.loaded_kinds())


def _job_unload(w: ModelWorker, kinds):
    mgr = w.manager()
    for kind in kinds:
        if mgr.unload(kind):
            w.log(f"已卸载 {kind}")
    return list(mgr.loaded_kinds())


def _job_generate(w: ModelWorker, p: dict):
    from . import audio_output
    from .cli import build_song

    mgr = w.manager()
    w.progress(0)
    result_holder = {}

    def log_fn(*args):
        w.log(*args)

    streaming = bool(p.get("streaming"))
    if streaming:
        w.log("流式输出：LM 写 token 的同时按 768 帧窗口渲染并试听（首窗 30.7s，之后每窗 +20.5s）")

    def emit_pcm(chunk, start_sample):
        w.sig_audio.emit("gen", preview_pcm_bytes(chunk))

    def emit_progress(committed_samples, target_samples):
        if target_samples > 0:
            w.progress(min(99, int(100 * committed_samples / target_samples)))
        w.sig_stream.emit("gen", int(committed_samples), int(target_samples))

    t0 = time.time()
    pcm, info = build_song(
        p["caption"], p["lyrics"],
        seed=p["seed"], duration=p["duration"], max_duration=p["max_duration"],
        abc=p["abc"], bpm=p["bpm"], keyscale=p["keyscale"], timesignature=p["timesignature"],
        language=p["language"], score=p["score"], sampling=p["sampling"], context=p["context"],
        steps=p["steps"], sampler=p["sampler"], verbose=False, manager=mgr, log_fn=log_fn,
        score_semitones=p["score_semitones"], score_octaves=p["score_octaves"],
        plan_caption=p.get("plan_caption"), plan_caption_prompt=bool(p.get("plan_caption_prompt")),
        streaming=streaming,
        on_pcm=emit_pcm if streaming else None,
        on_progress=emit_progress if streaming else None,
    )
    out_path = Path(p["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gain = audio_output.write_wav(pcm, out_path)
    elapsed = time.time() - t0
    w.progress(100)
    result_holder = {
        "out_path": str(out_path),
        "plan": info.get("plan") or "",
        "abc": info.get("abc") or "",
        "metadata": info.get("metadata") or {},
        "music_tokens": info.get("music_tokens", 0),
        "samples": info.get("samples", 0),
        "seconds": info.get("seconds", 0.0),
        "gain": float(gain),
        "elapsed": elapsed,
        "resident": mgr.resident,
        "streaming": bool(info.get("streaming")),
        "windows": len(info.get("windows") or []),
    }
    w.log(f"完成：{out_path}  ({result_holder['seconds']:.1f}s 音频, 用时 {elapsed:.1f}s)")
    return result_holder


def _job_transcribe(w: ModelWorker, p: dict):
    mgr = w.manager()
    w.progress(0)
    unloaded = mgr.before_transcribe()
    if unloaded:
        w.log("已为扒谱卸载音乐模型权重: " + ", ".join(unloaded))
    t0 = time.time()
    engine = mgr.load("sheetsage2")
    w.log("SheetSage2 权重已载入")

    def on_progress(event: dict):
        stage = event.get("stage")
        if stage == "encoding":
            i, n = int(event.get("window", 1)), int(event.get("windows", 1))
            w.progress(int(100 * (i - 1) / max(n, 1)))
            w.log(f"窗口 {i}/{n}：编码音频 (start {float(event.get('start', 0.0)):.1f}s)")
        elif stage == "decoding":
            i, n = int(event.get("window", 1)), int(event.get("windows", 1))
            w.progress(int(100 * ((i - 1) + 0.5) / max(n, 1)))
            w.log(f"窗口 {i}/{n}：解码 {event.get('tokens', 0)} tokens")
        elif stage == "notation":
            w.progress(95)
            w.log("生成 ABC / MIDI / 标注 …")
        elif stage == "complete":
            w.progress(99)

    try:
        result = engine.transcribe(
            p["audio"], output_dir=p["output_dir"] or None,
            prompts=tuple(p["prompts"]), preset=p["preset"],
            max_seconds=p["max_seconds"], overlap_seconds=p["overlap"], lookahead_seconds=p["lookahead"],
            melody_only=p["melody_only"],
            export_logits=p["export_logits"], export_scores=p["export_scores"],
            export_embeddings=p["export_embeddings"], output_hidden_states=p["all_layers"],
            progress=on_progress,
        )
    finally:
        if not mgr.resident:
            mgr.unload("sheetsage2")
        mgr.after_transcribe(unloaded)
    elapsed = time.time() - t0
    w.progress(100)
    summary = {
        "abc": result.get("abc") or "",
        "abc_error": result.get("abc_error"),
        "warnings": list(result.get("warnings") or []),
        "windows": [
            {"index": int(x.get("window_index", i)), "start": float(x.get("start", 0.0)),
             "end": float(x.get("end", 0.0)), "tokens": int(x.get("tokens", 0)),
             "prefix_tokens": int(x.get("prefix_tokens", 0))}
            for i, x in enumerate(result.get("windows") or [])
        ],
        "events": int(result.get("num_events") or 0),
        "vocal_notes": int(result.get("vocal_notes") or 0),
        "instrumental_notes": int(result.get("instrumental_notes") or 0),
        "duration_seconds": float(result.get("duration_seconds") or 0.0),
        "output_dir": str(p["output_dir"] or ""),
        "elapsed": elapsed,
    }
    w.log(f"扒谱完成：{summary['events']} 个事件, {summary['duration_seconds']:.1f}s, 用时 {elapsed:.1f}s")
    if summary["abc_error"]:
        w.log(f"ABC 不可用: {summary['abc_error']}")
    return summary


# ---------------------------------------------------------------------------
# small UI helpers
# ---------------------------------------------------------------------------

def _browse_file(parent, line_edit: QLineEdit, title: str, filt: str = "所有文件 (*.*)"):
    start = line_edit.text().strip() or str(ROOT)
    path, _ = QFileDialog.getOpenFileName(parent, title, start, filt)
    if path:
        line_edit.setText(path)


def _browse_dir(parent, line_edit: QLineEdit, title: str):
    start = line_edit.text().strip() or str(ROOT)
    path = QFileDialog.getExistingDirectory(parent, title, start)
    if path:
        line_edit.setText(path)


def _browse_save(parent, line_edit: QLineEdit, title: str, filt: str):
    start = line_edit.text().strip() or str(ROOT)
    path, _ = QFileDialog.getSaveFileName(parent, title, start, filt)
    if path:
        line_edit.setText(path)


def _scroll_wrap(widget: QWidget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    return area


def _mono_edit(placeholder: str = "", readonly: bool = False, lines: int = 0) -> QPlainTextEdit:
    edit = QPlainTextEdit()
    edit.setPlaceholderText(placeholder)
    edit.setReadOnly(readonly)
    edit.setFont(QFont("Consolas", 10))
    if lines:
        edit.setMinimumHeight(lines * 18)
    edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap if readonly else QPlainTextEdit.LineWrapMode.WidgetWidth)
    return edit


# ---------------------------------------------------------------------------
# Generate tab
# ---------------------------------------------------------------------------

class GenerateTab(QWidget):
    request_job = pyqtSignal(str, object)

    def __init__(self, main):
        super().__init__()
        self.main = main
        # playback progress (live streaming preview + replay of the saved WAV)
        self._generating = False
        self._stream_total = 0.0
        self._dragging = False
        self.last_out_path: str | None = None
        self.last_seconds = 0.0
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(100)
        self._play_timer.timeout.connect(self._poll_playback)
        self._build()

    def _build(self):
        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # ---------------- left form ----------------
        left = QWidget()
        form = QVBoxLayout(left)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(8)

        # text conditions
        g_text = QGroupBox("文本条件")
        v = QVBoxLayout(g_text)
        self.caption_edit = _mono_edit("描述歌曲风格、乐器、情绪、人声…（必填）", lines=3)
        v.addWidget(QLabel("Caption（必填，≤ 4096 字符与歌词合计）"))
        v.addWidget(self.caption_edit)
        pc_row = QHBoxLayout()
        pc_row.addWidget(QLabel("Plan Caption 覆盖（可选，防止 plan 改写发给 DiT 的描述）"))
        pc_row.addStretch(1)
        btn_copy_cap = QPushButton("复制主 Caption")
        btn_copy_cap.setToolTip("把上面的主 Caption 填入此处，锁定不让 LM plan 阶段改写")
        btn_copy_cap.clicked.connect(lambda: self.plan_caption_edit.setPlainText(self.caption_edit.toPlainText().strip()))
        btn_clear_pc = QPushButton("清空")
        btn_clear_pc.clicked.connect(lambda: self.plan_caption_edit.setPlainText(""))
        pc_row.addWidget(btn_copy_cap)
        pc_row.addWidget(btn_clear_pc)
        v.addLayout(pc_row)
        self.plan_caption_edit = _mono_edit(
            "留空 = 使用 LM plan 改写后的 caption；填写后直接替换 plan 中的 caption（≤ 2048 字符）",
            lines=2,
        )
        v.addWidget(self.plan_caption_edit)
        self.plan_caption_prompt_check = QCheckBox("同步替换后续提示词中的主 Caption（plan_caption_prompt）")
        self.plan_caption_prompt_check.setToolTip(
            "勾选后，乐谱与音乐 token 阶段的提示词里也用 Plan Caption 替换主 Caption（官方 plan_caption_prompt）；需先填写 Plan Caption"
        )
        self.plan_caption_prompt_check.setEnabled(False)
        self.plan_caption_edit.textChanged.connect(self._update_plan_caption_state)
        v.addWidget(self.plan_caption_prompt_check)
        row = QHBoxLayout()
        row.addWidget(QLabel("歌词 Lyrics（可选）"))
        row.addStretch(1)
        btn_load_lyrics = QPushButton("从文件载入…")
        btn_load_lyrics.clicked.connect(self._load_lyrics)
        btn_clear_lyrics = QPushButton("清空")
        btn_clear_lyrics.clicked.connect(lambda: self.lyrics_edit.setPlainText(""))
        row.addWidget(btn_load_lyrics)
        row.addWidget(btn_clear_lyrics)
        v.addLayout(row)
        self.lyrics_edit = _mono_edit("留空则由 caption 决定；也可写 [verse] / [chorus] 等结构标签", lines=5)
        v.addWidget(self.lyrics_edit)
        self.char_label = QLabel("0 / 4096 字符")
        self.char_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        v.addWidget(self.char_label)
        self.caption_edit.textChanged.connect(self._update_char_count)
        self.lyrics_edit.textChanged.connect(self._update_char_count)
        form.addWidget(g_text)

        # music parameters
        g_music = QGroupBox("音乐参数（官方输入参数）")
        grid = QGridLayout(g_music)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        self.auto_duration = QCheckBox("时长自动（模型决定）")
        self.auto_duration.setChecked(True)
        self.duration_spin = _DoubleSpinBox()
        self.duration_spin.setRange(0.08, 600.0)
        self.duration_spin.setDecimals(2)
        self.duration_spin.setValue(30.0)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.setEnabled(False)
        self.auto_duration.toggled.connect(lambda on: self.duration_spin.setEnabled(not on))
        grid.addWidget(self.auto_duration, 0, 0)
        grid.addWidget(self.duration_spin, 0, 1)

        self.use_max_duration = QCheckBox("最大时长上限")
        self.max_duration_spin = _DoubleSpinBox()
        self.max_duration_spin.setRange(0.08, 600.0)
        self.max_duration_spin.setDecimals(2)
        self.max_duration_spin.setValue(120.0)
        self.max_duration_spin.setSuffix(" s")
        self.max_duration_spin.setEnabled(False)
        self.use_max_duration.toggled.connect(self.max_duration_spin.setEnabled)
        grid.addWidget(self.use_max_duration, 0, 2)
        grid.addWidget(self.max_duration_spin, 0, 3)

        self.use_bpm = QCheckBox("指定 BPM")
        self.bpm_spin = _DoubleSpinBox()
        self.bpm_spin.setRange(0.08, 300.0)
        self.bpm_spin.setDecimals(2)
        self.bpm_spin.setValue(120.0)
        self.bpm_spin.setEnabled(False)
        self.use_bpm.toggled.connect(self.bpm_spin.setEnabled)
        grid.addWidget(self.use_bpm, 1, 0)
        grid.addWidget(self.bpm_spin, 1, 1)

        self.use_keyscale = QCheckBox("指定调性")
        self.keyscale_combo = _ComboBox()
        self.keyscale_combo.addItems(KEYSCALES)
        # Editable so a key outside the 24-item list can still be typed (e.g. "D dorian");
        # the typed text is what collect_params() sends as keyscale.
        self.keyscale_combo.setEditable(True)
        self.keyscale_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.keyscale_combo.setToolTip(
            "下拉选择调性（12 个根音 × 大调/小调），也可直接输入其它调性；写入 plan 的 keyscale，如 C major / F# minor"
        )
        self.keyscale_combo.setEnabled(False)
        self.use_keyscale.toggled.connect(self.keyscale_combo.setEnabled)
        grid.addWidget(self.use_keyscale, 1, 2)
        grid.addWidget(self.keyscale_combo, 1, 3)

        self.use_timesig = QCheckBox("指定拍号")
        self.timesig_combo = _ComboBox()
        self.timesig_combo.setEditable(True)
        self.timesig_combo.addItems(["2", "3", "4", "6", "8"])
        self.timesig_combo.setCurrentText("4")
        self.timesig_combo.setEnabled(False)
        self.use_timesig.toggled.connect(self.timesig_combo.setEnabled)
        grid.addWidget(self.use_timesig, 2, 0)
        grid.addWidget(self.timesig_combo, 2, 1)

        self.language_combo = _ComboBox()
        self.language_combo.setEditable(True)
        self.language_combo.addItem("自动 / 不限", "")
        for code in LANGUAGES[1:]:
            self.language_combo.addItem(code, code)
        grid.addWidget(QLabel("演唱语言"), 2, 2)
        grid.addWidget(self.language_combo, 2, 3)

        self.seed_spin = _SpinBox()
        self.seed_spin.setRange(0, 2147483647)
        self.seed_spin.setValue(42)
        grid.addWidget(QLabel("随机种子 Seed"), 3, 0)
        grid.addWidget(self.seed_spin, 3, 1)

        self.abc_check = QCheckBox("让模型先写乐谱（ABC）再生成音乐")
        grid.addWidget(self.abc_check, 3, 2, 1, 2)
        form.addWidget(g_music)

        # score / cover
        g_score = QGroupBox("乐谱 / 翻唱（ABC score）")
        sv = QVBoxLayout(g_score)
        row = QHBoxLayout()
        self.score_path_edit = QLineEdit()
        self.score_path_edit.setPlaceholderText("可选：已有 ABC 乐谱文件（翻唱时跟随该谱）")
        btn_load_score = QPushButton("载入 ABC…")
        btn_load_score.clicked.connect(self._load_score)
        btn_clear_score = QPushButton("清空")
        btn_clear_score.clicked.connect(lambda: self.score_edit.setPlainText(""))
        row.addWidget(self.score_path_edit, 1)
        row.addWidget(btn_load_score)
        row.addWidget(btn_clear_score)
        sv.addLayout(row)
        self.score_edit = _mono_edit("可直接粘贴/编辑 ABC 乐谱；也可从“扒谱”页一键发送过来", lines=6)
        sv.addWidget(self.score_edit)
        row = QHBoxLayout()
        row.addWidget(QLabel("移调（半音）"))
        self.semitones_spin = _SpinBox()
        self.semitones_spin.setRange(-12, 12)
        self.semitones_spin.setValue(0)
        self.semitones_spin.setToolTip("整份乐谱移调：调号、所有声部与和弦一起移动（-12..12 半音）")
        row.addWidget(self.semitones_spin)
        row.addWidget(QLabel("人声移八度"))
        self.octaves_spin = _SpinBox()
        self.octaves_spin.setRange(-2, 2)
        self.octaves_spin.setValue(0)
        self.octaves_spin.setToolTip("只移动人声声部（-2..+2 八度），调性与伴奏不变")
        row.addWidget(self.octaves_spin)
        btn_preview_t = QPushButton("预览移调结果")
        btn_preview_t.clicked.connect(self._preview_transpose)
        row.addWidget(btn_preview_t)
        row.addStretch(1)
        sv.addLayout(row)
        sv.addWidget(QLabel("说明：移调作用于“翻唱乐谱”（或勾选让模型写谱时的生成谱），生成后保存的是移调后的乐谱。"))
        form.addWidget(g_score)

        # DiT / sampling
        g_sampler = QGroupBox("扩散求解器与 LM 采样")
        sg = QGridLayout(g_sampler)
        sg.setHorizontalSpacing(10)
        sg.setVerticalSpacing(6)
        self.sampler_combo = _ComboBox()
        for s in SAMPLERS:
            self.sampler_combo.addItem(s, s)
        sg.addWidget(QLabel("DiT 求解器 Sampler"), 0, 0)
        sg.addWidget(self.sampler_combo, 0, 1)
        self.steps_spin = _SpinBox()
        self.steps_spin.setRange(0, 100)
        self.steps_spin.setValue(0)
        self.steps_spin.setSpecialValueText("自动")
        self.steps_spin.setToolTip("0=自动（midpoint 16 区间=32 次前向；ab3 15 区间=16 次）")
        sg.addWidget(QLabel("求解步数 Steps"), 0, 2)
        sg.addWidget(self.steps_spin, 0, 3)
        self.context_spin = _SpinBox()
        self.context_spin.setRange(512, 16384)
        self.context_spin.setSingleStep(512)
        self.context_spin.setValue(4096)
        self.context_spin.setToolTip(
            "LM 上下文窗口（tokens，最大 16384）：4096 ≈ 2.5 分钟、8192 ≈ 5 分钟（带转录谱约 3 分钟）、"
            "16384 ≈ 10 分钟；非档位值会自动向上取整到 4096/8192/16384（如 12288 按 16384 跑）。"
            "提示词 / plan / 翻唱乐谱也占上下文；16384 比 8192 多约 0.6 GB 显存；更改后 LM 会在下次载入时重建"
        )
        sg.addWidget(QLabel("LM 上下文 Context"), 1, 0)
        sg.addWidget(self.context_spin, 1, 1)
        btn_sample_reset = QPushButton("采样 JSON 填入默认值")
        btn_sample_reset.clicked.connect(lambda: self.sampling_edit.setPlainText(STAGE_SAMPLING_EXAMPLE))
        sg.addWidget(btn_sample_reset, 1, 2, 1, 2)
        self.sampling_edit = _mono_edit('留空 = 默认分阶段采样；可写 {"music": {"temperature": 0.9, "top_k": 50}}', lines=3)
        sg.addWidget(QLabel("分阶段采样覆盖（JSON，可留空）"), 2, 0, 1, 4)
        sg.addWidget(self.sampling_edit, 3, 0, 1, 4)
        form.addWidget(g_sampler)

        # output
        g_out = QGroupBox("输出")
        ov = QGridLayout(g_out)
        self.out_edit = QLineEdit(str(DATA_DIR / "gui_out" / "song.wav"))
        btn_browse_out = QPushButton("另存为…")
        btn_browse_out.clicked.connect(lambda: _browse_save(self, self.out_edit, "选择输出 WAV", "WAV 音频 (*.wav)"))
        ov.addWidget(QLabel("WAV 路径"), 0, 0)
        ov.addWidget(self.out_edit, 0, 1)
        ov.addWidget(btn_browse_out, 0, 2)
        self.streaming_check = QCheckBox("流式输出（边生成边播放，官方同款 768 帧窗口）")
        player_ok = bool(getattr(self.main, "player", None) and self.main.player.available)
        self.streaming_check.setChecked(player_ok)
        if not player_ok:
            self.streaming_check.setChecked(False)
            self.streaming_check.setEnabled(False)
            self.streaming_check.setText("流式输出（当前环境无 QtMultimedia，已禁用）")
        self.streaming_check.setToolTip(
            "开启：LM 写出首窗 768 帧 (30.72s) 音乐 token 后立刻渲染并开始试听，"
            "之后每窗回看 256 帧重叠并新增 512 帧 (20.48s)。"
            "关闭：等 LM 全部写完后一次整曲渲染（原行为）。"
            "试听为预览，最终 WAV 仍按官方 -16 LUFS 做母带处理。"
            "流式需要 LM 与 DiT/解码器同时驻留（约 10 GiB 权重），实测显存峰值约 18 GiB；吃紧就关闭。"
        )
        ov.addWidget(self.streaming_check, 1, 0, 1, 3)
        self.volume_slider = _Slider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(80)
        self.volume_slider.setFixedWidth(140)
        self.volume_slider.setToolTip("试听音量（不影响最终 WAV）")
        self.volume_slider.valueChanged.connect(
            lambda v: self.main.player.set_volume(v / 100.0) if getattr(self.main, "player", None) else None
        )
        vol_row = QHBoxLayout()
        vol_row.addWidget(QLabel("试听音量"))
        vol_row.addWidget(self.volume_slider)
        vol_holder = QWidget()
        vol_holder.setLayout(vol_row)
        ov.addWidget(vol_holder, 2, 0, 1, 3)
        form.addWidget(g_out)

        row = QHBoxLayout()
        self.generate_btn = QPushButton("生成歌曲")
        self.generate_btn.setObjectName("primary")
        self.generate_btn.setMinimumHeight(34)
        self.generate_btn.clicked.connect(self._on_generate)
        self.open_out_btn = QPushButton("打开输出文件夹")
        self.open_out_btn.clicked.connect(self._open_out_dir)
        row.addWidget(self.generate_btn, 2)
        row.addWidget(self.open_out_btn, 1)
        form.addLayout(row)
        form.addStretch(1)
        splitter.addWidget(_scroll_wrap(left))

        # ---------------- right panel ----------------
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(8, 8, 8, 8)
        self.right_tabs = QTabWidget()
        self.log_edit = _mono_edit(readonly=True)
        self.preview_edit = _mono_edit(readonly=True)
        self.right_tabs.addTab(self.log_edit, "生成日志")
        self.right_tabs.addTab(self.preview_edit, "Plan / 乐谱预览")
        rv.addWidget(self.right_tabs, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label = QLabel("空闲")
        rv.addWidget(self.progress)
        rv.addWidget(self.status_label)
        # playback progress bar: tracks the live streaming preview and the WAV replay
        self.play_btn = QPushButton("▶ 播放结果")
        self.play_btn.setMinimumWidth(96)
        self.play_btn.setEnabled(False)
        self.play_btn.setToolTip("播放 / 暂停最近一次生成的 WAV（生成完成后可用）")
        self.play_btn.clicked.connect(self._on_play_toggle)
        self.play_stop_btn = QPushButton("■")
        self.play_stop_btn.setFixedWidth(32)
        self.play_stop_btn.setEnabled(False)
        self.play_stop_btn.setToolTip("停止播放")
        self.play_stop_btn.clicked.connect(self._on_play_stop)
        self.play_slider = _Slider(Qt.Orientation.Horizontal)
        self.play_slider.setRange(0, 10000)
        self.play_slider.setValue(0)
        self.play_slider.setEnabled(False)
        self.play_slider.setToolTip("播放进度（流式试听时只显示；播放已保存的 WAV 时可拖动跳转）")
        self.play_slider.sliderPressed.connect(self._on_play_slider_pressed)
        self.play_slider.sliderReleased.connect(self._on_play_slider_released)
        self.play_slider.valueChanged.connect(self._on_play_slider_moved)
        self.play_time_label = QLabel("0:00.0 / 0:00.0")
        self.play_time_label.setMinimumWidth(118)
        self.play_time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        play_row = QHBoxLayout()
        play_row.addWidget(self.play_btn)
        play_row.addWidget(self.play_stop_btn)
        play_row.addWidget(self.play_slider, 1)
        play_row.addWidget(self.play_time_label)
        rv.addLayout(play_row)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([620, 520])

    # ---- helpers ----
    def _update_char_count(self):
        n = len(self.caption_edit.toPlainText()) + len(self.lyrics_edit.toPlainText())
        self.char_label.setText(f"{n} / 4096 字符")
        self.char_label.setStyleSheet("color: #c0392b;" if n > 4096 else "")

    def _update_plan_caption_state(self):
        has_text = bool(self.plan_caption_edit.toPlainText().strip())
        self.plan_caption_prompt_check.setEnabled(has_text)
        if not has_text and self.plan_caption_prompt_check.isChecked():
            self.plan_caption_prompt_check.setChecked(False)

    def _load_lyrics(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入歌词文本", str(ROOT), "文本文件 (*.txt *.lrc);;所有文件 (*.*)")
        if path:
            try:
                self.lyrics_edit.setPlainText(Path(path).read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "读取失败", str(exc))

    def _load_score(self):
        path, _ = QFileDialog.getOpenFileName(self, "载入 ABC 乐谱", str(ROOT), "ABC 乐谱 (*.abc);;所有文件 (*.*)")
        if path:
            try:
                self.score_edit.setPlainText(Path(path).read_text(encoding="utf-8"))
                self.score_path_edit.setText(path)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "读取失败", str(exc))

    def _preview_transpose(self):
        from .transpose import apply_score_transform

        text = self.score_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "没有乐谱", "乐谱框为空：请先粘贴/载入 ABC 乐谱（或勾选让模型写谱后由模型生成）。")
            return
        try:
            moved = apply_score_transform(text, self.semitones_spin.value(), self.octaves_spin.value())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "移调失败", str(exc))
            return
        self.preview_edit.setPlainText(moved)
        self.right_tabs.setCurrentWidget(self.preview_edit)
        self.main.set_status(f"移调预览：{self.semitones_spin.value():+d} 半音, 人声 {self.octaves_spin.value():+d} 八度")

    def _open_out_dir(self):
        p = Path(self.out_edit.text().strip())
        folder = p.parent if p.suffix else p
        if not folder.exists():
            QMessageBox.information(self, "目录不存在", f"{folder} 尚未创建")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def collect_params(self) -> dict | None:
        from .lm import validate_plan_caption, validate_sampling

        caption = self.caption_edit.toPlainText().strip()
        lyrics = self.lyrics_edit.toPlainText()
        if not caption:
            QMessageBox.warning(self, "缺少 Caption", "请填写歌曲描述（caption）。")
            return None
        if len(caption) + len(lyrics) > 4096:
            QMessageBox.warning(self, "文本过长", "caption 与 lyrics 合计不能超过 4096 字符。")
            return None
        plan_caption_raw = self.plan_caption_edit.toPlainText().strip() or None
        plan_caption_prompt_raw = bool(self.plan_caption_prompt_check.isChecked()) if plan_caption_raw else False
        try:
            plan_caption, plan_caption_prompt = validate_plan_caption(
                plan_caption_raw, plan_caption_prompt_raw, lyrics
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Plan Caption 无效", str(exc))
            return None
        score_text = self.score_edit.toPlainText().strip() or None
        semis = self.semitones_spin.value()
        octs = self.octaves_spin.value()
        abc = self.abc_check.isChecked()
        if (semis or octs) and not (score_text or abc):
            QMessageBox.warning(self, "移调无效", "设置了移调但既没有乐谱，也没有勾选“让模型先写乐谱”。")
            return None
        sampling_text = self.sampling_edit.toPlainText().strip()
        sampling = None
        if sampling_text:
            try:
                sampling = json.loads(sampling_text)
                validate_sampling(sampling)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "采样 JSON 无效", str(exc))
                return None
        out_path = self.out_edit.text().strip()
        if not out_path:
            QMessageBox.warning(self, "缺少输出路径", "请选择 WAV 输出路径。")
            return None
        lang_data = self.language_combo.currentData()
        if lang_data is None:
            lang_data = self.language_combo.currentText().strip()
        language = str(lang_data).strip().lower() or None
        return {
            "caption": caption,
            "plan_caption": plan_caption,
            "plan_caption_prompt": plan_caption_prompt,
            "lyrics": lyrics,
            "seed": int(self.seed_spin.value()),
            "duration": None if self.auto_duration.isChecked() else float(self.duration_spin.value()),
            "max_duration": float(self.max_duration_spin.value()) if self.use_max_duration.isChecked() else None,
            "abc": abc,
            "bpm": float(self.bpm_spin.value()) if self.use_bpm.isChecked() else None,
            "keyscale": (self.keyscale_combo.currentText().strip() or None)
            if self.use_keyscale.isChecked() else None,
            "timesignature": self.timesig_combo.currentText().strip() or None if self.use_timesig.isChecked() else None,
            "language": language,
            "score": score_text,
            "sampling": sampling,
            "context": int(self.context_spin.value()),
            "steps": None if self.steps_spin.value() == 0 else int(self.steps_spin.value()),
            "sampler": self.sampler_combo.currentData(),
            "score_semitones": int(semis),
            "score_octaves": int(octs),
            "out_path": out_path,
            "streaming": bool(
                self.streaming_check.isChecked()
                and getattr(self.main, "player", None)
                and self.main.player.available
            ),
        }

    def _on_generate(self):
        params = self.collect_params()
        if params is None:
            return
        player = self._player()
        if player is not None:
            player.start()
        if not self.main.submit_job("gen", lambda w: _job_generate(w, params), exclusive=True):
            return
        # playback bar starts from zero; the streaming preview (or the WAV replay) drives it
        self._generating = True
        self._stream_total = 0.0
        self.play_slider.blockSignals(True)
        self.play_slider.setValue(0)
        self.play_slider.blockSignals(False)
        self.play_time_label.setText("0:00.0 / 0:00.0")
        self._sync_play_controls()
        self._ensure_play_timer()
        if params.get("streaming"):
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.status_label.setText("流式生成中…")
        else:
            self.progress.setRange(0, 0)
            self.status_label.setText("生成中…")
        self.generate_btn.setEnabled(False)

    def on_progress(self, value: int):
        if self.progress.maximum() == 100 and self.progress.minimum() == 0:
            self.progress.setValue(max(0, min(99, int(value))))
            self.status_label.setText(f"流式生成中… {value}%")

    # ---- playback progress bar / replay of the saved WAV ----
    def _player(self):
        return getattr(self.main, "player", None)

    def _has_output(self) -> bool:
        return bool(self.last_out_path and Path(self.last_out_path).is_file())

    def _current_total(self) -> float:
        player = self._player()
        if player is not None and player.is_file_mode():
            return player.total_seconds()
        if player is not None:
            return max(self._stream_total, player.total_seconds())
        return self._stream_total

    def _ensure_play_timer(self):
        if not self._play_timer.isActive():
            self._play_timer.start()

    def on_stream_progress(self, committed_samples: int, target_samples: int):
        """Streaming scheduler published more audio: update the playback bar's total."""
        if target_samples > 0:
            self._stream_total = max(self._stream_total, target_samples / SAMPLE_RATE)
        self._ensure_play_timer()

    def _sync_play_controls(self):
        player = self._player()
        available = bool(player is not None and player.available)
        file_mode = bool(player is not None and player.is_file_mode())
        if not available:
            self.play_btn.setEnabled(False)
            self.play_stop_btn.setEnabled(False)
            self.play_slider.setEnabled(False)
            return
        if self._generating:
            self.play_btn.setEnabled(False)
            self.play_btn.setText("▶ 播放结果")
        else:
            self.play_btn.setEnabled(file_mode or self._has_output())
            if file_mode:
                if player.is_paused():
                    self.play_btn.setText("▶ 继续")
                elif player.is_playing():
                    self.play_btn.setText("暂停")
                else:
                    self.play_btn.setText("▶ 播放结果")
            else:
                self.play_btn.setText("▶ 播放结果")
        self.play_stop_btn.setEnabled(file_mode)
        self.play_slider.setEnabled(file_mode)

    def _poll_playback(self):
        player = self._player()
        if player is None:
            self._play_timer.stop()
            return
        total = self._current_total()
        pos = player.position_seconds()
        if total <= 0:
            total = max(pos, self.last_seconds if not self._generating else 0.0)
        if total < pos:
            total = pos
        if not self._dragging:
            frac = 0.0 if total <= 0 else max(0.0, min(1.0, pos / total))
            self.play_slider.blockSignals(True)
            self.play_slider.setValue(int(round(frac * self.play_slider.maximum())))
            self.play_slider.blockSignals(False)
        self.play_time_label.setText(f"{_fmt_time(pos)} / {_fmt_time(total)}")
        self._sync_play_controls()
        if not self._generating and not player.is_playing() and not player.is_paused():
            self._play_timer.stop()

    def _on_play_toggle(self):
        player = self._player()
        if player is None or not player.available or self._generating:
            return
        if player.is_file_mode():
            if player.is_paused():
                player.resume()
            elif player.is_playing():
                player.pause()
            else:
                # drained: restart from the beginning
                self._start_file_playback(0.0)
            self._ensure_play_timer()
            self._poll_playback()
            return
        path = self.last_out_path
        if not path or not Path(path).is_file():
            QMessageBox.information(self, "没有可播放的文件", "先生成一首歌，或确认上次输出的 WAV 还在。")
            return
        total = self.last_seconds or self._stream_total
        start = 0.0
        if total > 0:
            start = self.play_slider.value() / max(1, self.play_slider.maximum()) * total
            if start >= total - 0.2:
                start = 0.0
        self._start_file_playback(start)

    def _start_file_playback(self, start_seconds: float):
        player = self._player()
        try:
            player.play_file(self.last_out_path, start_seconds=start_seconds)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "播放失败", str(exc))
            return
        self._stream_total = max(self._stream_total, player.total_seconds())
        self._ensure_play_timer()
        self._poll_playback()

    def _on_play_stop(self):
        player = self._player()
        if player is not None:
            player.stop()
        self.play_slider.blockSignals(True)
        self.play_slider.setValue(0)
        self.play_slider.blockSignals(False)
        total = self.last_seconds if not self._generating else self._stream_total
        self.play_time_label.setText(f"0:00.0 / {_fmt_time(total)}")
        self._sync_play_controls()

    def _on_play_slider_pressed(self):
        self._dragging = True

    def _on_play_slider_moved(self, value: int):
        if not self._dragging:
            return
        total = self._current_total()
        if total > 0:
            pos = value / max(1, self.play_slider.maximum()) * total
            self.play_time_label.setText(f"{_fmt_time(pos)} / {_fmt_time(total)}")

    def _on_play_slider_released(self):
        self._dragging = False
        player = self._player()
        if player is not None and player.is_file_mode():
            total = player.total_seconds()
            if total > 0:
                pos = self.play_slider.value() / max(1, self.play_slider.maximum()) * total
                player.seek_seconds(min(pos, max(0.0, total - 0.05)))
                self._ensure_play_timer()
        self._poll_playback()

    # ---- results from worker ----
    def append_log(self, line: str):
        self.log_edit.appendPlainText(line)
        self.log_edit.moveCursor(QTextCursor.MoveOperation.End)

    def on_done(self, result: dict):
        self.generate_btn.setEnabled(True)
        self._generating = False
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.last_out_path = result.get("out_path") or self.last_out_path
        self.last_seconds = float(result.get("seconds") or 0.0)
        if self.last_seconds > 0:
            self._stream_total = self.last_seconds
        self._ensure_play_timer()
        self._poll_playback()
        mode = f"，流式 {result.get('windows', 0)} 窗" if result.get("streaming") else ""
        self.status_label.setText(
            f"完成：{result['out_path']}  ({result['seconds']:.1f}s, 用时 {result['elapsed']:.1f}s{mode})"
        )
        parts = []
        if result.get("plan"):
            parts.append("=== Plan ===\n" + result["plan"].strip())
        if result.get("abc"):
            parts.append("=== 乐谱 ABC ===\n" + result["abc"].strip())
        meta = result.get("metadata") or {}
        if meta:
            parts.append("=== 元数据 ===\n" + json.dumps(meta, ensure_ascii=False, indent=2))
        self.preview_edit.setPlainText("\n\n".join(parts))
        self.right_tabs.setCurrentWidget(self.preview_edit)

    def on_error(self, message: str):
        self.generate_btn.setEnabled(True)
        self._generating = False
        if getattr(self.main, "player", None) is not None:
            self.main.player.stop()
        self.play_slider.blockSignals(True)
        self.play_slider.setValue(0)
        self.play_slider.blockSignals(False)
        self.play_time_label.setText(f"0:00.0 / {_fmt_time(self.last_seconds)}")
        self._sync_play_controls()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label.setText("生成失败")
        QMessageBox.critical(self, "生成失败", message)


# ---------------------------------------------------------------------------
# Transcribe tab
# ---------------------------------------------------------------------------

PROMPT_CHOICES_CHORD = [
    ("chord_full（完整和弦：maj7/min7/dim…）", "chord_full"),
    ("chord_majmin（仅大三/小三和弦）", "chord_majmin"),
    ("不识别和弦", ""),
]
PROMPT_CHOICES_MELODY = [
    ("melody_full（人声 + 器乐旋律）", "melody_full"),
    ("melody_vocal（仅人声旋律）", "melody_vocal"),
    ("不识别旋律", ""),
]


class TranscribeTab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.last_abc = ""
        self._build()

    def _build(self):
        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        left = QWidget()
        form = QVBoxLayout(left)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(8)

        g_io = QGroupBox("输入音频 / 输出目录")
        g = QGridLayout(g_io)
        self.audio_edit = QLineEdit()
        self.audio_edit.setPlaceholderText("选择要扒谱的音频（wav/mp3/flac/m4a…，FFmpeg 解码为 24 kHz 单声道）")
        btn_audio = QPushButton("选择音频…")
        btn_audio.clicked.connect(lambda: _browse_file(
            self, self.audio_edit, "选择音频文件", "音频文件 (*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.opus);;所有文件 (*.*)"))
        g.addWidget(QLabel("音频文件"), 0, 0)
        g.addWidget(self.audio_edit, 0, 1)
        g.addWidget(btn_audio, 0, 2)
        self.out_dir_edit = QLineEdit(str(DATA_DIR / "gui_out" / "transcription"))
        btn_out = QPushButton("选择目录…")
        btn_out.clicked.connect(lambda: _browse_dir(self, self.out_dir_edit, "选择输出目录"))
        g.addWidget(QLabel("输出目录"), 1, 0)
        g.addWidget(self.out_dir_edit, 1, 1)
        g.addWidget(btn_out, 1, 2)
        form.addWidget(g_io)

        g_par = QGroupBox("SheetSage2 参数")
        grid = QGridLayout(g_par)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self.preset_combo = _ComboBox()
        self.preset_combo.addItem("default（重叠 200s，前瞻 100s）", "default")
        self.preset_combo.addItem("paper（重叠 100s，前瞻 0s）", "paper")
        grid.addWidget(QLabel("窗口预设 Preset"), 0, 0)
        grid.addWidget(self.preset_combo, 0, 1, 1, 3)

        self.use_max_seconds = QCheckBox("只转前 N 秒")
        self.max_seconds_spin = _DoubleSpinBox()
        self.max_seconds_spin.setRange(1.0, 36000.0)
        self.max_seconds_spin.setDecimals(1)
        self.max_seconds_spin.setValue(60.0)
        self.max_seconds_spin.setSuffix(" s")
        self.max_seconds_spin.setEnabled(False)
        self.use_max_seconds.toggled.connect(self.max_seconds_spin.setEnabled)
        grid.addWidget(self.use_max_seconds, 1, 0)
        grid.addWidget(self.max_seconds_spin, 1, 1)

        self.use_overlap = QCheckBox("覆盖重叠 Overlap")
        self.overlap_spin = _DoubleSpinBox()
        self.overlap_spin.setRange(0.0, 299.0)
        self.overlap_spin.setDecimals(1)
        self.overlap_spin.setValue(200.0)
        self.overlap_spin.setSuffix(" s")
        self.overlap_spin.setEnabled(False)
        self.use_overlap.toggled.connect(self.overlap_spin.setEnabled)
        grid.addWidget(self.use_overlap, 1, 2)
        grid.addWidget(self.overlap_spin, 1, 3)

        self.use_lookahead = QCheckBox("覆盖前瞻 Lookahead")
        self.lookahead_spin = _DoubleSpinBox()
        self.lookahead_spin.setRange(0.0, 299.0)
        self.lookahead_spin.setDecimals(1)
        self.lookahead_spin.setValue(100.0)
        self.lookahead_spin.setSuffix(" s")
        self.lookahead_spin.setEnabled(False)
        self.use_lookahead.toggled.connect(self.lookahead_spin.setEnabled)
        grid.addWidget(self.use_lookahead, 2, 2)
        grid.addWidget(self.lookahead_spin, 2, 3)
        hint = QLabel("要求 0 ≤ lookahead ≤ overlap < 300；paper 预设固定 overlap=100、lookahead=0。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555;")
        grid.addWidget(hint, 2, 0, 1, 2)
        form.addWidget(g_par)

        g_prompt = QGroupBox("任务提示 Prompts（默认全部六项）")
        pv = QGridLayout(g_prompt)
        self.prompt_timestamp = QCheckBox("timestamp（时间戳，必需）")
        self.prompt_timestamp.setChecked(True)
        self.prompt_downbeat = QCheckBox("downbeat_meter（重拍/拍号）")
        self.prompt_downbeat.setChecked(True)
        self.prompt_structure = QCheckBox("structure（段落结构）")
        self.prompt_structure.setChecked(True)
        self.prompt_key = QCheckBox("key（调性）")
        self.prompt_key.setChecked(True)
        pv.addWidget(self.prompt_timestamp, 0, 0)
        pv.addWidget(self.prompt_downbeat, 0, 1)
        pv.addWidget(self.prompt_structure, 1, 0)
        pv.addWidget(self.prompt_key, 1, 1)
        self.chord_combo = _ComboBox()
        for label, value in PROMPT_CHOICES_CHORD:
            self.chord_combo.addItem(label, value)
        pv.addWidget(QLabel("和弦任务"), 2, 0)
        pv.addWidget(self.chord_combo, 2, 1)
        self.melody_combo = _ComboBox()
        for label, value in PROMPT_CHOICES_MELODY:
            self.melody_combo.addItem(label, value)
        pv.addWidget(QLabel("旋律任务"), 3, 0)
        pv.addWidget(self.melody_combo, 3, 1)
        self.melody_only_check = QCheckBox("melody-only：ABC 与播放中去掉和弦（保留两条旋律）")
        pv.addWidget(self.melody_only_check, 4, 0, 1, 2)
        form.addWidget(g_prompt)

        g_exp = QGroupBox("导出选项（写入 输出目录/tensors/window-XXXX/）")
        ev = QGridLayout(g_exp)
        self.exp_logits = QCheckBox("export-logits 词表 logits")
        self.exp_scores = QCheckBox("export-scores 语法屏蔽后的分数")
        self.exp_embed = QCheckBox("export-embeddings 编码器记忆/特征")
        self.exp_layers = QCheckBox("all-layers 全部 24 层 MERT 特征")
        ev.addWidget(self.exp_logits, 0, 0)
        ev.addWidget(self.exp_scores, 0, 1)
        ev.addWidget(self.exp_embed, 1, 0)
        ev.addWidget(self.exp_layers, 1, 1)
        form.addWidget(g_exp)

        g_model = QGroupBox("模型与权重")
        mv = QVBoxLayout(g_model)
        note = QLabel("扒谱时若已载入音乐模型（LM/DiT/decoder），且“扒谱前自动卸载音乐模型权重”开启，"
                      "会先卸载它们以腾出显存；乐谱生成完成后再按“常驻载入权重”状态恢复。")
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        mv.addWidget(note)
        self.auto_unload_check = QCheckBox("扒谱前自动卸载已载入的音乐模型权重")
        self.auto_unload_check.setChecked(True)
        self.auto_unload_check.toggled.connect(self.main.on_auto_unload_toggled)
        self.resident_check_tr = QCheckBox("常驻载入权重（生成/扒谱后不卸载，重复任务免重新载入）")
        self.resident_check_tr.toggled.connect(self.main.on_resident_toggled)
        mv.addWidget(self.auto_unload_check)
        mv.addWidget(self.resident_check_tr)
        form.addWidget(g_model)

        row = QHBoxLayout()
        self.transcribe_btn = QPushButton("开始扒谱")
        self.transcribe_btn.setObjectName("primary")
        self.transcribe_btn.setMinimumHeight(34)
        self.transcribe_btn.clicked.connect(self._on_transcribe)
        self.open_out_dir_btn = QPushButton("打开输出目录")
        self.open_out_dir_btn.clicked.connect(self._open_out_dir)
        row.addWidget(self.transcribe_btn, 2)
        row.addWidget(self.open_out_dir_btn, 1)
        form.addLayout(row)
        form.addStretch(1)
        splitter.addWidget(_scroll_wrap(left))

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(8, 8, 8, 8)
        self.right_tabs = QTabWidget()
        self.log_edit = _mono_edit(readonly=True)
        self.abc_edit = _mono_edit("扒谱完成后这里显示可编辑的 ABC 乐谱…")
        self.right_tabs.addTab(self.log_edit, "识别日志")
        self.right_tabs.addTab(self.abc_edit, "ABC 乐谱（可编辑）")
        rv.addWidget(self.right_tabs, 1)
        row = QHBoxLayout()
        btn_save_abc = QPushButton("保存 ABC…")
        btn_save_abc.clicked.connect(self._save_abc)
        btn_send = QPushButton("发送到生成页作为翻唱乐谱 →")
        btn_send.setObjectName("primary")
        btn_send.clicked.connect(self._send_to_generate)
        row.addWidget(btn_save_abc)
        row.addStretch(1)
        row.addWidget(btn_send)
        rv.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label = QLabel("空闲")
        rv.addWidget(self.progress)
        rv.addWidget(self.status_label)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([620, 520])

    def _open_out_dir(self):
        folder = Path(self.out_dir_edit.text().strip())
        if not folder.exists():
            QMessageBox.information(self, "目录不存在", f"{folder} 尚未创建")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _save_abc(self):
        text = self.abc_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "没有乐谱", "当前没有可保存的 ABC 乐谱。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存 ABC 乐谱", str(DATA_DIR / "transcription.abc"), "ABC 乐谱 (*.abc)")
        if path:
            try:
                Path(path).write_text(self.abc_edit.toPlainText(), encoding="utf-8")
                self.main.set_status(f"已保存 {path}")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "保存失败", str(exc))

    def _send_to_generate(self):
        text = self.abc_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "没有乐谱", "请先完成扒谱，或在 ABC 编辑框中粘贴/编辑乐谱。")
            return
        gen = self.main.generate_tab
        gen.score_edit.setPlainText(text)
        gen.semitones_spin.setValue(0)
        gen.octaves_spin.setValue(0)
        if not gen.caption_edit.toPlainText().strip():
            gen.caption_edit.setPlainText("Acoustic folk cover following the given lead sheet")
        self.main.tabs.setCurrentWidget(gen)
        self.main.set_status("已把 ABC 乐谱发送到“生成歌曲”页（可在那里继续编辑或移调）")

    def collect_params(self) -> dict | None:
        audio = self.audio_edit.text().strip()
        if not audio or not Path(audio).is_file():
            QMessageBox.warning(self, "缺少音频", "请选择存在的音频文件。")
            return None
        out_dir = self.out_dir_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(self, "缺少输出目录", "请选择输出目录。")
            return None
        if not self.prompt_timestamp.isChecked():
            QMessageBox.warning(self, "缺少 timestamp", "timestamp 提示是导出带时间标注的必需项。")
            return None
        prompts = []
        if self.prompt_timestamp.isChecked():
            prompts.append("timestamp")
        if self.prompt_downbeat.isChecked():
            prompts.append("downbeat_meter")
        if self.prompt_structure.isChecked():
            prompts.append("structure")
        if self.prompt_key.isChecked():
            prompts.append("key")
        chord = self.chord_combo.currentData()
        if chord:
            prompts.append(chord)
        melody = self.melody_combo.currentData()
        if melody:
            prompts.append(melody)
        if not prompts:
            QMessageBox.warning(self, "没有任务提示", "至少选择一项任务提示。")
            return None
        preset = self.preset_combo.currentData()
        overlap = float(self.overlap_spin.value()) if self.use_overlap.isChecked() else None
        lookahead = float(self.lookahead_spin.value()) if self.use_lookahead.isChecked() else None
        if preset == "paper":
            defaults = (100.0, 0.0)
            if (overlap is not None or lookahead is not None):
                o = 100.0 if overlap is None else overlap
                l = 0.0 if lookahead is None else lookahead
                if (o, l) != defaults:
                    QMessageBox.warning(self, "paper 预设冲突", "paper 预设固定 overlap=100、lookahead=0；请取消覆盖或改用 default 预设。")
                    return None
        return {
            "audio": audio,
            "output_dir": out_dir,
            "preset": preset,
            "max_seconds": float(self.max_seconds_spin.value()) if self.use_max_seconds.isChecked() else None,
            "overlap": overlap,
            "lookahead": lookahead,
            "prompts": prompts,
            "melody_only": self.melody_only_check.isChecked(),
            "export_logits": self.exp_logits.isChecked(),
            "export_scores": self.exp_scores.isChecked(),
            "export_embeddings": self.exp_embed.isChecked(),
            "all_layers": self.exp_layers.isChecked(),
        }

    def _on_transcribe(self):
        params = self.collect_params()
        if params is None:
            return
        self.main.submit_job("transcribe", lambda w: _job_transcribe(w, params), exclusive=True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.status_label.setText("扒谱中…")
        self.transcribe_btn.setEnabled(False)

    def append_log(self, line: str):
        self.log_edit.appendPlainText(line)
        self.log_edit.moveCursor(QTextCursor.MoveOperation.End)

    def on_progress(self, value: int):
        self.progress.setValue(max(0, min(100, value)))
        self.status_label.setText(f"扒谱中… {value}%")

    def on_done(self, result: dict):
        self.transcribe_btn.setEnabled(True)
        self.progress.setValue(100)
        self.last_abc = result.get("abc") or ""
        if self.last_abc:
            self.abc_edit.setPlainText(self.last_abc)
            self.right_tabs.setCurrentWidget(self.abc_edit)
        self.status_label.setText(
            f"完成：{result['events']} 事件, 用时 {result['elapsed']:.1f}s"
            + (f"，输出 {result['output_dir']}" if result.get("output_dir") else "")
        )
        for warn in result.get("warnings") or []:
            self.append_log("[警告] " + str(warn))
        if result.get("abc_error"):
            self.append_log(f"[ABC 不可用] {result['abc_error']}")

    def on_error(self, message: str):
        self.transcribe_btn.setEnabled(True)
        self.progress.setValue(0)
        self.status_label.setText("扒谱失败")
        QMessageBox.critical(self, "扒谱失败", message)


# ---------------------------------------------------------------------------
# Models tab
# ---------------------------------------------------------------------------

MODEL_ROWS = [
    ("lm", "ACE Music LM（Qwen3.5 循环 LM）", "≈3.83 GiB"),
    ("dit", "ACE Music DiT（文本塔 + 主干 + 流匹配）", "≈5.48 GiB"),
    ("decoder", "ACE Music 音频解码器（48 kHz 立体声）", "≈0.67 GiB"),
    ("sheetsage2", "SheetSage2（MERT-v2 编码器 + BART 解码器）", "≈2.52 GiB"),
]


class ModelsTab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.device_label = QLabel("设备：未初始化（首次作业或载入权重时创建 Vulkan 运行时）")
        self.device_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.device_label)
        self.usage_label = QLabel("已载入：无（估算权重 0.00 GiB）")
        layout.addWidget(self.usage_label)

        g_opts = QGroupBox("权重生命周期选项")
        ov = QVBoxLayout(g_opts)
        self.resident_check = QCheckBox("常驻载入权重（常态载入：权重保留在显存中，不随每次生成/扒谱卸载）")
        self.resident_check.toggled.connect(self.main.on_resident_toggled)
        self.auto_unload_check = QCheckBox("扒谱时若已载入音乐模型权重，自动卸载它们（腾出显存给 SheetSage2）")
        self.auto_unload_check.setChecked(True)
        self.auto_unload_check.toggled.connect(self.main.on_auto_unload_toggled)
        self.autoload_check = QCheckBox("启动软件时自动载入音乐权重（需先勾选“常驻载入权重”才有意义）")
        ov.addWidget(self.resident_check)
        ov.addWidget(self.auto_unload_check)
        ov.addWidget(self.autoload_check)
        layout.addWidget(g_opts)

        g_list = QGroupBox("模型权重")
        grid = QGridLayout(g_list)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.addWidget(QLabel("模型"), 0, 0)
        grid.addWidget(QLabel("权重"), 0, 1)
        grid.addWidget(QLabel("状态"), 0, 2)
        grid.addWidget(QLabel("操作"), 0, 3)
        self.status_labels = {}
        self.load_buttons = {}
        self.unload_buttons = {}
        for row, (kind, label, size) in enumerate(MODEL_ROWS, start=1):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(QLabel(size), row, 1)
            st = QLabel("未载入")
            st.setStyleSheet("color: #888;")
            self.status_labels[kind] = st
            grid.addWidget(st, row, 2)
            box = QHBoxLayout()
            b_load = QPushButton("载入")
            b_load.clicked.connect(lambda _=False, k=kind: self._load([k]))
            b_unload = QPushButton("卸载")
            b_unload.clicked.connect(lambda _=False, k=kind: self._unload([k]))
            box.addWidget(b_load)
            box.addWidget(b_unload)
            self.load_buttons[kind] = b_load
            self.unload_buttons[kind] = b_unload
            holder = QWidget()
            holder.setLayout(box)
            grid.addWidget(holder, row, 3)
        layout.addWidget(g_list)

        row = QHBoxLayout()
        btn_music = QPushButton("载入全部音乐权重（LM + DiT + 解码器）")
        btn_music.clicked.connect(lambda: self._load(["lm", "dit", "decoder"]))
        btn_sheet = QPushButton("载入 SheetSage2")
        btn_sheet.clicked.connect(lambda: self._load(["sheetsage2"]))
        btn_unload_all = QPushButton("卸载全部权重")
        btn_unload_all.clicked.connect(lambda: self._unload(["lm", "dit", "decoder", "sheetsage2"]))
        row.addWidget(btn_music)
        row.addWidget(btn_sheet)
        row.addWidget(btn_unload_all)
        layout.addLayout(row)

        self.log_edit = _mono_edit(readonly=True)
        layout.addWidget(QLabel("模型生命周期日志"))
        layout.addWidget(self.log_edit, 1)

    def _context_value(self):
        return int(self.main.generate_tab.context_spin.value())

    def _load(self, kinds):
        ctx = self._context_value()
        self.main.submit_job("load", lambda w: _job_load(w, kinds, ctx))
        self.main.set_status("已排队载入: " + ", ".join(kinds))

    def _unload(self, kinds):
        self.main.submit_job("unload", lambda w: _job_unload(w, kinds))
        self.main.set_status("已排队卸载: " + ", ".join(kinds))

    def append_log(self, line: str):
        self.log_edit.appendPlainText(line)
        self.log_edit.moveCursor(QTextCursor.MoveOperation.End)

    def apply_state(self, state: dict):
        loaded = set(state.get("loaded") or [])
        device = state.get("device") or ""
        if device:
            self.device_label.setText(f"设备：{device}")
        gib = float(state.get("gib") or 0.0)
        if loaded:
            self.usage_label.setText(f"已载入：{', '.join(sorted(loaded))}（估算权重 {gib:.2f} GiB）")
        else:
            self.usage_label.setText("已载入：无（估算权重 0.00 GiB）")
        secs = state.get("load_seconds") or {}
        for kind, _label, _size in MODEL_ROWS:
            st = self.status_labels[kind]
            if kind in loaded:
                extra = f" · 载入 {secs.get(kind, 0):.1f}s" if kind in secs else ""
                st.setText("已载入" + extra)
                st.setStyleSheet("color: #1e8a3c; font-weight: bold;")
            else:
                st.setText("未载入")
                st.setStyleSheet("color: #888;")


# ---------------------------------------------------------------------------
# Settings tab
# ---------------------------------------------------------------------------

class SettingsTab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        g_paths = QGroupBox("模型权重路径（GGUF）")
        form = QFormLayout(g_paths)
        self.lm_path = QLineEdit(str(LM_GGUF))
        self.dit_path = QLineEdit(str(DIT_GGUF))
        self.decoder_path = QLineEdit(str(DECODER_GGUF))
        self.sheet_path = QLineEdit("")
        self.sheet_path.setPlaceholderText("留空使用 model/sheetsage2/sheetsage2.f32.gguf")
        for label, edit, filt in (
            ("ACE Music LM GGUF", self.lm_path, "GGUF 模型 (*.gguf)"),
            ("ACE Music DiT GGUF", self.dit_path, "GGUF 模型 (*.gguf)"),
            ("ACE Music 解码器 GGUF", self.decoder_path, "GGUF 模型 (*.gguf)"),
            ("SheetSage2 GGUF", self.sheet_path, "GGUF 模型 (*.gguf)"),
        ):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            btn = QPushButton("浏览…")
            btn.clicked.connect(lambda _=False, e=edit, f=filt: _browse_file(self, e, "选择 GGUF 模型", f))
            row.addWidget(btn)
            holder = QWidget()
            holder.setLayout(row)
            form.addRow(label, holder)
        btn_save_paths = QPushButton("保存路径设置")
        btn_save_paths.clicked.connect(self._save_paths)
        form.addRow("", btn_save_paths)
        note = QLabel("路径修改后对之后新载入的模型生效；若模型已载入，请先在“模型管理”页卸载再载入。")
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        form.addRow(note)
        layout.addWidget(g_paths)

        g_def = QGroupBox("默认参数")
        df = QGridLayout(g_def)
        self.default_sampler = _ComboBox()
        for s in SAMPLERS:
            self.default_sampler.addItem(s, s)
        self.default_steps = _SpinBox()
        self.default_steps.setRange(0, 100)
        self.default_steps.setSpecialValueText("自动")
        self.default_context = _SpinBox()
        self.default_context.setRange(512, 16384)
        self.default_context.setSingleStep(512)
        self.default_context.setValue(4096)
        self.default_out_dir = QLineEdit(str(DATA_DIR / "gui_out"))
        df.addWidget(QLabel("默认采样器"), 0, 0)
        df.addWidget(self.default_sampler, 0, 1)
        df.addWidget(QLabel("默认步数"), 0, 2)
        df.addWidget(self.default_steps, 0, 3)
        df.addWidget(QLabel("默认上下文"), 1, 0)
        df.addWidget(self.default_context, 1, 1)
        df.addWidget(QLabel("默认输出目录"), 1, 2)
        df.addWidget(self.default_out_dir, 1, 3)
        btn_apply_defaults = QPushButton("应用为当前生成页默认值")
        btn_apply_defaults.clicked.connect(self._apply_defaults)
        df.addWidget(btn_apply_defaults, 2, 0, 1, 4)
        layout.addWidget(g_def)

        g_about = QGroupBox("关于 / 许可")
        av = QVBoxLayout(g_about)
        about = QLabel(
            "ACE Music Studio：ACE Music V1 Flash（生成）与 SheetSage2（扒谱）的 Python + vulkantorch 整合 GUI。\n"
            "• ACE Music V1 Flash 生成：LM 三阶段（plan / ABC / music）→ DiT 流匹配 → 频谱解码器 → 48 kHz 立体声 WAV。\n"
            "• SheetSage2：MERT-v2-FullSong 编码器 + BART 解码器，输出 ABC / MIDI / 事件标注。\n"
            "• 移调：整谱按半音移调（调号、和弦、所有声部）与人声按八度移动。\n"
            "• 权重：模型以 GGUF 存放在 model/ 下；SheetSage2 与 MERT-v2-FullSong 权重采用 CC BY-NC 4.0 许可（仅限非商业用途）。\n"
            "• 扒谱与生成可共享同一 Vulkan 运行时；请用“模型管理”页的常驻/自动卸载开关控制显存占用。"
        )
        about.setWordWrap(True)
        av.addWidget(about)
        layout.addWidget(g_about)
        layout.addStretch(1)

    def _save_paths(self):
        paths = {
            "lm_path": self.lm_path.text().strip() or str(LM_GGUF),
            "dit_path": self.dit_path.text().strip() or str(DIT_GGUF),
            "decoder_path": self.decoder_path.text().strip() or str(DECODER_GGUF),
            "sheetsage2_gguf": self.sheet_path.text().strip() or None,
        }
        self.main.update_model_paths(paths)
        self.main.set_status("模型路径已保存（对之后载入的模型生效）")

    def _apply_defaults(self):
        gen = self.main.generate_tab
        gen.sampler_combo.setCurrentIndex(max(0, gen.sampler_combo.findData(self.default_sampler.currentData())))
        gen.steps_spin.setValue(int(self.default_steps.value()))
        gen.context_spin.setValue(int(self.default_context.value()))
        base = self.default_out_dir.text().strip() or str(DATA_DIR / "gui_out")
        gen.out_edit.setText(str(Path(base) / "song.wav"))
        self.main.transcribe_tab.out_dir_edit.setText(str(Path(base) / "transcription"))
        self.main.set_status("默认参数已应用到生成/扒谱页")


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ACE Music Studio — ACE Music V1 Flash 生成 + SheetSage2 扒谱")
        self.resize(1220, 860)
        self.settings = QSettings("TensorLibrary", "ACEMusicStudio")
        self.busy_jobs: set[str] = set()
        self.exclusive_job: str | None = None

        self.player = StreamPlayer(self)
        paths = self._load_paths()
        self.worker = ModelWorker(paths)
        self.worker.sig_log.connect(self.on_worker_log)
        self.worker.sig_progress.connect(self.on_worker_progress)
        self.worker.sig_busy.connect(self.on_worker_busy)
        self.worker.sig_done.connect(self.on_worker_done)
        self.worker.sig_error.connect(self.on_worker_error)
        self.worker.sig_state.connect(self.on_worker_state)
        self.worker.sig_audio.connect(self.on_worker_audio)
        self.worker.sig_stream.connect(self.on_worker_stream)

        self._build_ui()
        self._restore_settings()
        self.worker.start()
        QTimer.singleShot(250, self._startup)

    # ---- UI ----
    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        self.tabs = QTabWidget()
        self.generate_tab = GenerateTab(self)
        self.transcribe_tab = TranscribeTab(self)
        self.models_tab = ModelsTab(self)
        self.settings_tab = SettingsTab(self)
        self.tabs.addTab(self.generate_tab, "生成歌曲")
        self.tabs.addTab(self.transcribe_tab, "扒谱（SheetSage2）")
        self.tabs.addTab(self.models_tab, "模型管理")
        self.tabs.addTab(self.settings_tab, "设置")
        layout.addWidget(self.tabs)
        self.setCentralWidget(central)
        self.status = QLabel("就绪")
        self.statusBar().addWidget(self.status, 1)
        self.header_status = QLabel("未载入模型")
        self.statusBar().addPermanentWidget(self.header_status)

        # keep the resident / auto-unload checkboxes in sync between tabs
        self.generate_tab._update_char_count()

    def _load_paths(self):
        s = self.settings
        return {
            "lm_path": str(s.value("paths/lm", str(LM_GGUF))),
            "dit_path": str(s.value("paths/dit", str(DIT_GGUF))),
            "decoder_path": str(s.value("paths/decoder", str(DECODER_GGUF))),
            "sheetsage2_gguf": str(s.value("paths/sheetsage2", "")) or None,
        }

    def _restore_settings(self):
        s = self.settings
        gen = self.generate_tab
        tr = self.transcribe_tab
        models = self.models_tab
        st = self.settings_tab
        # paths (from QSettings)
        st.lm_path.setText(self._load_paths()["lm_path"])
        st.dit_path.setText(self._load_paths()["dit_path"])
        st.decoder_path.setText(self._load_paths()["decoder_path"])
        st.sheet_path.setText(self._load_paths()["sheetsage2_gguf"] or "")
        # toggles
        resident = s.value("flags/resident", False, type=bool)
        auto_unload = s.value("flags/auto_unload", True, type=bool)
        autoload = s.value("flags/autoload_music", False, type=bool)
        models.resident_check.setChecked(resident)
        tr.resident_check_tr.setChecked(resident)
        models.auto_unload_check.setChecked(auto_unload)
        tr.auto_unload_check.setChecked(auto_unload)
        models.autoload_check.setChecked(autoload)
        self.worker.resident = resident
        self.worker.auto_unload = auto_unload
        gen.streaming_check.setChecked(
            bool(s.value("flags/streaming", True, type=bool)) and self.player.available
        )
        gen.volume_slider.setValue(int(s.value("audio/volume", 80, type=int)))
        self.player.set_volume(gen.volume_slider.value() / 100.0)
        # defaults
        sampler = str(s.value("defaults/sampler", "midpoint"))
        idx = gen.sampler_combo.findData(sampler)
        if idx >= 0:
            gen.sampler_combo.setCurrentIndex(idx)
            st.default_sampler.setCurrentIndex(idx)
        gen.steps_spin.setValue(int(s.value("defaults/steps", 0, type=int)))
        st.default_steps.setValue(gen.steps_spin.value())
        ctx = int(s.value("defaults/context", 4096, type=int))
        gen.context_spin.setValue(ctx)
        st.default_context.setValue(ctx)
        out_base = str(s.value("defaults/out_dir", str(DATA_DIR / "gui_out")))
        st.default_out_dir.setText(out_base)
        gen.out_edit.setText(str(Path(out_base) / "song.wav"))
        tr.out_dir_edit.setText(str(Path(out_base) / "transcription"))
        # last-used tabs
        geom = s.value("window/geometry")
        if geom is not None:
            try:
                self.restoreGeometry(geom)
            except Exception:
                pass
        # last audio / caption / lyrics kept out of settings on purpose

    def _save_settings(self):
        s = self.settings
        gen = self.generate_tab
        st = self.settings_tab
        s.setValue("window/geometry", self.saveGeometry())
        s.setValue("flags/resident", self.worker.resident)
        s.setValue("flags/auto_unload", self.worker.auto_unload)
        s.setValue("flags/autoload_music", self.models_tab.autoload_check.isChecked())
        s.setValue("flags/streaming", gen.streaming_check.isChecked())
        s.setValue("audio/volume", gen.volume_slider.value())
        s.setValue("defaults/sampler", gen.sampler_combo.currentData())
        s.setValue("defaults/steps", gen.steps_spin.value())
        s.setValue("defaults/context", gen.context_spin.value())
        s.setValue("defaults/out_dir", st.default_out_dir.text().strip())

    def _startup(self):
        self.worker.submit("state", _job_state)
        if self.models_tab.autoload_check.isChecked() and self.worker.resident:
            ctx = int(self.generate_tab.context_spin.value())
            self.submit_job("load", lambda w: _job_load(w, ["lm", "dit", "decoder"], ctx))
            self.set_status("启动时常驻载入音乐权重…")

    # ---- status/log plumbing ----
    def set_status(self, text: str):
        self.status.setText(text)

    def on_worker_log(self, job_id: str, line: str):
        if job_id == "transcribe":
            self.transcribe_tab.append_log(line)
        elif job_id == "load" or job_id == "unload":
            self.models_tab.append_log(line)
        elif job_id == "gen":
            self.generate_tab.append_log(line)
        else:
            self.generate_tab.append_log(line)

    def on_worker_progress(self, job_id: str, value: int):
        if job_id == "transcribe":
            self.transcribe_tab.on_progress(value)
        elif job_id == "gen":
            self.generate_tab.on_progress(value)

    def on_worker_audio(self, job_id: str, data: bytes):
        if job_id == "gen":
            self.player.feed_bytes(data)

    def on_worker_stream(self, job_id: str, committed: int, target: int):
        if job_id == "gen":
            self.generate_tab.on_stream_progress(committed, target)

    def on_worker_busy(self, job_id: str):
        self.busy_jobs.add(job_id)
        if job_id == "gen":
            self.set_status("生成歌曲中…")
        elif job_id == "transcribe":
            self.set_status("扒谱中…")
        elif job_id in ("load", "unload"):
            self.set_status("模型权重载入/卸载中…")

    def on_worker_done(self, job_id: str, result):
        self.busy_jobs.discard(job_id)
        if job_id == "gen":
            self.generate_tab.on_done(result)
            self.set_status(f"生成完成：{result['out_path']}  ({result['elapsed']:.1f}s)")
        elif job_id == "transcribe":
            self.transcribe_tab.on_done(result)
            self.set_status(f"扒谱完成，用时 {result['elapsed']:.1f}s")
        elif job_id in ("load", "unload"):
            self.set_status("模型状态已更新")
        elif job_id == "state":
            self.set_status("就绪")
        self._clear_exclusive(job_id)

    def on_worker_error(self, job_id: str, message: str):
        self.busy_jobs.discard(job_id)
        if job_id == "gen":
            self.player.stop()
            self.generate_tab.on_error(message)
        elif job_id == "transcribe":
            self.transcribe_tab.on_error(message)
        else:
            self.models_tab.append_log("[错误] " + message)
            QMessageBox.critical(self, "操作失败", message)
        self.set_status("任务失败")
        self._clear_exclusive(job_id)

    def on_worker_state(self, state: dict):
        self.models_tab.apply_state(state)
        loaded = state.get("loaded") or []
        if loaded:
            self.header_status.setText(f"已载入: {', '.join(loaded)}  ({state.get('gib', 0):.2f} GiB)")
        else:
            self.header_status.setText("未载入模型")

    # ---- job submission ----
    def submit_job(self, job_id: str, fn, exclusive: bool = False):
        if exclusive:
            if self.exclusive_job is not None:
                self.set_status(f"已有任务在运行（{self.exclusive_job}），请稍候…")
                return False
            self.exclusive_job = job_id
        self.worker.submit(job_id, fn)
        return True

    def _clear_exclusive(self, job_id: str):
        if self.exclusive_job == job_id:
            self.exclusive_job = None

    # ---- shared options ----
    def on_resident_toggled(self, checked: bool):
        checked = bool(checked)
        self.worker.resident = checked
        for w in (self.models_tab.resident_check, self.transcribe_tab.resident_check_tr):
            if w.isChecked() != checked:
                w.blockSignals(True)
                w.setChecked(checked)
                w.blockSignals(False)
        if checked and self.models_tab.autoload_check.isChecked():
            pass
        self.set_status("常驻载入权重：" + ("开启（任务结束后保留权重）" if checked else "关闭（每次任务按需载入/卸载）"))

    def on_auto_unload_toggled(self, checked: bool):
        checked = bool(checked)
        self.worker.auto_unload = checked
        for w in (self.models_tab.auto_unload_check, self.transcribe_tab.auto_unload_check):
            if w.isChecked() != checked:
                w.blockSignals(True)
                w.setChecked(checked)
                w.blockSignals(False)
        self.set_status("扒谱前自动卸载音乐模型权重：" + ("开启" if checked else "关闭"))

    def update_model_paths(self, paths: dict):
        self.settings.setValue("paths/lm", paths["lm_path"])
        self.settings.setValue("paths/dit", paths["dit_path"])
        self.settings.setValue("paths/decoder", paths["decoder_path"])
        self.settings.setValue("paths/sheetsage2", paths.get("sheetsage2_gguf") or "")
        self.worker.update_paths(paths)

    # ---- lifecycle ----
    def closeEvent(self, event):
        try:
            self._save_settings()
        except Exception:
            pass
        try:
            self.player.shutdown()
        except Exception:
            pass
        if self.worker.isRunning() and (self.busy_jobs or self.exclusive_job):
            answer = QMessageBox.question(
                self, "任务仍在运行", "模型任务仍在运行，确定要退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.terminate()
            self.worker.wait(3000)
        else:
            try:
                self.worker.shutdown()
            except Exception:
                pass
        super().closeEvent(event)


def main(argv=None):
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "TensorLibrary.ACEMusicStudio"
            )
        except Exception:
            pass
    app = QApplication(sys.argv if argv is None else argv)
    app.setOrganizationName("TensorLibrary")
    app.setApplicationName("ACEMusicStudio")
    app.setStyleSheet(
        "QGroupBox { font-weight: bold; border: 1px solid #c9c9c9; border-radius: 6px; "
        "margin-top: 8px; padding-top: 8px; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
        "QPushButton#primary { font-weight: bold; padding: 6px 14px; }"
    )
    win = MainWindow()
    win.show()
    selftest_ms = os.environ.get("ACEMUSIC_GUI_SELFTEST")
    if selftest_ms:
        QTimer.singleShot(int(selftest_ms), win.close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
