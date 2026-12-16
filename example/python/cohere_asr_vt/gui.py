"""PyQt6 GUI for Cohere Transcribe 2.0 -> SRT.

Two modes:
  1. pick one video/audio file  -> transcribe -> write one .srt
  2. pick a folder              -> batch all media files -> write .srt next to each

Audio conversion is done entirely in memory:
  * audio files: librosa (16 kHz mono)
  * video files / unsupported audio: ffmpeg -> raw f32le piped to stdout -> numpy
No temporary audio files are written; the only files saved are the final .srt.

Run:
    python example/python/cohere_asr_vt/gui.py
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # example/python

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from cohere_asr_vt import _paths
from cohere_asr_vt.asr import CohereAsr
from cohere_asr_vt.audio_io import (
    AUDIO_EXTS, VIDEO_EXTS, decode_audio_memory, list_media_files,
)
from cohere_asr_vt.sentences import sentence_segments, to_srt

LANGUAGES = [
    ("自动检测", None),
    ("中文 zh", "zh"),
    ("日语 ja", "ja"),
    ("英语 en", "en"),
    ("韩语 ko", "ko"),
    ("法语 fr", "fr"),
    ("德语 de", "de"),
    ("西班牙语 es", "es"),
    ("意大利语 it", "it"),
    ("葡萄牙语 pt", "pt"),
    ("荷兰语 nl", "nl"),
    ("波兰语 pl", "pl"),
    ("希腊语 el", "el"),
    ("阿拉伯语 ar", "ar"),
    ("越南语 vi", "vi"),
]


def _ext_filter() -> str:
    exts = sorted(VIDEO_EXTS | AUDIO_EXTS)
    pats = " ".join("*" + e for e in exts)
    return f"媒体文件 ({pats});;所有文件 (*.*)"


class TranscribeWorker(QThread):
    sig_log = pyqtSignal(str)
    sig_progress = pyqtSignal(int, int)       # current, total
    sig_finished = pyqtSignal(bool, str)      # cancelled, summary

    def __init__(self, params: dict, tasks: list[tuple[str, str]]):
        super().__init__()
        self.params = params
        self.tasks = tasks
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        p = self.params
        tasks = self.tasks
        total = len(tasks)
        ok = skipped = failed = 0
        cancelled = False
        try:
            self.sig_log.emit(
                f"加载模型: {p['model_dir']}  dtype={p['dtype']} 语言={p['language'] or 'auto'} ...")
            t0 = time.perf_counter()
            asr = CohereAsr(p["model_dir"], dtype=p["dtype"], verbose=False)
            self.sig_log.emit(f"模型加载完成，用时 {time.perf_counter() - t0:.2f}s")

            for idx, (inp, out) in enumerate(tasks):
                if self._stop:
                    cancelled = True
                    break
                self.sig_progress.emit(idx, total)
                if os.path.exists(out) and not p["overwrite"]:
                    skipped += 1
                    self.sig_log.emit(f"[{idx + 1}/{total}] 已存在 SRT，跳过: {out}")
                    self.sig_progress.emit(idx + 1, total)
                    continue

                self.sig_log.emit(f"[{idx + 1}/{total}] 读取音频(内存): {inp}")
                t1 = time.perf_counter()
                try:
                    wav = decode_audio_memory(inp)
                    dur = len(wav) / 16000.0
                    self.sig_log.emit(f"    音频 {dur:.2f}s，开始识别...")
                    res = asr.transcribe(
                        wav,
                        language=p["language"],
                        transcript_mode=p["transcript_mode"],
                        word_timestamps=True,
                    )
                    segs = sentence_segments(
                        res["words"], text=res["text"], language=p["language"],
                        max_duration=p["max_duration"], max_chars=p["max_chars"],
                        pause_threshold=p["pause_threshold"], long_pause=p["long_pause"],
                    )
                    srt = to_srt(segs)
                    out_dir = os.path.dirname(os.path.abspath(out))
                    os.makedirs(out_dir, exist_ok=True)
                    with open(out, "w", encoding="utf-8", newline="\n") as f:
                        f.write(srt)
                    ok += 1
                    preview = res["text"][:80].replace("\n", " ")
                    self.sig_log.emit(
                        f"    OK: {len(segs)} 句 / {len(res['words'])} 词，"
                        f"识别 {res['total_ms']:.0f} ms，本文件 {time.perf_counter() - t1:.2f}s")
                    self.sig_log.emit(f"    文本: {preview}{'...' if len(res['text']) > 80 else ''}")
                    self.sig_log.emit(f"    -> {out}")
                    del wav
                except Exception as exc:
                    failed += 1
                    self.sig_log.emit(f"    [失败] {type(exc).__name__}: {exc}")
                self.sig_progress.emit(idx + 1, total)
        except Exception as exc:
            failed += 1
            self.sig_log.emit(f"[错误] 任务中止: {type(exc).__name__}: {exc}")
        summary = f"完成: 成功 {ok}，跳过 {skipped}，失败 {failed}" + ("（已取消）" if cancelled else "")
        self.sig_log.emit(summary)
        self.sig_finished.emit(cancelled, summary)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cohere Transcribe 2.0 — 音视频转 SRT")
        self.resize(920, 760)
        self.worker: TranscribeWorker | None = None
        self._last_dir = _paths.ROOT
        self._build_ui()

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)

        # ---- model / recognition settings
        g_model = QGroupBox("模型与识别设置")
        grid = QGridLayout(g_model)
        grid.addWidget(QLabel("模型目录:"), 0, 0)
        self.ed_model = QLineEdit(_paths.MODEL_DIR)
        grid.addWidget(self.ed_model, 0, 1, 1, 3)
        btn_model = QPushButton("浏览...")
        btn_model.clicked.connect(self._browse_model)
        grid.addWidget(btn_model, 0, 4)

        grid.addWidget(QLabel("权重精度:"), 1, 0)
        self.cb_dtype = QComboBox()
        self.cb_dtype.addItem("f16 权重 + f32 累加（推荐：精度同 f32，约 4 GiB 显存）", "f16")
        self.cb_dtype.addItem("f32 权重（精度参考，约 8 GiB 显存）", "f32")
        grid.addWidget(self.cb_dtype, 1, 1)

        grid.addWidget(QLabel("语言:"), 1, 2)
        self.cb_language = QComboBox()
        for label, code in LANGUAGES:
            self.cb_language.addItem(label, code)
        grid.addWidget(self.cb_language, 1, 3)

        grid.addWidget(QLabel("转写模式:"), 1, 4)
        self.cb_mode = QComboBox()
        self.cb_mode.addItem("verbatim（保留语气词）", "verbatim")
        self.cb_mode.addItem("clean（去语气词）", "clean")
        grid.addWidget(self.cb_mode, 1, 5)
        lay.addWidget(g_model)

        # ---- sentence / batch options
        g_opt = QGroupBox("分句与批量选项")
        og = QGridLayout(g_opt)
        og.addWidget(QLabel("最大字符数:"), 0, 0)
        self.sp_max_chars = QSpinBox()
        self.sp_max_chars.setRange(5, 1000)
        self.sp_max_chars.setValue(60)
        og.addWidget(self.sp_max_chars, 0, 1)
        og.addWidget(QLabel("最大时长(秒):"), 0, 2)
        self.sp_max_dur = QDoubleSpinBox()
        self.sp_max_dur.setRange(1.0, 120.0)
        self.sp_max_dur.setDecimals(1)
        self.sp_max_dur.setValue(12.0)
        og.addWidget(self.sp_max_dur, 0, 3)
        og.addWidget(QLabel("中等停顿(秒):"), 0, 4)
        self.sp_pause = QDoubleSpinBox()
        self.sp_pause.setRange(0.1, 10.0)
        self.sp_pause.setSingleStep(0.1)
        self.sp_pause.setDecimals(2)
        self.sp_pause.setValue(0.8)
        og.addWidget(self.sp_pause, 0, 5)
        og.addWidget(QLabel("长停顿(秒):"), 0, 6)
        self.sp_long_pause = QDoubleSpinBox()
        self.sp_long_pause.setRange(0.2, 20.0)
        self.sp_long_pause.setSingleStep(0.1)
        self.sp_long_pause.setDecimals(2)
        self.sp_long_pause.setValue(1.5)
        og.addWidget(self.sp_long_pause, 0, 7)

        self.cb_recurse = QCheckBox("批量时递归子文件夹")
        self.cb_recurse.setChecked(True)
        og.addWidget(self.cb_recurse, 1, 0, 1, 3)
        self.cb_overwrite = QCheckBox("批量时覆盖已有 SRT")
        self.cb_overwrite.setChecked(False)
        og.addWidget(self.cb_overwrite, 1, 3, 1, 3)
        lay.addWidget(g_opt)

        # ---- actions
        g_act = QGroupBox("任务")
        al = QVBoxLayout(g_act)
        row = QHBoxLayout()
        self.btn_single = QPushButton("选择视频/音频 → 生成 SRT")
        self.btn_single.setMinimumHeight(42)
        self.btn_single.clicked.connect(self._pick_single)
        row.addWidget(self.btn_single, 2)

        self.btn_batch = QPushButton("选择文件夹 → 批量生成 SRT")
        self.btn_batch.setMinimumHeight(42)
        self.btn_batch.clicked.connect(self._pick_folder)
        row.addWidget(self.btn_batch, 2)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setMinimumHeight(42)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        row.addWidget(self.btn_cancel, 1)
        al.addLayout(row)

        prow = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setValue(0)
        prow.addWidget(self.progress, 1)
        self.lbl_status = QLabel("就绪")
        self.lbl_status.setMinimumWidth(220)
        prow.addWidget(self.lbl_status)
        al.addLayout(prow)
        lay.addWidget(g_act)

        # ---- log
        g_log = QGroupBox("日志")
        ll = QVBoxLayout(g_log)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFont(QFont("Consolas", 9))
        ll.addWidget(self.log_view)
        lay.addWidget(g_log, 1)

        self._log("说明：音视频解码全部在内存中完成（音频用 librosa，视频/不支持的音频用 ffmpeg 管道），")
        self._log("      不会写临时音频文件；落盘的只有最终 .srt。")
        self._log("      单文件模式：选择媒体文件后自行选择保存的 .srt 路径。")
        self._log("      批量模式：每个媒体文件旁生成同名 .srt。")

    # ------------------------------------------------------------- actions
    def _browse_model(self):
        d = QFileDialog.getExistingDirectory(self, "选择模型目录", self.ed_model.text() or _paths.ROOT)
        if d:
            self.ed_model.setText(d)

    def _pick_single(self):
        if self._busy():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频或音频文件", self._last_dir, _ext_filter())
        if not path:
            return
        self._last_dir = os.path.dirname(path) or self._last_dir
        default_srt = os.path.splitext(path)[0] + ".srt"
        out, _ = QFileDialog.getSaveFileName(self, "保存 SRT", default_srt, "SRT 字幕 (*.srt)")
        if not out:
            return
        if not out.lower().endswith(".srt"):
            out += ".srt"
        self._start_worker([(path, out)], overwrite=True)

    def _pick_folder(self):
        if self._busy():
            return
        folder = QFileDialog.getExistingDirectory(self, "选择文件夹", self._last_dir)
        if not folder:
            return
        self._last_dir = folder
        files = list_media_files(folder, recursive=self.cb_recurse.isChecked())
        if not files:
            QMessageBox.information(
                self, "没有媒体文件",
                "该文件夹内没有找到支持的视频/音频文件。\n支持扩展名: "
                + " ".join(sorted(VIDEO_EXTS | AUDIO_EXTS)))
            return
        tasks = []
        used = set()
        for f in files:
            base = os.path.splitext(f)[0]
            out = base + ".srt"
            key = os.path.normcase(os.path.abspath(out))
            if key in used:
                ext = os.path.splitext(f)[1].lstrip(".")
                out = f"{base}_{ext}.srt"
                key = os.path.normcase(os.path.abspath(out))
                k = 2
                while key in used:
                    out = f"{base}_{ext}_{k}.srt"
                    key = os.path.normcase(os.path.abspath(out))
                    k += 1
            used.add(key)
            tasks.append((f, out))
        self._log(f"扫描到 {len(tasks)} 个媒体文件（{'递归子目录' if self.cb_recurse.isChecked() else '仅当前目录'}）")
        self._start_worker(tasks, overwrite=self.cb_overwrite.isChecked())

    def _collect_params(self) -> dict:
        return {
            "model_dir": self.ed_model.text().strip(),
            "dtype": self.cb_dtype.currentData(),
            "language": self.cb_language.currentData(),
            "transcript_mode": self.cb_mode.currentData(),
            "max_chars": int(self.sp_max_chars.value()),
            "max_duration": float(self.sp_max_dur.value()),
            "pause_threshold": float(self.sp_pause.value()),
            "long_pause": float(self.sp_long_pause.value()),
            "overwrite": bool(self.cb_overwrite.isChecked()),
        }

    def _start_worker(self, tasks: list[tuple[str, str]], overwrite: bool):
        if self._busy():
            return
        params = self._collect_params()
        params["overwrite"] = overwrite
        md = params["model_dir"]
        if not os.path.isdir(md):
            QMessageBox.warning(self, "模型目录不存在", f"模型目录不存在:\n{md}")
            return
        if not os.path.isfile(os.path.join(md, "model.safetensors")):
            QMessageBox.warning(
                self, "模型文件缺失",
                f"没有在模型目录中找到 model.safetensors:\n{md}")
            return
        self._set_running(True)
        self.progress.setRange(0, len(tasks))
        self.progress.setValue(0)
        self.lbl_status.setText(f"准备处理 {len(tasks)} 个文件...")
        self._log("-" * 70)
        self._log(f"开始任务：{len(tasks)} 个文件，模型={md}，dtype={params['dtype']}")

        w = TranscribeWorker(params, tasks)
        w.sig_log.connect(self._on_log)
        w.sig_progress.connect(self._on_progress)
        w.sig_finished.connect(self._on_job_finished)
        w.finished.connect(self._on_thread_finished)
        self.worker = w
        w.start()

    def _cancel(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText("正在取消（当前文件完成后停止）...")
            self._log("已请求取消：将在当前文件处理完成后停止。")

    def _busy(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _set_running(self, running: bool):
        self.btn_single.setEnabled(not running)
        self.btn_batch.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.ed_model.setEnabled(not running)
        self.cb_dtype.setEnabled(not running)
        self.cb_language.setEnabled(not running)
        self.cb_mode.setEnabled(not running)

    # -------------------------------------------------------------- slots
    def _log(self, msg: str):
        self.log_view.appendPlainText(msg)
        sb = self.log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_log(self, msg: str):
        self._log(msg)

    def _on_progress(self, cur: int, total: int):
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(cur)
        self.lbl_status.setText(f"进度 {cur}/{total}")

    def _on_job_finished(self, cancelled: bool, summary: str):
        self.lbl_status.setText(summary)
        if cancelled:
            QMessageBox.information(self, "已取消", summary)
        elif "失败 0" in summary:
            QMessageBox.information(self, "完成", summary)
        else:
            QMessageBox.warning(self, "完成（有失败项）", summary + "\n\n详情见日志。")

    def _on_thread_finished(self):
        self.worker = None
        self._set_running(False)
        if self.progress.value() == 0:
            self.lbl_status.setText("就绪")

    def closeEvent(self, event):
        if self._busy():
            ret = QMessageBox.question(
                self, "退出", "任务仍在运行，确定退出吗？\n（会请求在当前文件完成后停止）")
            if ret != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.request_stop()
            self.worker.wait(2000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
