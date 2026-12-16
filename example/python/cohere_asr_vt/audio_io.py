"""In-memory audio decoding for the Cohere ASR GUI / CLI.

Converts any media file to 16 kHz mono float32 numpy WITHOUT writing temp files:
  * audio files: decoded by librosa (resampled to 16k mono in memory)
  * video files / unsupported audio: ffmpeg decodes to raw f32le 16k mono
    piped to stdout and read straight into a numpy array

Only the final SRT is ever written to disk by the GUI.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np

VIDEO_EXTS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v", ".mpg",
    ".mpeg", ".wmv", ".3gp", ".rmvb", ".rm", ".vob", ".ogv", ".mts", ".m2ts",
}
AUDIO_EXTS = {
    ".wav", ".wave", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
    ".aiff", ".aif", ".ape", ".alac", ".amr", ".ac3", ".mka", ".au", ".caf",
}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

SAMPLE_RATE = 16000


def is_media_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in MEDIA_EXTS


def list_media_files(folder: str, recursive: bool = True) -> list[str]:
    """All video/audio files under `folder` (sorted, case-insensitive)."""
    out = []
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for fn in files:
                p = os.path.join(root, fn)
                if is_media_file(p):
                    out.append(p)
    else:
        for fn in os.listdir(folder):
            p = os.path.join(folder, fn)
            if os.path.isfile(p) and is_media_file(p):
                out.append(p)
    out.sort(key=lambda p: p.lower())
    return out


def find_ffmpeg() -> str:
    for env in ("COHERE_ASR_FFMPEG", "FFMPEG_BIN"):
        val = os.environ.get(env)
        if val:
            if os.path.isfile(val):
                return val
            found = shutil.which(val)
            if found:
                return found
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "未找到 ffmpeg。请把 ffmpeg 加入 PATH，或设置环境变量 FFMPEG_BIN 为 ffmpeg.exe 的完整路径。"
    )


def _ffmpeg_decode(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """ffmpeg -> raw f32le mono 16k on stdout -> numpy (no temporary file)."""
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", path,
        "-vn", "-map", "0:a:0",
        "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg 解码失败: {err or f'exit code {proc.returncode}'}")
    raw = proc.stdout
    n = len(raw) // 4
    if n <= 0:
        raise RuntimeError("ffmpeg 没有输出任何音频数据（文件可能没有音轨）")
    wav = np.frombuffer(raw, dtype="<f4", count=n).astype(np.float32, copy=True)
    return np.ascontiguousarray(wav)


def decode_audio_memory(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode video/audio file to 16 kHz mono float32 numpy, entirely in memory.

    Audio extensions are decoded with librosa first (user-requested); video and
    any audio format librosa can't decode fall back to ffmpeg piped to stdout.
    """
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    lib_error = None
    if ext in AUDIO_EXTS:
        try:
            import librosa
            wav, _ = librosa.load(path, sr=sample_rate, mono=True)
            return np.ascontiguousarray(wav, dtype=np.float32)
        except Exception as exc:  # unsupported codec / backend missing -> ffmpeg
            lib_error = exc
    try:
        return _ffmpeg_decode(path, sample_rate=sample_rate)
    except Exception as ffmpeg_exc:
        if lib_error is not None:
            raise RuntimeError(
                f"librosa 解码失败: {lib_error}; ffmpeg 回退也失败: {ffmpeg_exc}"
            ) from ffmpeg_exc
        raise
