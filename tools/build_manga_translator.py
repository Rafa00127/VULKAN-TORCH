#!/usr/bin/env python
"""Build the portable manga translator (PyInstaller onedir + zip).

    python tools/build_manga_translator.py [--no-zip] [--skip-selftest]

Output:
    dist/MangaTranslator/
        MangaTranslator.exe
        _internal/...          (PyInstaller runtime, Python, Qt, cv2, numpy, vulkantorch pyd, fonts)
        models/                (manga_det/manga_rec/bubble/lama gguf + ppocrv6_dict.txt + licenses)
        config.json            (API settings template)
    dist/MangaTranslator-portable-win64.zip

Verification: runs `MangaTranslator.exe --selftest <漫画3.png> <tmp.png>` from a
temporary directory outside the repo (no Python needed) and checks the PNG.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "MangaTranslator"
DIST = os.path.join(ROOT, "dist")
WORK = os.path.join(ROOT, "build", "pyinstaller-manga")
APP_DIR = os.path.join(DIST, NAME)

MODELS = [
    "manga_det.f32.gguf",
    "manga_rec.f32.gguf",
    "ppocrv6_dict.txt",
    "bubble.f32.gguf",
    "lama.f32.gguf",
]

LICENSES_TEXT = """\
Bundled model / asset licenses
==============================
models/manga_det.f32.gguf, models/manga_rec.f32.gguf, models/ppocrv6_dict.txt
  PP-OCRv6-Manga (neavo/PP-OCRv6-Manga) - Apache License 2.0
models/bubble.f32.gguf
  SegmentationBubble-ONNX (neavo/SegmentationBubble-ONNX-FP32, YOLO11n-seg, class "balloon")
  - CC-BY-NC-4.0 (non-commercial use only)
models/lama.f32.gguf
  LaMa-Large-ONNX-FP32 (neavo/LaMa-Large-ONNX-FP32, re-export of dreMaz/AnimeMangaInpainting)
  - MIT License
_internal/manga_vt/assets/fonts/NotoSansCJKsc-Regular.otf
  Noto Sans CJK SC - SIL Open Font License 1.1 (see LICENSE.txt next to the font)
Application UI: PyQt6 - GPL v3 (or commercial license from Riverbank Computing)
Code: see the repository's LICENSE.
"""

CONFIG_TEMPLATE = {
    "api_base": "https://api.openai.com/v1",
    "api_key": "",
    "model": "",
    "temperature": 0.3,
    "lang": "zh",
    "font": "",
    "glossary": {},
}


def run(cmd, **kw):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--skip-selftest", action="store_true")
    ap.add_argument("--no-clean", action="store_true")
    a = ap.parse_args()

    model_dir = os.path.join(ROOT, "model", "manga")
    for m in MODELS:
        p = os.path.join(model_dir, m)
        if not os.path.isfile(p):
            print(f"error: missing model file {p}", file=sys.stderr)
            return 1
    fonts = os.path.join(ROOT, "example", "python", "manga_vt", "assets", "fonts")
    if not any(f.endswith((".otf", ".ttc", ".ttf")) for f in os.listdir(fonts)):
        print(f"error: no font in {fonts}", file=sys.stderr)
        return 1

    # keep the user's config.json across rebuilds (PyInstaller wipes dist/MangaTranslator)
    cfg_path_existing = os.path.join(APP_DIR, "config.json")
    keep_cfg = None
    if os.path.isfile(cfg_path_existing):
        try:
            with open(cfg_path_existing, encoding="utf-8") as f:
                keep_cfg = f.read()
        except Exception:
            keep_cfg = None

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--onedir", "--windowed",
        "--name", NAME,
        "--distpath", DIST,
        "--workpath", WORK,
        "--specpath", WORK,
        "--paths", ROOT,
        "--paths", os.path.join(ROOT, "example", "python"),
        "--collect-data", "vulkantorch",
        "--collect-all", "numpy",
        "--hidden-import", "vulkantorch._vulkantorch",
        "--hidden-import", "pyclipper",
        "--collect-submodules", "manga_vt",
        "--exclude-module", "matplotlib",
        "--exclude-module", "numba",
        "--exclude-module", "llvmlite",
        "--exclude-module", "scipy",
        "--exclude-module", "lxml",
        "--exclude-module", "jinja2",
        "--exclude-module", "bcrypt",
        "--exclude-module", "cryptography",
        "--exclude-module", "tkinter",
        "--exclude-module", "pandas",
        "--exclude-module", "IPython",
        "--add-data", f"{fonts};manga_vt/assets/fonts",
        os.path.join(ROOT, "example", "python", "manga_vt", "app.py"),
    ]
    if not a.no_clean:
        cmd.append("--clean")
    t0 = time.time()
    run(cmd, cwd=ROOT)
    print(f"PyInstaller done in {time.time() - t0:.0f}s")

    # models + config + licenses next to the exe
    dst_models = os.path.join(APP_DIR, "models")
    os.makedirs(dst_models, exist_ok=True)
    for m in MODELS:
        shutil.copy2(os.path.join(model_dir, m), os.path.join(dst_models, m))
    with open(os.path.join(dst_models, "LICENSES.txt"), "w", encoding="utf-8") as f:
        f.write(LICENSES_TEXT)
    cfg_path = os.path.join(APP_DIR, "config.json")
    if keep_cfg is not None:
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(keep_cfg)
        print("kept existing config.json")
    else:
        import json
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(CONFIG_TEMPLATE, f, ensure_ascii=False, indent=1)

    exe = os.path.join(APP_DIR, NAME + ".exe")
    if not os.path.isfile(exe):
        print(f"error: exe not found: {exe}", file=sys.stderr)
        return 1

    # --- selftest in an isolated temp copy (no repo, no python on PATH) ---
    if not a.skip_selftest:
        src_img = os.path.join(ROOT, "视觉测试案例", "漫画3.png")
        if not os.path.isfile(src_img):
            cands = [f for f in os.listdir(os.path.join(ROOT, "视觉测试案例"))
                     if f.endswith(".png")]
            src_img = os.path.join(ROOT, "视觉测试案例", sorted(cands)[0])
        tmp = tempfile.mkdtemp(prefix="manga_selftest_")
        print(f"selftest in {tmp} ...")
        target = os.path.join(tmp, NAME)
        shutil.copytree(APP_DIR, target)
        out_img = os.path.join(tmp, "out.png")
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(
            [os.path.join(target, "_internal")]
            + [p for p in env.get("PATH", "").split(os.pathsep)
               if "python" not in p.lower()])
        env.pop("PYTHONPATH", None)
        try:
            r = subprocess.run([os.path.join(target, NAME + ".exe"), "--selftest",
                                src_img, out_img], cwd=tmp, env=env,
                               capture_output=True, timeout=180)
            rc = r.returncode
            err = r.stderr.decode("utf-8", "replace")[-2000:]
            out = r.stdout.decode("utf-8", "replace")[-2000:]
        except subprocess.TimeoutExpired as e:
            rc, err, out = -9, "TIMEOUT (windowed error dialog?)", ""
        ok = (rc == 0 and os.path.isfile(out_img)
              and os.path.getsize(out_img) > 10000)
        print(f"selftest rc={rc} out={os.path.getsize(out_img) if os.path.isfile(out_img) else 0} bytes")
        if not ok:
            print("stderr:", err)
            print("stdout:", out)
            subprocess.run(["taskkill", "/F", "/IM", NAME + ".exe"],
                           capture_output=True)
            return 1
        shutil.rmtree(tmp, ignore_errors=True)

    if not a.no_zip:
        zip_base = os.path.join(DIST, NAME + "-portable-win64")
        if os.path.isfile(zip_base + ".zip"):
            os.remove(zip_base + ".zip")
        shutil.make_archive(zip_base, "zip", root_dir=DIST, base_dir=NAME)
        print(f"zip: {zip_base}.zip ({os.path.getsize(zip_base + '.zip') / 1e6:.1f} MB)")
    print("done:", APP_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
