#!/usr/bin/env python3
"""Package a precompiled vulkantorch Python extension into a PEP 427 .whl file.

Pure-stdlib packager (no build/setuptools/scikit-build required) that bundles
`vulkantorch/*.py` plus a single compiled `_vulkantorch` extension (.pyd or .so)
into a clean, pip-installable binary wheel.

Usage:
    python tools/package_wheel.py \
        --ext vulkantorch/_vulkantorch.cp312-win_amd64.pyd \
        --version 0.1.0 \
        --out-dir dist/wheels
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import zipfile
from pathlib import Path
from typing import List, Tuple


def normalize_version(raw: str) -> str:
    """Convert a git tag (e.g. 'v0.1.0', 'v0.0.1b1', 'v0.0.1-beta.1') into a strict PEP 440 version."""
    v = raw.strip().lstrip("vV")
    # Strict PEP 440 match: N(.N)*[(a|b|rc)N][.postN][.devN]
    m = re.match(
        r"^(\d+(?:\.\d+)*)(?:[.\-_]?(alpha|beta|rc|a|b)[.\-_]?(\d*))?(?:[.\-_]?(post|dev)[.\-_]?(\d*))?$",
        v,
        re.IGNORECASE,
    )
    if not m:
        return "0.0.0.dev0"
    base, pre_kind, pre_num, post_kind, post_num = m.groups()
    out = base
    if pre_kind:
        k = pre_kind.lower()
        k = {"alpha": "a", "beta": "b"}.get(k, k)
        out += f"{k}{pre_num or '0'}"
    if post_kind:
        out += f".{post_kind.lower()}{post_num or '0'}"
    return out


def infer_tags(ext_name: str) -> Tuple[str, str, str]:
    """Infer (py_tag, abi_tag, plat_tag) from a CPython extension filename."""
    # Windows: _vulkantorch.cp312-win_amd64.pyd
    m = re.search(r"\.(cp\d+)-(win_amd64|win32|win_arm64)\.pyd$", ext_name)
    if m:
        cp, plat = m.group(1), m.group(2)
        return cp, cp, plat

    # Linux: _vulkantorch.cpython-312-x86_64-linux-gnu.so
    m = re.search(r"\.cpython-(\d+)-([a-z0-9_]+)-linux-[a-z0-9_]+\.so$", ext_name)
    if m:
        cp = f"cp{m.group(1)}"
        arch = m.group(2)
        return cp, cp, f"linux_{arch}"

    # macOS: _vulkantorch.cpython-312-darwin.so
    m = re.search(r"\.cpython-(\d+)-darwin\.so$", ext_name)
    if m:
        cp = f"cp{m.group(1)}"
        return cp, cp, "macosx_11_0_arm64"

    raise ValueError(f"Cannot infer PEP 427 wheel tags from extension filename: {ext_name}")


def record_entry(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def build_wheel(pkg_dir: Path, ext_path: Path, version: str, out_dir: Path, plat_override: str = "") -> Path:
    ver = normalize_version(version)
    py_tag, abi_tag, plat_tag = infer_tags(ext_path.name)
    if plat_override:
        plat_tag = plat_override

    dist_name = "vulkantorch"
    tag = f"{py_tag}-{abi_tag}-{plat_tag}"
    whl_name = f"{dist_name}-{ver}-{tag}.whl"
    dist_info = f"{dist_name}-{ver}.dist-info"

    out_dir.mkdir(parents=True, exist_ok=True)
    whl_path = out_dir / whl_name

    metadata = "\n".join([
        "Metadata-Version: 2.1",
        f"Name: {dist_name}",
        f"Version: {ver}",
        "Summary: PyTorch-style tensor & inference library on ggml's Vulkan backend",
        "Home-page: https://github.com/Rafa00127/VULKAN-TORCH",
        "Requires-Python: >=3.11",
        "Requires-Dist: numpy>=1.24",
        "",
    ]).encode("utf-8")

    wheel_meta = "\n".join([
        "Wheel-Version: 1.0",
        "Generator: vulkantorch-package-wheel",
        "Root-Is-Purelib: false",
        f"Tag: {tag}",
        "",
    ]).encode("utf-8")

    records: List[str] = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        # 1. Pure Python package files
        for py_file in sorted(pkg_dir.glob("*.py")):
            arc = f"{dist_name}/{py_file.name}"
            data = py_file.read_bytes()
            zf.writestr(arc, data)
            records.append(record_entry(arc, data))

        # 2. Single matching compiled extension
        ext_arc = f"{dist_name}/{ext_path.name}"
        ext_data = ext_path.read_bytes()
        zi = zipfile.ZipInfo(ext_arc)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o100755 << 16  # preserve executable bit on Linux
        zf.writestr(zi, ext_data)
        records.append(record_entry(ext_arc, ext_data))

        # 3. dist-info metadata
        for fname, content in (("METADATA", metadata), ("WHEEL", wheel_meta)):
            arc = f"{dist_info}/{fname}"
            zf.writestr(arc, content)
            records.append(record_entry(arc, content))

        rec_arc = f"{dist_info}/RECORD"
        records.append(f"{rec_arc},,")
        zf.writestr(rec_arc, ("\n".join(records) + "\n").encode("utf-8"))

    return whl_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Package precompiled vulkantorch extension into a .whl")
    ap.add_argument("--pkg-dir", default="vulkantorch", help="Path to vulkantorch Python package directory")
    ap.add_argument("--ext", required=True, help="Path to compiled _vulkantorch*.pyd or *.so file")
    ap.add_argument("--version", default="0.1.0", help="Package version or git tag (e.g. v0.1.0)")
    ap.add_argument("--out-dir", default="dist/wheels", help="Output directory for .whl")
    ap.add_argument("--plat-tag", default="", help="Optional platform tag override")
    args = ap.parse_args()

    whl = build_wheel(Path(args.pkg_dir), Path(args.ext), args.version, Path(args.out_dir), args.plat_tag)
    mb = whl.stat().st_size / (1024 * 1024)
    print(f"Built wheel: {whl} ({mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
