"""CLI for the manga translator.

    python example/python/manga_vt/cli.py page.png -o page_zh.png --fake-translate
    python example/python/manga_vt/cli.py page.png --api-base https://api.openai.com/v1 \
        --api-key $KEY --model gpt-4o-mini
    python example/python/manga_vt/cli.py pages/*.png -o out_dir/

Config (optional): json file at MANGA_CONFIG or <repo>/manga_translator_config.json
with keys api_base, api_key, model, temperature, lang, glossary, font.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

if __package__ in (None, ""):  # allow: python example/python/manga_vt/cli.py ...
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "manga_vt"
    if "manga_vt" not in sys.modules:
        import manga_vt  # noqa: F401

from manga_vt import _paths
from manga_vt.pipeline import MangaTranslator
from manga_vt.translate import Translator, expand_env_ref


def load_config(path=None):
    path = path or _paths.config_path()
    if path and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f), path
        except Exception as e:
            print(f"warning: cannot read config {path}: {e}", file=sys.stderr)
    return {}, path


def _imread(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def _imwrite(path, bgr):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, bgr)
    if not ok:
        raise ValueError(f"cannot encode image: {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    buf.tofile(path)


def build_parser():
    ap = argparse.ArgumentParser(description="Manga translator (vulkantorch)")
    ap.add_argument("inputs", nargs="+", help="input image files")
    ap.add_argument("-o", "--output", default=None,
                    help="output image path (single input) or directory (multiple)")
    ap.add_argument("--lang", default=None, help="target language (default zh)")
    ap.add_argument("--api-base", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--glossary", default=None,
                    help="JSON file {source: translation} or inline path from config")
    ap.add_argument("--fake-translate", action="store_true",
                    help="skip the LLM: lay out the source text (pipeline test)")
    ap.add_argument("--no-erase", action="store_true")
    ap.add_argument("--no-typeset", action="store_true")
    ap.add_argument("--config", default=None, help="config.json path")
    ap.add_argument("--json", default=None, help="write detected regions as JSON here")
    ap.add_argument("--debug-dir", default=None,
                    help="write erased image and region JSON per page into this dir")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg, cfg_path = load_config(args.config)
    lang = args.lang or cfg.get("lang") or "zh"
    api_base = (args.api_base or os.environ.get("OPENAI_BASE_URL")
                or expand_env_ref(cfg.get("api_base", "")))
    api_key = (args.api_key or os.environ.get("OPENAI_API_KEY")
               or expand_env_ref(cfg.get("api_key", "")))
    model = (args.model or os.environ.get("OPENAI_MODEL")
             or expand_env_ref(cfg.get("model", "")))
    temperature = args.temperature if args.temperature is not None else cfg.get("temperature", 0.3)

    glossary = cfg.get("glossary") or {}
    if args.glossary:
        if os.path.isfile(args.glossary):
            with open(args.glossary, encoding="utf-8") as f:
                glossary = json.load(f)
        elif isinstance(args.glossary, str):
            glossary = dict(x.split("=", 1) for x in args.glossary.split(";") if "=" in x)

    translator = None
    if not args.fake_translate:
        if not (api_base and model):
            print("error: no translation API configured (pass --api-base/--model/--api-key, "
                  "--fake-translate for a layout test, or put them in config.json: "
                  f"{cfg_path})", file=sys.stderr)
            return 2
        cache_path = os.path.join(os.path.dirname(os.path.abspath(cfg_path)),
                                  "manga_translate_cache.json") if cfg_path else None
        translator = Translator(api_base, api_key or "", model,
                                temperature=temperature, target_lang=lang,
                                glossary=glossary, cache_path=cache_path)

    t_init = time.perf_counter()
    tr = MangaTranslator()
    init_ms = (time.perf_counter() - t_init) * 1000

    multi = len(args.inputs) > 1
    out_dir = args.output if multi else None
    if multi and args.output:
        os.makedirs(args.output, exist_ok=True)

    all_json = {}
    for path in args.inputs:
        bgr = _imread(path)
        t = time.perf_counter()
        res = tr.process(bgr, translator=translator, fake_translate=args.fake_translate)
        total_ms = (time.perf_counter() - t) * 1000
        img = res["image"]
        if args.no_erase:
            pass
        if args.no_typeset:
            img = res["erased"]

        stem = os.path.splitext(os.path.basename(path))[0]
        if multi:
            out_path = os.path.join(args.output or os.path.dirname(path) or ".",
                                    f"{stem}_translated.png")
        elif args.output:
            out_path = args.output
        else:
            out_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                    f"{stem}_translated.png")
        _imwrite(out_path, img)

        print(f"\n[{path}] -> {out_path}")
        print(f"  init {init_ms:.0f} ms | " +
              "  ".join(f"{k} {v:.0f}" for k, v in res["timings"].items()) +
              f"  | total {total_ms:.0f} ms")
        for r in res["regions"]:
            tag = "skip" if r.skip else ("vert" if r.vertical else "horz")
            print(f"  #{r.id:2d} {r.kind[:4]:4s} {tag:4s} box={[int(v) for v in r.box]} "
                  f"src={r.src!r} -> dst={r.dst!r}")

        info = {
            "input": path,
            "output": out_path,
            "timings": res["timings"],
            "regions": [
                dict(id=r.id, kind=r.kind, bubble=r.bubble, skip=r.skip,
                     suspect=r.suspect, vertical=r.vertical, font_size=r.font_size,
                     box=[round(float(v), 2) for v in r.box],
                     rect=[round(float(v), 2) for v in r.rect],
                     src=r.src, dst=r.dst,
                     lines=[dict(box=[[round(float(x), 1), round(float(y), 1)] for x, y in l.box],
                                 text=l.text, score=round(l.score, 3),
                                 conf=round(l.conf, 3)) for l in r.lines])
                for r in res["regions"]
            ],
        }
        all_json[path] = info
        if args.debug_dir:
            os.makedirs(args.debug_dir, exist_ok=True)
            _imwrite(os.path.join(args.debug_dir, f"{stem}_erased.png"), res["erased"])
            with open(os.path.join(args.debug_dir, f"{stem}.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=1)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(all_json, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
