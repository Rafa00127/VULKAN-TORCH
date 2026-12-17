"""Repository paths for the SheetSage2 port."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "example" / "python"
DATA = ROOT / "data" / "sheetsage2"

MODEL_DIR = Path(os.environ.get("SHEETSAGE2_MODEL_DIR", ROOT / "model" / "sheetsage2"))
GGUF_PATH = Path(os.environ.get("SHEETSAGE2_GGUF", MODEL_DIR / "sheetsage2.f32.gguf"))
CONFIG_PATH = MODEL_DIR / "sheetsage2.config.json"

# Downloaded Hugging Face snapshots used by the reference scripts / the GGUF converter.
REF_ROOT = ROOT / "移植参考" / "sheetsage2"
HF_SHEETSAGE2 = REF_ROOT / "SheetSage2"
HF_MERT2 = REF_ROOT / "MERT-v2-FullSong"


def setup():
    """Make the example/python packages importable when running as a script."""
    p = str(EXAMPLE)
    if p not in sys.path:
        sys.path.insert(0, p)
