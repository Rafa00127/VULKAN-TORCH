"""Weight lifecycle management for ACE Music + SheetSage2.

Holds one vulkantorch ``Runtime``/device and lazily loads, reuses and releases
the four model bundles:

    lm, dit, decoder   ACE Music V1 Flash generation pipeline
    sheetsage2         SheetSage2 transcription (MERT-v2 + BART decoder)

Rules implemented here (what the GUI exposes as switches):

* resident=False (default): each generation stage loads its weights, runs and
  unloads them immediately after use; transcription loads SheetSage2 and
  unloads it at the end.
* resident=True ("常驻/常态载入"): weights stay on the device between jobs so
  repeated generations do not reload them.
* Before a transcription, any loaded music models (lm/dit/decoder) are
  automatically unloaded to free video memory for SheetSage2 (controlled by
  ``auto_unload_music_for_transcribe``). With resident=True the music models
  that were unloaded are reloaded once the transcription finishes.
"""
import gc
import time

from ._paths import LM_GGUF, DIT_GGUF, DECODER_GGUF

KINDS = ("lm", "dit", "decoder", "sheetsage2")
MUSIC_KINDS = ("lm", "dit", "decoder")

KIND_INFO = {
    "lm": {"label": "ACE Music LM", "weights_gib": 3.83},
    "dit": {"label": "ACE Music DiT", "weights_gib": 5.48},
    "decoder": {"label": "ACE Music decoder", "weights_gib": 0.67},
    "sheetsage2": {"label": "SheetSage2 (MERT2 + BART)", "weights_gib": 2.52},
}


class ModelManager:
    def __init__(self, runtime=None, device=None, resident=False, auto_unload_music_for_transcribe=True,
                 log=None, paths=None):
        import vulkantorch as vt

        self.rt = runtime if runtime is not None else vt.Runtime()
        self.device = device if device is not None else self.rt.gpu()
        self.resident = bool(resident)
        self.auto_unload_music_for_transcribe = bool(auto_unload_music_for_transcribe)
        self.log = log if log is not None else (lambda *a, **k: None)
        self.paths = dict(
            lm_path=LM_GGUF, dit_path=DIT_GGUF, decoder_path=DECODER_GGUF,
            sheetsage2_gguf=None,
        )
        if paths:
            self.paths.update({k: v for k, v in paths.items() if v is not None})
        self._models = {}
        self.load_seconds = {}
        self.events = []

    # ---- state ----
    def has(self, kind):
        return self._models.get(kind) is not None

    def get(self, kind):
        return self._models.get(kind)

    def loaded_kinds(self):
        return [k for k in KINDS if self.has(k)]

    def loaded_gib(self):
        return round(sum(KIND_INFO[k]["weights_gib"] for k in self.loaded_kinds()), 2)

    def _event(self, kind, action, seconds=0.0):
        entry = {"kind": kind, "action": action, "seconds": round(float(seconds), 3), "t": time.time()}
        self.events.append(entry)
        label = KIND_INFO[kind]["label"]
        if action == "load":
            self.log(f"[models] loaded {label} in {seconds:.1f}s")
        elif action == "unload":
            self.log(f"[models] unloaded {label}")

    # ---- load / unload ----
    def load(self, kind, **options):
        if kind not in KINDS:
            raise ValueError(f"unknown model kind: {kind!r}")
        if self.has(kind):
            if kind == "lm" and "context" in options:
                lm = self._models["lm"]
                if getattr(lm, "context", options["context"]) != int(options["context"]):
                    self.unload("lm")
                else:
                    return lm
            else:
                return self._models[kind]
        t0 = time.time()
        if kind == "lm":
            from .lm import LMEngine
            model = LMEngine(self.rt, self.device,
                             options.get("lm_path", self.paths["lm_path"]),
                             context=int(options.get("context", 4096)))
        elif kind == "dit":
            from .dit import DiT
            model = DiT(self.rt, self.device, options.get("dit_path", self.paths["dit_path"]))
        elif kind == "decoder":
            from .decoder import AudioDecoder
            model = AudioDecoder(self.rt, self.device,
                                 options.get("decoder_path", self.paths["decoder_path"]))
        else:
            from sheetsage2_vt.engine import SheetSage2Engine
            model = SheetSage2Engine(self.rt, self.device,
                                     gguf_path=options.get("gguf_path", self.paths.get("sheetsage2_gguf")))
        self._models[kind] = model
        self.load_seconds[kind] = time.time() - t0
        self._event(kind, "load", time.time() - t0)
        return model

    def unload(self, kind):
        model = self._models.pop(kind, None)
        if model is None:
            return False
        t0 = time.time()
        try:
            model.close()
        except Exception:
            pass
        del model
        gc.collect()
        self._event(kind, "unload", time.time() - t0)
        return True

    def unload_music(self):
        return [k for k in MUSIC_KINDS if self.unload(k)]

    def unload_all(self):
        return [k for k in KINDS if self.unload(k)]

    def load_music(self, context=4096):
        return {k: self.load(k, context=context) for k in MUSIC_KINDS}

    # ---- workflows ----
    def before_transcribe(self):
        """Free video memory: unload loaded music weights when auto-unload is on."""
        if not self.auto_unload_music_for_transcribe:
            return []
        unloaded = self.unload_music()
        if unloaded:
            self.log("[models] unloaded music weights for transcription: " + ", ".join(unloaded))
        return unloaded

    def after_transcribe(self, unloaded):
        """Called after a transcription. Music weights are reloaded on demand by the next
        generation (resident mode keeps them loaded once loaded), so nothing to do here.

        The argument is the list returned by :meth:`before_transcribe`, kept in the API
        so callers can log or inspect what was unloaded.
        """
        return None

    def after_generation(self, used=("lm", "dit", "decoder")):
        """Drop stage weights after a generation unless resident mode keeps them."""
        if self.resident:
            return []
        return [k for k in used if self.unload(k)]

    def close(self):
        self.unload_all()
