from cohere_asr_vt import _paths

_paths.setup()  # repo root on sys.path (vulkantorch) + native DLL dirs

__all__ = ["CohereAsr"]


def __getattr__(name):
    if name == "CohereAsr":
        from cohere_asr_vt.asr import CohereAsr
        return CohereAsr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
