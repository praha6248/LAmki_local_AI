"""OpenVINO device selection with NPU -> GPU -> CPU fallback and a compiled-model cache."""
from pathlib import Path

import openvino as ov

_core = None
CACHE_DIR = Path(__file__).resolve().parents[2] / "models" / "cache"
ORDER = ["NPU", "GPU", "CPU"]


def core() -> ov.Core:
    global _core
    if _core is None:
        _core = ov.Core()
        try:  # without a cache, NPU/GPU compilation takes seconds on every start
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _core.set_property({"CACHE_DIR": str(CACHE_DIR)})
        except Exception as e:  # noqa: BLE001
            print(f"[devices] CACHE_DIR unavailable: {e}")
    return _core


def available() -> list[str]:
    return list(core().available_devices)


def pick(requested: str) -> str:
    """Return the requested device or the next available one in NPU -> GPU -> CPU order."""
    req = requested.upper()
    avail = available()

    def has(d: str) -> bool:
        return any(a == d or a.startswith(d + ".") for a in avail)

    if has(req):
        return req
    for d in (ORDER[ORDER.index(req) + 1:] if req in ORDER else ["CPU"]):
        if has(d):
            print(f"[devices] {req} unavailable ({avail}) -> {d}")
            return d
    return "CPU"


def ultralytics_device(requested: str) -> str:
    """Ultralytics device names for OpenVINO models (xpu = Intel GPU)."""
    return {"GPU": "xpu", "NPU": "npu", "CPU": "cpu"}[pick(requested)]
