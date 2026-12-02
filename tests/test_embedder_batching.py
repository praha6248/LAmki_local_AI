"""The student embedder must not recompile per batch size on the iGPU (live-view freezes)."""

import time
from pathlib import Path

import numpy as np
import pytest

from ev_pipeline.ov_runtime import StudentEmbedder, core

MODEL = Path(__file__).resolve().parents[1] / "models" / "student_int8.xml"


@pytest.mark.skipif(not MODEL.is_file(), reason="student_int8.xml missing")
@pytest.mark.skipif(not any(d.startswith("GPU") for d in core().available_devices), reason="no Intel GPU")
def test_gpu_embedder_uses_static_batches_without_recompiling():
    """Dynamic batch on the GPU compiled every new batch size for 2.5-3.4 s; static chunks do not."""
    emb = StudentEmbedder(MODEL, "GPU", static_batch=8, max_batch=16)
    assert emb.device.startswith("GPU") and not emb.dynamic
    crop = np.full((120, 160, 3), 90, np.uint8)
    for n in (1, 3, 5, 7, 9, 12, 16):
        start = time.perf_counter()
        out = emb([crop] * n)
        assert out.shape == (n, emb.embed_dim)
        assert time.perf_counter() - start < 0.5, f"batch of {n} took too long (recompiled?)"
