"""Tests for shared YOLO vehicle proposal caching in multi-variant evaluation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from training.evaluate_e2e import shared_vehicle_detections


def _make_detector(models_dir, det_model="det.xml", det_conf=0.25, detect_every=1):
    calls = []

    def yolo(_frame):
        calls.append(det.frame_index)
        return (
            np.array([[10.0, 20.0, 50.0, 60.0]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([2], dtype=np.int64),
        )

    det = SimpleNamespace(
        cfg=SimpleNamespace(
            models_dir=models_dir,
            detector_model=det_model,
            detector_device="CPU",
            det_conf=det_conf,
            detect_every=detect_every,
        ),
        frame_index=0,
        yolo=yolo,
    )
    return det, calls


def test_shared_vehicle_detections_reuses_and_isolates_proposals(tmp_path):
    """Cached proposals avoid repeat YOLO inference and resist downstream mutation."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake-video")
    (tmp_path / "det.xml").write_text("<net/>")
    (tmp_path / "det.bin").write_bytes(b"weights")

    cache = {}
    det1, calls1 = _make_detector(tmp_path)
    det2, calls2 = _make_detector(tmp_path)

    with shared_vehicle_detections(det1, clip, cache):
        det1.frame_index = 1
        boxes1, scores1, cls1 = det1.yolo(None)
        boxes1[0, 0] = -999.0  # mutate returned array to verify isolation
        det1.frame_index = 2
        det1.yolo(None)

    with shared_vehicle_detections(det2, clip, cache):
        det2.frame_index = 1
        boxes2, scores2, cls2 = det2.yolo(None)
        det2.frame_index = 2
        det2.yolo(None)

    assert calls1 == [1, 2]
    assert calls2 == []
    assert float(boxes2[0, 0]) == 10.0
    assert float(scores2[0]) == pytest.approx(0.9)
    assert int(cls2[0]) == 2


def test_shared_vehicle_detections_separates_configs_and_handles_missing_bin(tmp_path):
    """Different detector configs use distinct cache keys and `.pt` models without `.bin` work."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake-video")
    (tmp_path / "det.pt").write_bytes(b"pt-weights")

    cache = {}
    det1, calls1 = _make_detector(tmp_path, det_model="det.pt", det_conf=0.25)
    det2, calls2 = _make_detector(tmp_path, det_model="det.pt", det_conf=0.50)

    with shared_vehicle_detections(det1, clip, cache):
        det1.frame_index = 0
        det1.yolo(None)

    with shared_vehicle_detections(det2, clip, cache):
        det2.frame_index = 0
        det2.yolo(None)

    assert calls1 == [0]
    assert calls2 == [0]
    assert len(cache) == 2
