"""Unit tests of pipeline building blocks."""

import json

import cv2
import numpy as np

from ev_pipeline.annotate import annotate_frame
from ev_pipeline.detection import Detection, FrameResult, clip_box
from ev_pipeline.fps import FpsMeter
from ev_pipeline.manual import ManualBoxEditor
from ev_pipeline.metadata import JsonMetadataWriter


def test_clip_box_orders_and_clips():
    """Coordinates are sorted and clipped to the frame."""
    assert clip_box((300, -5, 10, 500), 320, 240) == (10, 0, 300, 239)


def test_frame_result_schema():
    """Frame result matches the required JSON structure."""
    det = Detection(box_2d=(1, 2, 30, 40), confidence=0.87654, lightbar_box_2d=(5, 2, 20, 8))
    data = FrameResult(frame_index=3, timestamp_ms=120.0, vehicles=[det]).to_dict()
    assert data["emergency_active"] is True
    assert data["vehicles"] == [{"confidence": 0.8765, "box_2d": [1, 2, 30, 40], "lightbar_box_2d": [5, 2, 20, 8]}]
    empty = FrameResult(frame_index=0, timestamp_ms=0.0).to_dict()
    assert empty["emergency_active"] is False and empty["vehicles"] == []


def test_fps_meter():
    """Current FPS uses the sliding window, average uses all frames."""
    meter = FpsMeter(window=2)
    for seconds in (0.5, 0.1, 0.1):
        meter.update(seconds)
    assert meter.frames == 3
    assert abs(meter.current - 10.0) < 1e-6
    assert abs(meter.average - 3 / 0.7) < 1e-6


def test_manual_editor_add_remove():
    """Left drag adds a box, right click removes it, tiny boxes are ignored."""
    editor = ManualBoxEditor((320, 240))
    editor.handle_mouse(cv2.EVENT_LBUTTONDOWN, 100, 80)
    editor.handle_mouse(cv2.EVENT_MOUSEMOVE, 50, 20)
    assert editor.pending_box == (50, 20, 100, 80)
    editor.handle_mouse(cv2.EVENT_LBUTTONUP, 50, 20)
    assert editor.boxes == [(50, 20, 100, 80)]
    assert editor.detections()[0].to_dict()["source"] == "manual"
    editor.handle_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10)
    editor.handle_mouse(cv2.EVENT_LBUTTONUP, 11, 11)
    assert len(editor.boxes) == 1
    editor.handle_mouse(cv2.EVENT_RBUTTONDOWN, 60, 30)
    assert editor.boxes == []


def test_json_document_and_lines(tmp_path):
    """Both JSON output formats are valid."""
    results = [FrameResult(i, i * 40.0) for i in range(3)]
    doc_path, lines_path = tmp_path / "out.json", tmp_path / "out.jsonl"
    for path in (doc_path, lines_path):
        writer = JsonMetadataWriter(path, video={"fps": 25.0})
        for result in results:
            writer.write(result)
        writer.close({"frames": 3})
    doc = json.loads(doc_path.read_text())
    assert doc["video"] == {"fps": 25.0} and doc["summary"] == {"frames": 3}
    assert [f["frame_index"] for f in doc["frames"]] == [0, 1, 2]
    lines = [json.loads(line) for line in lines_path.read_text().splitlines()]
    assert [f["timestamp_ms"] for f in lines] == [0.0, 40.0, 80.0]


def test_annotate_frame_draws():
    """Annotation modifies the frame."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    result = FrameResult(0, 0.0, [Detection(box_2d=(50, 60, 200, 200), confidence=0.9)])
    annotate_frame(frame, result, 30.0, 29.0)
    assert frame.any()
