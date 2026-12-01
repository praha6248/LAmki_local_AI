"""End-to-end tests of the pipeline."""

import json

import cv2

from ev_pipeline.cli import main
from ev_pipeline.detection import Detection
from ev_pipeline.pipeline import PipelineConfig, run_pipeline

from .conftest import FRAME_COUNT, FRAME_SIZE


class StaticDetector:
    """Detector returning the same box on every odd frame."""

    def __init__(self):
        """Initialize the frame counter."""
        self.calls = 0

    def detect(self, frame):
        """Return one detection on odd frames."""
        self.calls += 1
        if self.calls % 2 == 0:
            return [Detection(box_2d=(10, 20, 100, 120), confidence=0.75, lightbar_box_2d=(30, 20, 80, 35))]
        return []


def test_pipeline_outputs(sample_video, tmp_path):
    """Pipeline writes an annotated video and per-frame JSON."""
    out_video, out_json = tmp_path / "out.mp4", tmp_path / "out.json"
    config = PipelineConfig(sample_video, output_video=out_video, output_json=str(out_json), display=False)
    summary = run_pipeline(config, StaticDetector())

    assert summary.frames == FRAME_COUNT
    assert summary.emergency_frames == FRAME_COUNT // 2
    doc = json.loads(out_json.read_text())
    assert len(doc["frames"]) == FRAME_COUNT
    assert doc["summary"]["frames"] == FRAME_COUNT
    active = doc["frames"][1]
    assert active["emergency_active"] is True
    assert active["vehicles"][0]["box_2d"] == [10, 20, 100, 120]
    assert doc["frames"][0]["vehicles"] == []

    cap = cv2.VideoCapture(str(out_video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAME_COUNT
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == FRAME_SIZE
    cap.release()


def test_cli_default_outputs(sample_video, tmp_path):
    """CLI writes default outputs into the output directory."""
    out_dir = tmp_path / "results"
    code = main([str(sample_video), "--no-display", "--output-dir", str(out_dir), "--max-frames", "5", "--variant", "none"])
    assert code == 0
    doc = json.loads((out_dir / "sample.json").read_text())
    assert len(doc["frames"]) == 5
    assert (out_dir / "sample_annotated.mp4").is_file()


def test_cli_missing_input(tmp_path):
    """CLI reports a missing input file with a non-zero exit code."""
    assert main([str(tmp_path / "missing.mp4"), "--no-display", "--variant", "none"]) == 2
