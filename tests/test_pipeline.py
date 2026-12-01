"""End-to-end tests of the pipeline."""

import json

import cv2

from ev_pipeline import cli, gui_backend
from ev_pipeline.cli import main
from ev_pipeline.detection import Detection
from ev_pipeline.pipeline import PipelineConfig, run_pipeline
from ev_pipeline.variants import EdgeConfig
from src.evd.report import AnalysisLog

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


def test_cli_default_outputs(sample_video, tmp_path, monkeypatch):
    """CLI writes default outputs into the output directory."""
    out_dir = tmp_path / "results"
    monkeypatch.setattr(cli, "detector_from_args", lambda _: StaticDetector())
    code = main([str(sample_video), "--no-display", "--output-dir", str(out_dir), "--max-frames", "5"])
    assert code == 0
    doc = json.loads((out_dir / "sample.json").read_text())
    assert len(doc["frames"]) == 5
    assert (out_dir / "sample_annotated.mp4").is_file()


def test_cli_missing_input(tmp_path, monkeypatch):
    """CLI reports a missing input file with a non-zero exit code."""
    monkeypatch.setattr(cli, "detector_from_args", lambda _: StaticDetector())
    assert main([str(tmp_path / "missing.mp4"), "--no-display"]) == 2


def test_gui_hides_below_threshold_vehicle_even_when_alarm_is_held(sample_video, monkeypatch):
    """Neither the player nor its annotated video draws a below-threshold track."""
    class HeldAlarmDetector:
        cfg = EdgeConfig()
        independent_alerts = (True, True)
        timings = {}

        def start_video(self, fps):
            self.frames = 0

        def detect(self, frame):
            self.frames += 1
            self.track_debug = {1: {
                "box": (10, 20, 100, 120), "det_conf": 0.99, "type": "fire", "type_conf": 0.68,
                "color": None, "transitions": 0, "score": 0.68, "level": 1.0, "flashing": True,
                "alternating": False, "active": True, "assessed": True, "emergency_type": "fire",
                "emergency_prob": 0.84 if self.frames == 1 else 0.85, "light_prob": 0.81,
                "emergency_vehicle_detected": True, "warning_lights_detected": True,
            }}
            return [Detection((10, 20, 100, 120), 0.68, track_id=1)]

    gui = gui_backend.GuiPipeline.__new__(gui_backend.GuiPipeline)
    gui.detector = HeldAlarmDetector()
    draws = []
    monkeypatch.setattr(gui_backend, "annotate_frame", lambda *args, boxes: draws.append(boxes))
    log = AnalysisLog(sample_video)

    def collect(frame, state):
        log.add(state)
        return True

    gui.process(sample_video, write_video=False, json_path=None, max_frames=2, hook=collect)
    assert log.frames[0] == [] and draws[0] == []
    assert log.frames[1][0]["type"] == "fire" and len(draws[1]) == 1
    assert log.alarms_at(0)["warning_lights_detected"] is True
