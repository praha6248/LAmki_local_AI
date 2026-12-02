"""End-to-end check on a real recording with the deployed models and devices.

Skipped unless ``EV_TEST_VIDEO`` points to an MP4 file, e.g.::

    EV_TEST_VIDEO=/path/to/ev_048.mp4 .venv/bin/python -m pytest tests/test_real_video.py -v

Set ``EV_EXPECT_ALERT=0`` for a recording without an active emergency vehicle.
"""

import json
import os
from pathlib import Path

import cv2
import pytest

VIDEO = os.environ.get("EV_TEST_VIDEO")
pytestmark = pytest.mark.skipif(not VIDEO or not Path(VIDEO).is_file(), reason="EV_TEST_VIDEO not set")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the CLI once on the recording and return its outputs."""
    from ev_pipeline.cli import main

    out = tmp_path_factory.mktemp("real")
    assert main([VIDEO, "--no-display", "--output-dir", str(out)]) == 0
    stem = Path(VIDEO).stem
    return json.loads((out / f"{stem}.json").read_text()), out / f"{stem}_annotated.mp4"


def test_every_frame_has_valid_metadata(run):
    """One record per frame in the required format; vehicles only while the alarm is on."""
    data, _ = run
    frames, w, h = data["frames"], data["video"]["width"], data["video"]["height"]
    assert [f["frame_index"] for f in frames] == list(range(data["video"]["frame_count"]))
    for f in frames:
        assert isinstance(f["emergency_active"], bool)
        assert f["pipeline_fps"] >= 0
        assert bool(f["vehicles"]) == f["emergency_active"]
        for v in f["vehicles"]:
            assert 0.0 <= v["confidence"] <= 1.0
            x1, y1, x2, y2 = v["box_2d"]
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
            if v.get("lightbar_box_2d"):
                lx1, ly1, lx2, ly2 = v["lightbar_box_2d"]
                assert 0 <= lx1 < lx2 <= w and 0 <= ly1 < ly2 <= h


def test_alert_matches_expectation(run):
    """An emergency recording raises the alarm; a normal one never does."""
    data, _ = run
    active = sum(f["emergency_active"] for f in data["frames"])
    if os.environ.get("EV_EXPECT_ALERT", "1") == "1":
        assert active > 0
    else:
        assert active == 0


def test_annotated_video_matches_input(run):
    """The annotated video keeps the size and the number of frames."""
    data, video = run
    cap = cv2.VideoCapture(str(video))
    try:
        assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (data["video"]["width"], data["video"]["height"])
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == data["video"]["frame_count"]
    finally:
        cap.release()
