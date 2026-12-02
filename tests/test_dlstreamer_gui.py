"""DL Streamer backend of the desktop app, with a stand-in process instead of GStreamer."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from ev_pipeline.dlstreamer import gui as dls_gui
from ev_pipeline.dlstreamer.gui import DlsGuiPipeline

FAKE = textwrap.dedent('''
    """Writes records like gvapython: one JSON line per frame, flushed, plus track states."""
    import json, sys, time
    records, tracks, n, code = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    with open(records, "w") as r, open(tracks, "w") as t:
        for i in range(n):
            active = i >= 4
            veh = [{"confidence": 0.9, "box_2d": [10, 10, 60, 50], "lightbar_box_2d": [12, 8, 58, 18]}] if active else []
            r.write(json.dumps({"frame_index": i, "timestamp_ms": i * 40.0, "pipeline_fps": 0.0, "emergency_active": active,
                                "emergency_vehicle_detected": active, "warning_lights_detected": active, "vehicles": veh}) + "\\n")
            r.flush()
            trk = [{"id": 1, "box": [10, 10, 60, 50], "det_conf": 0.8, "type": "ambulance" if active else None, "type_conf": 0.9,
                    "color": None, "transitions": 0, "score": 0.9, "level": 0.1, "flashing": active, "alternating": False,
                    "active": active, "assessed": True, "emergency_type": "ambulance", "emergency_prob": 0.95,
                    "light_prob": 0.9, "emergency_vehicle_detected": active, "warning_lights_detected": active,
                    "show_vehicle_box": active}]
            t.write(json.dumps({"frame_index": i, "tracks": trk}) + "\\n")
            t.flush()
            time.sleep(0.01)
    print("FpsCounter(overall 0.50sec): total=123.40 fps, number-streams=1, per-stream=123.40 fps", flush=True)
    if code:
        print("ERROR: something broke", flush=True)
    sys.exit(code)
''')


class _FakeDls(DlsGuiPipeline):
    """Runs the stand-in script instead of gst-launch / docker."""

    def __init__(self, tmp_path: Path, frames: int, code: int = 0) -> None:
        super().__init__(Path("models"), runner="local")
        self.script = tmp_path / "fake_dls.py"
        self.script.write_text(FAKE)
        self.frames, self.code = frames, code

    def _command(self, video, out_dir, json_path, tracks_path, video_path):
        return [sys.executable, str(self.script), str(json_path), str(tracks_path), str(self.frames), str(self.code)], None


def test_live_states_match_app_format(sample_video: Path, tmp_path: Path):
    """Every frame reaches the hook with the original image and the app's state fields."""
    states = []
    pipe = _FakeDls(tmp_path, frames=12)
    stats = pipe.process(sample_video, tmp_path / "out", write_video=False, hook=lambda f, s: states.append((f.shape, s)) or True)
    assert [s["frame_index"] for _, s in states] == list(range(12))
    shape, first = states[0]
    assert shape[:2] == (240, 320)
    for key in ("t_s", "total_frames", "src_fps", "size", "fps_avg", "tracks", "active", "wave", "timings_ms", "record",
                "emergency_vehicle_detected", "warning_lights_detected"):
        assert key in first
    on = states[5][1]
    assert on["emergency_active"] and on["tracks"][0]["show_vehicle_box"] and on["active"][0]["lightbar_box_2d"]
    assert states[11][1]["first_alert_s"] == pytest.approx(4 / 25.0, abs=0.01)
    assert stats["frames"] == 12 and stats["alert_frames"] == 8 and stats["fps"] == pytest.approx(123.4)
    assert Path(stats["json"]).is_file() and not (tmp_path / "out" / "sample.tracks.jsonl").exists()
    assert len(Path(stats["json"]).read_text().splitlines()) == 12


def test_stop_from_the_app_interrupts_the_run(sample_video: Path, tmp_path: Path):
    """Returning False from the hook stops the analysis and reports it as interrupted."""
    seen = []
    stats = _FakeDls(tmp_path, frames=12).process(sample_video, tmp_path / "out", write_video=False,
                                                    hook=lambda f, s: seen.append(s["frame_index"]) or len(seen) < 3)
    assert stats["interrupted"] and seen == [0, 1, 2]


def test_failed_run_reports_the_log(sample_video: Path, tmp_path: Path):
    """A non-zero exit of DL Streamer becomes an error with its last log lines."""
    with pytest.raises(RuntimeError, match="something broke"):
        _FakeDls(tmp_path, frames=3, code=3).process(sample_video, tmp_path / "out", write_video=False, hook=lambda f, s: True)


def test_unavailable_dlstreamer_has_a_clear_message(monkeypatch):
    """Without local plugins and without Docker the app gets an explanation instead of a crash later."""
    monkeypatch.setattr(dls_gui, "dlstreamer_available", lambda: False)
    monkeypatch.setattr(dls_gui, "docker_available", lambda: False)
    with pytest.raises(RuntimeError, match="DL Streamer jest niedostępny"):
        DlsGuiPipeline(Path("models"))


def test_docker_command_mounts_input_and_output(tmp_path: Path):
    """In Docker the video folder and the output folder are mounted, and paths are translated."""
    video = tmp_path / "in" / "clip.mp4"
    video.parent.mkdir()
    video.write_bytes(b"")
    out = tmp_path / "out"
    pipe = DlsGuiPipeline(Path("models"), "GPU", "NPU", runner="docker")
    cmd, env = pipe._command(video, out, out / "clip.jsonl", out / "clip.tracks.jsonl", out / "clip_annotated.mp4")
    assert cmd[:4] == ["docker", "compose", "-f", str(dls_gui.COMPOSE_FILE)]
    assert f"{video.parent.resolve()}:/input:ro" in cmd and f"{out.resolve()}:/out" in cmd
    assert "/input/clip.mp4" in cmd
    i = cmd.index("--json"); assert cmd[i + 1] == "/out/clip.jsonl"
    i = cmd.index("--tracks-jsonl"); assert cmd[i + 1] == "/out/clip.tracks.jsonl"
    i = cmd.index("--output-video"); assert cmd[i + 1] == "/out/clip_annotated.mp4"
    i = cmd.index("--embed-device"); assert cmd[i + 1] == "NPU"
    assert json.dumps(env.get("RENDER_GID", "x"))
