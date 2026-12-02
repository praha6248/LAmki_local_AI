"""Unit and integration tests for the Intel DL Streamer backend."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openvino as ov
import pytest

from ev_pipeline.cli import main as cli_main
from ev_pipeline.decider import TemporalDecisionConfig, TrackTemporalDecider, expand_box
from ev_pipeline.dlstreamer import (
    DlStreamerConfig,
    GvaTemporalDecider,
    build_gst_pipeline,
    build_multistream_gst_pipeline,
    prepare_dlstreamer_student,
)
from ev_pipeline.dlstreamer import pipeline as dls_pipeline
from ev_pipeline.models.student import IMAGENET_MEAN, IMAGENET_STD
from ev_pipeline.variants import letterbox_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
MODEL_PROC_DIR = REPO_ROOT / "dlstreamer" / "model_proc"


@dataclass
class _MockRect:
    x: int
    y: int
    w: int
    h: int


@dataclass
class _MockVideoInfo:
    width: int
    height: int


class _MockTensor:
    def __init__(self, arr: np.ndarray, detection: bool = False) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)
        self._detection = detection

    def is_detection(self) -> bool:
        return self._detection

    def data(self) -> np.ndarray:
        return self._arr


class _MockROI:
    def __init__(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str = "vehicle",
        conf: float = 0.92,
        obj_id: int | None = 1,
        tensors: list[_MockTensor] | None = None,
    ) -> None:
        self._rect = _MockRect(x, y, w, h)
        self._label = label
        self._conf = conf
        self._obj_id = obj_id
        self._tensors = tensors or []

    def rect(self) -> _MockRect:
        return self._rect

    def label(self) -> str:
        return self._label

    def confidence(self) -> float:
        return self._conf

    def object_id(self) -> int | None:
        return self._obj_id

    def tensors(self) -> list[_MockTensor]:
        return self._tensors


class _MockVideoFrame:
    def __init__(self, image: np.ndarray, rois: list[_MockROI]) -> None:
        self._image = image
        self._rois = rois
        self.messages: list[str] = []
        self.data_calls = 0

    def video_info(self) -> _MockVideoInfo:
        h, w = self._image.shape[:2]
        return _MockVideoInfo(width=w, height=h)

    def regions(self) -> list[_MockROI]:
        return self._rois

    def data(self) -> np.ndarray:
        self.data_calls += 1
        return self._image

    def add_message(self, msg: str) -> None:
        self.messages.append(msg)


class _GstgvaLikeFrame(_MockVideoFrame):
    """Mimics gstgva.VideoFrame: data() is a context manager and regions can be replaced."""

    def __init__(self, image: np.ndarray, rois: list[_MockROI]) -> None:
        super().__init__(image, rois)
        self.mapped = False
        self.added: list[tuple[tuple[int, int, int, int], str]] = []

    @contextlib.contextmanager
    def data(self):  # type: ignore[override]
        self.data_calls += 1
        self.mapped = True
        try:
            yield self._image
        finally:
            self.mapped = False

    def remove_region(self, roi: _MockROI) -> None:
        self._rois.remove(roi)

    def add_region(self, x, y, w, h, label="", confidence=0.0, normalized=False):
        self.added.append(((x, y, w, h), label))
        return _MockROI(x, y, w, h, label=label, conf=confidence)


@pytest.fixture
def all_devices(monkeypatch):
    """Pretend CPU, GPU and NPU are visible, so pipeline strings do not depend on the host."""
    monkeypatch.setattr(dls_pipeline, "_available_devices", lambda: ("CPU", "GPU", "NPU"))


def test_model_proc_configs_valid():
    """The student model-proc follows schema 2.2.0 and matches training normalisation.

    The YOLO detector has no model-proc on purpose: gvadetect reads its
    Ultralytics metadata from the IR (a hand-written one produced wrong boxes).
    """
    assert not (MODEL_PROC_DIR / "yolo11n_vehicle_ft.json").exists()
    stu = json.loads((MODEL_PROC_DIR / "student_embed.json").read_text())
    assert stu["json_schema_version"] == "2.2.0"
    assert stu["input_preproc"][0]["params"]["pad_value"] == 114
    pre = stu["input_preproc"][0]
    assert np.allclose(pre["mean"], np.array(IMAGENET_MEAN) * 255.0, atol=1e-2)
    assert np.allclose(pre["std"], np.array(IMAGENET_STD) * 255.0, atol=1e-2)


@pytest.mark.skipif(not (MODELS_DIR / "temporal_tcn_lab.xml").is_file(), reason="temporal_tcn_lab.xml missing")
def test_shared_decider_exact_parity_between_python_and_gvapython(tmp_path: Path):
    """GvaTemporalDecider produces bit-identical track scores and JSON schema to TrackTemporalDecider."""
    rng = np.random.default_rng(123)
    emb_vec = rng.normal(0, 1, size=(128,)).astype(np.float32)
    emb_vec /= float(np.linalg.norm(emb_vec))

    direct = TrackTemporalDecider(
        TemporalDecisionConfig(
            models_dir=MODELS_DIR,
            temporal="tcn_lab",
            threshold=0.01,
            attack=1,
            release=12,
            min_updates=2,
        )
    )
    direct.reset(30.0)

    json_path = tmp_path / "dlstreamer_out.jsonl"
    gva = GvaTemporalDecider(
        models_dir=str(MODELS_DIR),
        temporal="tcn_lab",
        threshold=0.01,
        fps=30.0,
        sample_fps=15.0,
        hsv_flash=True,
        json_out=str(json_path),
    )
    # Match test hysteresis settings so both run identical rules.
    gva.decider.cfg.min_updates = 2

    box = (200, 140, 360, 260)
    for idx in range(22):
        img = np.full((480, 640, 3), 75, dtype=np.uint8)
        if (idx // 2) % 2 == 0:
            img[145:160, 240:320] = (255, 45, 0)  # flashing blue roof bar
        else:
            img[145:160, 240:320] = (0, 30, 255)  # alternating red roof bar

        # Simulate a 1-frame detector dropout at frame 14: buffer must survive via TTL.
        rois = [] if idx == 14 else [_MockROI(200, 140, 160, 120, obj_id=7, tensors=[_MockTensor(emb_vec)])]
        vf = _MockVideoFrame(img, rois)
        assert gva.process_frame(vf) is True

        # System-memory frames are mapped on every frame for the roof flicker grid
        # (the zero-copy test below checks that VA memory is never mapped).
        assert vf.data_calls <= 2

        sampled = direct.is_sampled_frame(idx)
        alive = {7} if idx != 14 else set()
        direct.prune(alive, idx, sampled)
        if sampled and alive:
            r = expand_box(box, (480, 640))
            fl = direct.extract_flash(img[r[1] : r[3], r[0] : r[2]], 7)
            direct.update_sampled(idx, [7], emb_vec[None], [fl])

    gva.close()
    assert 7 in gva.decider.buffers and 7 in direct.buffers
    assert abs(gva.decider.buffers[7].score - direct.buffers[7].score) < 1e-6
    assert gva.decider.buffers[7].updates == direct.buffers[7].updates

    lines = [json.loads(line) for line in json_path.read_text().splitlines()]
    assert len(lines) == 22
    # Both separate alarms are reported like in the Python backend, never left null.
    assert all(isinstance(rec["emergency_vehicle_detected"], bool) and isinstance(rec["warning_lights_detected"], bool) for rec in lines)
    active_lines = [rec for rec in lines if rec["emergency_active"]]
    assert len(active_lines) > 0
    veh = active_lines[-1]["vehicles"][0]
    assert veh["box_2d"] == [200, 140, 360, 260]
    assert "lightbar_box_2d" in veh


@pytest.mark.skipif(not (MODELS_DIR / "temporal_tcn_lab.xml").is_file(), reason="temporal_tcn_lab.xml missing")
def test_zero_copy_mode_never_maps_pixels():
    """With hsv_flash=False and upstream gvaclassify tensors, frame.data() is never invoked."""
    gva = GvaTemporalDecider(models_dir=str(MODELS_DIR), hsv_flash=False, fps=30.0, sample_fps=15.0)
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    total_maps = 0
    for _ in range(20):
        vf = _MockVideoFrame(img, [_MockROI(100, 80, 120, 90, obj_id=3, tensors=[_MockTensor(emb)])])
        gva.process_frame(vf)
        total_maps += vf.data_calls
        assert len(vf.messages) == 1
    assert total_maps == 0


@pytest.mark.skipif(not (MODELS_DIR / "student_int8.xml").is_file(), reason="student_int8.xml missing")
def test_prepare_dlstreamer_student_dynamic_batch(tmp_path: Path):
    """Dynamic-batch student IR reshapes cleanly for gvaclassify and matches static embeddings."""
    dyn_xml = tmp_path / "student_dyn.xml"
    out_xml, batch = prepare_dlstreamer_student(MODELS_DIR, dynamic_out=dyn_xml)
    assert out_xml == dyn_xml and batch == 1

    core = ov.Core()
    req_dyn = core.compile_model(str(dyn_xml), "CPU").create_infer_request()
    req_sta = core.compile_model(str(MODELS_DIR / "student_int8.xml"), "CPU").create_infer_request()

    rng = np.random.default_rng(9)
    crops = [rng.integers(0, 255, (100, 140, 3), dtype=np.uint8) for _ in range(3)]
    e_dyn = req_dyn.infer({0: letterbox_batch(crops, 160, 3)})[0]
    e_sta = req_sta.infer({0: letterbox_batch(crops, 160, 8)})[0][:3]
    assert np.allclose(e_dyn, e_sta, atol=1e-4)


def test_gst_pipeline_builder_and_cli(sample_video: Path, capsys, all_devices):
    """Single-stream, zero-copy GPU+NPU, MQTT and multi-stream RTSP pipelines build cleanly."""
    cfg_zc = DlStreamerConfig(
        input_source=sample_video,
        models_dir=MODELS_DIR,
        detector_device="GPU",
        embed_device="NPU",
        zero_copy=True,
        output_video=sample_video.parent / "out.mp4",
        output_json=str(sample_video.parent / "out.jsonl"),
        mqtt_address="localhost:1883",
    )
    gst_zc = build_gst_pipeline(cfg_zc)
    assert "video/x-raw(memory:VAMemory)" in gst_zc
    assert "pre-process-backend=vaapi-surface-sharing" in gst_zc
    assert "gvadetect" in gst_zc and "device=GPU" in gst_zc
    assert "gvatrack tracking-type=short-term-imageless" in gst_zc
    assert "gvaclassify" in gst_zc and "device=NPU" in gst_zc and "batch-size=8" in gst_zc
    assert "GvaTemporalDecider" in gst_zc
    assert "gvametapublish method=mqtt" in gst_zc
    assert "vah264enc" in gst_zc

    multi = build_multistream_gst_pipeline(
        ["rtsp://cam1/live", "rtsp://cam2/live", "rtsp://cam3/live", "rtsp://cam4/live"],
        cfg_zc,
    )
    assert multi.count("model-instance-id=lamki_yolo") == 4
    assert multi.count("model-instance-id=lamki_student") == 4

    rc = cli_main([str(sample_video), "--backend", "dlstreamer", "--zero-copy", "--no-display", "--print-gst-pipeline"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "gvadetect" in printed and "GvaTemporalDecider" in printed


def test_gvapython_loads_module_by_file_path():
    """gvapython imports the callback file by path, outside the package: no relative imports."""
    path = REPO_ROOT / "ev_pipeline" / "dlstreamer" / "gva_temporal.py"
    spec = importlib.util.spec_from_file_location("gva_temporal_by_path", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "GvaTemporalDecider")


def test_dlstreamer_path_needs_no_pytorch():
    """The DL Streamer image ships neither PyTorch, timm nor ultralytics."""
    code = (
        "import sys\n"
        "for m in ('torch', 'timm', 'ultralytics', 'lap'): sys.modules[m] = None\n"
        "import ev_pipeline.cli, ev_pipeline.dlstreamer.gva_temporal, ev_pipeline.decider\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


@pytest.mark.skipif(not (MODELS_DIR / "temporal_tcn_lab.xml").is_file(), reason="temporal_tcn_lab.xml missing")
def test_gstgva_frame_is_mapped_as_context_manager_and_regions_replaced(tmp_path: Path):
    """Pixels are read inside data()'s context; only active emergency vehicles stay on the frame."""
    gva = GvaTemporalDecider(models_dir=str(MODELS_DIR), threshold=0.01, fps=30.0, sample_fps=15.0, embed_device="CPU")
    gva.decider.cfg.min_updates = 1
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    img = np.full((360, 640, 3), 80, np.uint8)
    seen_active = False
    for idx in range(24):
        civilian = _MockROI(400, 200, 100, 80, obj_id=9, tensors=[_MockTensor(emb)])
        roi = _MockROI(100, 80, 160, 120, obj_id=3)  # no tensor: embedded in gvapython from pixels
        frame = _GstgvaLikeFrame(img, [roi, civilian])
        assert gva.process_frame(frame) is True
        assert not frame.mapped
        labels = [label for _, label in frame.added]
        assert all(label.startswith("EMERGENCY") or label == "lightbar" for label in labels)
        seen_active |= any(label.startswith("EMERGENCY") for label in labels)
    gva.close()
    assert seen_active


def test_default_pipeline_matches_python_backend_features(sample_video: Path, all_devices):
    """Default: hybrid memory, no detector model-proc, embeddings in gvapython; --gva-classify adds gvaclassify."""
    cfg = DlStreamerConfig(input_source=sample_video, models_dir=MODELS_DIR, detector_device="GPU,CPU", embed_device="NPU,GPU,CPU")
    gst = build_gst_pipeline(cfg)
    detect = next(p for p in gst.split(" ! ") if p.startswith("gvadetect"))
    assert "model-proc" not in detect and "device=GPU" in detect
    assert "gvaclassify" not in gst
    assert '"hsv_flash":true' in gst and '"embed_device":"NPU"' in gst
    assert "gvafpscounter" in gst
    # 3-channel BGR makes gvadetect swap red and blue in the frame itself.
    assert 'format=BGRx"' in gst and 'format=BGR"' not in gst
    # Defaults from the DL Streamer parameter sweep (README).
    assert "threshold=0.30" in detect and '"threshold":0.4' in gst and '"flicker_gate":0.03' in gst
    cfg.det_conf, cfg.threshold = 0.5, 0.6
    tuned = build_gst_pipeline(cfg)
    assert "threshold=0.50" in tuned and '"threshold":0.6' in tuned
    cfg.det_conf, cfg.threshold = None, None

    cfg.gva_classify = True
    assert "gvaclassify" in build_gst_pipeline(cfg)


def test_device_priority_falls_back_to_available(monkeypatch):
    """A device list picks the first device OpenVINO can see, like compile_with_fallback."""
    monkeypatch.setattr(dls_pipeline, "_available_devices", lambda: ("CPU", "GPU.0"))
    assert dls_pipeline._primary_device("NPU,GPU,CPU") == "GPU"
    assert dls_pipeline._primary_device("NPU") == "CPU"


def test_json_document_is_assembled_from_gvapython_lines(sample_video: Path, tmp_path: Path):
    """gvapython streams JSON Lines; the CLI turns them into the .json document with a summary."""
    out = tmp_path / "out.json"
    cfg = DlStreamerConfig(input_source=sample_video, output_json=str(out))
    part = dls_pipeline.frames_path(out)
    part.write_text(
        '{"frame_index":0,"emergency_active":false,"vehicles":[]}\n'
        '{"frame_index":1,"emergency_active":true,"vehicles":[{"confidence":0.9,"box_2d":[1,2,3,4]}]}\n'
    )
    line = "FpsCounter(overall 1.20sec): total=123.45 fps, number-streams=1, per-stream=123.45 fps"
    fps = float(dls_pipeline._FPS_LINE.search(line).group(1))
    dls_pipeline.assemble_json(cfg, fps, interrupted=False)
    doc = json.loads(out.read_text())
    assert [f["frame_index"] for f in doc["frames"]] == [0, 1]
    assert doc["summary"]["average_pipeline_fps"] == 123.45 and doc["summary"]["emergency_frames"] == 1
    assert doc["video"]["frame_count"] > 0
    assert not part.exists()


@pytest.mark.skipif(not (MODELS_DIR / "temporal_tcn_lab.xml").is_file(), reason="temporal_tcn_lab.xml missing")
def test_decider_uses_legacy_flash_for_tcn_lab_like_python_backend():
    """tcn_lab (6-D flash) was trained on the legacy photometry; the DL Streamer decider must use it too."""
    from ev_pipeline.flash_legacy import LegacyFlashAnalyzer

    decider = TrackTemporalDecider(TemporalDecisionConfig(models_dir=MODELS_DIR, temporal="tcn_lab"))
    assert decider.legacy_flash is not None
    crop = np.full((80, 120, 3), 90, np.uint8)
    crop[4:12, 40:80] = (255, 60, 0)
    feats, grid, _ = decider.extract_flash(crop, 1)
    expected, _ = LegacyFlashAnalyzer().analyze(crop)
    assert np.allclose(feats, expected)
    assert grid.shape == (32, 32)


@pytest.mark.skipif(not (MODELS_DIR / "temporal_tcn_lab.xml").is_file(), reason="temporal_tcn_lab.xml missing")
def test_track_states_for_the_app_are_written_per_frame(tmp_path: Path):
    """``tracks_out`` gives the app one line of track states per frame, in GuiPipeline's format."""
    out = tmp_path / "tracks.jsonl"
    gva = GvaTemporalDecider(models_dir=str(MODELS_DIR), fps=30.0, sample_fps=15.0, embed_device="CPU", tracks_out=str(out))
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    img = np.full((360, 640, 3), 80, np.uint8)
    for _ in range(6):
        gva.process_frame(_MockVideoFrame(img, [_MockROI(100, 80, 160, 120, obj_id=3, tensors=[_MockTensor(emb)])]))
    gva.close()
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [rec["frame_index"] for rec in lines] == list(range(6))
    track = lines[-1]["tracks"][0]
    assert track["id"] == 3 and track["box"] == [100, 80, 260, 200]
    assert {"emergency_prob", "light_prob", "show_vehicle_box", "warning_lights_detected"} <= set(track)


@pytest.mark.skipif(not (MODELS_DIR / "temporal_tcn_lab.xml").is_file(), reason="temporal_tcn_lab.xml missing")
def test_flicker_gate_blocks_alarms_without_roof_flicker():
    """With the gate on, a high model score alone does not raise the alarm; roof flicker does."""
    from ev_pipeline.decider import TrackBuffer

    decider = TrackTemporalDecider(TemporalDecisionConfig(models_dir=MODELS_DIR, temporal="tcn_lab", flicker_gate=0.01, min_updates=1))
    steady, flashing = TrackBuffer(), TrackBuffer()
    for buf, energy in ((steady, 0.0), (flashing, 0.5)):
        buf.updates, buf.score, buf.p_light, buf.p_emergency, buf.flicker = 5, 0.9, 0.9, 0.95, energy
        decider._update_alarms(buf)
    assert not steady.active and not steady.warning_lights.active and steady.emergency.active
    assert flashing.active and flashing.warning_lights.active


def test_roof_flicker_energy_separates_flashing_from_steady():
    """The roof grid energy is high for an alternating beacon and zero for a steady vehicle."""
    decider = TrackTemporalDecider.__new__(TrackTemporalDecider)
    decider.cfg = TemporalDecisionConfig(models_dir=MODELS_DIR)
    decider.buffers = {}
    decider.window = 16
    for tid, flashes in ((1, True), (2, False)):
        for i in range(32):
            img = np.full((120, 160, 3), 70, np.uint8)
            if flashes and (i // 4) % 2 == 0:
                img[10:30, 40:120] = (255, 40, 0)
            decider.observe_grid(tid, img, (20, 0, 140, 110), i, sampled=i % 2 == 0)
    assert decider.buffers[1].flicker > 10 * max(decider.buffers[2].flicker, 1e-6)
