"""Unit and integration tests for the Intel DL Streamer backend."""

from __future__ import annotations

import json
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

    def set_label(self, label: str) -> None:
        self._label = label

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


def test_model_proc_configs_valid():
    """All DL Streamer model-proc JSON files follow schema 2.2.0 and match training normalisation."""
    for name in ("yolo11n_vehicle_ft.json", "yolo11n_coco.json", "student_embed.json"):
        path = MODEL_PROC_DIR / name
        assert path.is_file(), f"missing {path}"
        doc = json.loads(path.read_text())
        assert doc["json_schema_version"] == "2.2.0"
        assert doc["input_preproc"][0]["params"]["resize"] == "aspect-ratio"
        assert doc["input_preproc"][0]["params"]["pad_value"] == 114

    ft = json.loads((MODEL_PROC_DIR / "yolo11n_vehicle_ft.json").read_text())
    assert ft["output_postproc"][0]["converter"] == "yolo_v8"
    assert ft["output_postproc"][0]["labels"] == ["vehicle"]

    coco = json.loads((MODEL_PROC_DIR / "yolo11n_coco.json").read_text())
    assert len(coco["output_postproc"][0]["labels"]) == 80

    stu = json.loads((MODEL_PROC_DIR / "student_embed.json").read_text())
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

        # Unsampled odd frames must NEVER map pixel data from VASurface!
        if idx % 2 == 1:
            assert vf.data_calls == 0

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


def test_gst_pipeline_builder_and_cli(sample_video: Path, capsys):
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
    assert "video/x-raw(memory:VASurface)" in gst_zc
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
