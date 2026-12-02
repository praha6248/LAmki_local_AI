"""Declarative GStreamer / Intel DL Streamer pipeline builder and runner.

Supports three deployment modes using the exact same OpenVINO IR models and
:class:`~ev_pipeline.decider.TrackTemporalDecider` logic as the Python runtime:

1. **Zero-copy Intel iGPU + NPU** (``zero_copy=True``): ``VASurface`` hardware
   decoding, ``vaapi-surface-sharing`` preprocessing into ``gvadetect`` on GPU,
   ``gvatrack`` in C++, ``gvaclassify`` crop embeddings on NPU/GPU, ``gvapython``
   temporal TCN scoring and hardware ``vah264enc`` encoding.
2. **Portable CPU GStreamer** (``zero_copy=False``): software decode, CPU
   OpenVINO execution and MP4 / JSONL / display sinks.
3. **Multi-stream RTSP / file smart-city mode**: ``N`` camera feeds sharing
   compiled detector and student instances via ``model-instance-id`` and
   publishing JSON alerts to MQTT, Kafka or JSONL.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openvino as ov

from ..variants import EdgeConfig

REPO_ROOT = Path(__file__).resolve().parents[2]

# Defaults chosen by a parameter sweep of this backend (README, "Intel DL Streamer backend"):
# on 20 long valid+test clips with active lights they detect 18/20 vehicles instead of 16/20
# (0.20 / 0.45) and raise frame-level F1 from 0.66 to 0.76, at the cost of more false-alarm time
# on vehicles with lights off. The Python backend keeps its own defaults (0.20 / 0.45).
DLS_DET_CONF = 0.30    # gvadetect threshold: drops non-vehicle boxes such as shop fronts
DLS_THRESHOLD = 0.40   # combined emergency alarm threshold of the temporal decision
# Colour conversion on all CPU cores (n-threads=0 = automatic): single-threaded videoconvert was
# the bottleneck on 1080p60 (29.8 FPS for the whole pipeline; 60.3 FPS with all cores).
VIDEOCONVERT = "videoconvert n-threads=0"
# Roof flicker energy (1-5 Hz, flicker.py) the combined and light alarms need. tcn_lab alone fires on
# emergency vehicles with the lights off; on verified lights-off clips the gate cut the false-alarm
# time by 43 % with all 16 checked active-light vehicles still detected (release dataset 2026-12-02).
DLS_FLICKER_GATE = 0.03


@dataclass
class DlStreamerConfig:
    """Configuration for building and executing an Intel DL Streamer pipeline."""

    input_source: str | Path
    models_dir: Path = Path("models")
    model_proc_dir: Path = REPO_ROOT / "dlstreamer" / "model_proc"
    temporal: str = EdgeConfig.temporal
    detector_device: str = "GPU"
    embed_device: str = "NPU"
    temporal_device: str = "CPU"
    detect_every: int = 1
    sample_fps: float = 15.0
    fps: float = 30.0
    threshold: float | None = None
    zero_copy: bool = False
    # Embed crops with gvaclassify (faster) instead of the Python backend's embedder
    # in gvapython (same features as --backend python). Zero-copy implies it.
    gva_classify: bool = False
    # gvadetect confidence threshold (None: DLS_DET_CONF) and gvatrack algorithm.
    det_conf: float | None = None
    # Per-frame track states (JSON Lines) for the desktop app; None disables them.
    tracks_out: str | None = None
    tracker: str = "short-term-imageless"
    min_box: int | None = None  # smallest vehicle box side (pixels) the decision considers; None: 16
    flicker_gate: float | None = None  # roof flicker energy the alarms need; None: DLS_FLICKER_GATE
    output_video: Path | None = None
    output_json: str | None = None
    display: bool = False
    realtime: bool = False
    mqtt_address: str | None = None
    mqtt_topic: str = "lamki/emergency"
    stream_id: str = "cam0"


def dlstreamer_available() -> bool:
    """Return True when ``gst-launch-1.0`` and the ``gvadetect`` plugin are installed."""
    if not shutil.which("gst-launch-1.0") or not shutil.which("gst-inspect-1.0"):
        return False
    proc = subprocess.run(
        ["gst-inspect-1.0", "gvadetect"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


@functools.lru_cache(maxsize=None)
def _gst_has(element: str) -> bool:
    """Return True when ``gst-inspect-1.0`` knows ``element`` (cached per process)."""
    if not shutil.which("gst-inspect-1.0"):
        return False
    proc = subprocess.run(["gst-inspect-1.0", element], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return proc.returncode == 0


@functools.lru_cache(maxsize=None)
def _available_devices() -> tuple[str, ...]:
    """OpenVINO devices visible in this environment (e.g. ``CPU``, ``GPU``, ``NPU``)."""
    try:
        return tuple(ov.Core().available_devices)
    except RuntimeError:
        return ("CPU",)


def _primary_device(spec: str) -> str:
    """Pick the first device of a ``"NPU,GPU,CPU"`` priority list that OpenVINO can see.

    Mirrors :func:`ev_pipeline.ov_runtime.compile_with_fallback`, so both backends
    place the models on the same hardware. Falls back to ``CPU``.
    """
    available = _available_devices()
    for dev in (d.strip() for d in spec.split(",") if d.strip()):
        if dev in available or any(a.startswith(dev) for a in available):
            return dev
    return "CPU"


def _h264_encoder(zero_copy: bool) -> str:
    """H.264 encoder chain for the annotated MP4 (Intel iGPU encoder when present).

    System-memory frames go through ``videoconvert`` to NV12: a ``vapostproc``
    here would renegotiate VA memory all the way up to the decoder and fail.
    """
    if _gst_has("vah264enc") or not _gst_has("x264enc"):
        return "vah264enc" if zero_copy else f'{VIDEOCONVERT} ! capsfilter caps="video/x-raw,format=NV12" ! vah264enc'
    return f"{VIDEOCONVERT} ! x264enc tune=zerolatency speed-preset=veryfast"


def prepare_dlstreamer_student(models_dir: Path, dynamic_out: Path | None = None) -> tuple[Path, int]:
    """Return ``(student_xml_path, batch_size)`` suitable for ``gvaclassify``.

    ``models/student_int8.xml`` is exported with static shape ``[8, 3, 160, 160]``
    for NPU execution. For CPU/GPU ``gvaclassify`` a dynamically batched copy
    ``[?, 3, 160, 160]`` avoids padding when fewer than 8 vehicles are visible.
    """
    src = (models_dir / "student_int8.xml").resolve()
    target = (dynamic_out or (models_dir / "cache" / "student_dlstreamer_dyn.xml")).resolve()
    if not target.is_file() and src.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        core = ov.Core()
        model = core.read_model(str(src))
        shape = model.input(0).get_partial_shape()
        h, w = int(shape[2].get_length()), int(shape[3].get_length())
        model.reshape({0: ov.PartialShape([ov.Dimension(1, 32), 3, h, w])})
        ov.save_model(model, str(target), compress_to_fp16=False)
    return (target, 1) if target.is_file() else (src, 8)


def _source_chain(source: str, zero_copy: bool) -> str:
    """Build the input + decode GStreamer elements for a local file or RTSP URI."""
    is_uri = "://" in source
    if is_uri:
        src = f'urisourcebin uri={shlex.quote(source)} ! decodebin3'
    else:
        src = f'filesrc location={shlex.quote(str(Path(source).resolve()))} ! decodebin3'
    if zero_copy:
        # GStreamer "va" plugin memory type (the old gstreamer-vaapi name was VASurface).
        return f'{src} ! vapostproc ! capsfilter caps="video/x-raw(memory:VAMemory)"'
    # BGRx, not BGR: for 3-channel BGR frames gvadetect converts to the model's RGB input in place,
    # which swaps red and blue in the annotated video and in gvapython's flash features.
    return f'{src} ! {VIDEOCONVERT} ! capsfilter caps="video/x-raw,format=BGRx"'


def _single_stream_branch(cfg: DlStreamerConfig, shared_instances: bool = False) -> str:
    """Build the ``source -> detect -> track -> classify -> gvapython`` chain for one stream."""
    det_dev = _primary_device(cfg.detector_device)
    emb_dev = _primary_device(cfg.embed_device)

    tuned = EdgeConfig(models_dir=cfg.models_dir, temporal=cfg.temporal)
    det_xml = (cfg.models_dir / tuned.detector_model).resolve()
    stu_proc = (cfg.model_proc_dir / "student_embed.json").resolve()
    # Without pixels in system memory (zero-copy) only gvaclassify can embed the crops.
    use_classify = cfg.gva_classify or cfg.zero_copy

    stu_xml, stu_batch = (cfg.models_dir / "student_int8.xml").resolve(), 8
    if use_classify and not emb_dev.startswith("NPU"):
        stu_xml, stu_batch = prepare_dlstreamer_student(cfg.models_dir)

    reclassify = max(1, round(cfg.fps / cfg.sample_fps))
    preproc = " pre-process-backend=vaapi-surface-sharing" if cfg.zero_copy else ""
    det_inst = " model-instance-id=lamki_yolo" if shared_instances else ""
    emb_inst = " model-instance-id=lamki_student" if shared_instances else ""

    gva_py_module = (REPO_ROOT / "ev_pipeline" / "dlstreamer" / "gva_temporal.py").resolve()
    py_kwargs = {
        "models_dir": str(cfg.models_dir.resolve()),
        "temporal": cfg.temporal,
        "temporal_device": cfg.temporal_device,
        "embed_device": emb_dev,
        "sample_fps": cfg.sample_fps,
        "fps": cfg.fps,
        "stream_id": cfg.stream_id,
        "hsv_flash": not cfg.zero_copy,
        "preload_embedder": not use_classify,
    }
    py_kwargs["threshold"] = cfg.threshold if cfg.threshold is not None else DLS_THRESHOLD
    if cfg.output_json and cfg.output_json != "-":
        py_kwargs["json_out"] = str(frames_path(cfg.output_json).resolve())
    elif cfg.output_json == "-":
        py_kwargs["json_out"] = "-"
    py_kwargs["flicker_gate"] = cfg.flicker_gate if cfg.flicker_gate is not None else DLS_FLICKER_GATE
    if cfg.min_box is not None:
        py_kwargs["min_box"] = int(cfg.min_box)
    if cfg.tracks_out:
        py_kwargs["tracks_out"] = str(Path(cfg.tracks_out).resolve())

    kwarg_str = shlex.quote(json.dumps(py_kwargs, separators=(",", ":")))

    parts = [
        _source_chain(str(cfg.input_source), cfg.zero_copy),
        (
            # No model-proc: gvadetect reads the YOLO type, labels and letterboxing from the
            # Ultralytics metadata in the IR and then matches the Python detector's boxes.
            f"gvadetect model={shlex.quote(str(det_xml))} "
            f"device={det_dev} inference-interval={max(1, cfg.detect_every)} threshold={cfg.det_conf if cfg.det_conf is not None else DLS_DET_CONF:.2f}"
            f"{preproc}{det_inst}"
        ),
        "queue",
        f"gvatrack tracking-type={cfg.tracker}",
        "queue",
    ]
    if use_classify:
        # gvaclassify embeds the detector box as is; gvapython embeds it enlarged by 10 %
        # like the training crops, which keeps the alarm steadier (see README).
        parts += [
            (
                f"gvaclassify model={shlex.quote(str(stu_xml))} model-proc={shlex.quote(str(stu_proc))} "
                f"device={emb_dev} inference-region=roi-list reclassify-interval={reclassify} batch-size={stu_batch}"
                f"{preproc}{emb_inst}"
            ),
            "queue",
        ]
    parts += [
        f"gvapython module={shlex.quote(str(gva_py_module))} class=GvaTemporalDecider kwarg={kwarg_str}",
    ]
    if cfg.mqtt_address:
        parts.extend(
            [
                "gvametaconvert add-tensor-data=false",
                f"gvametapublish method=mqtt address={shlex.quote(cfg.mqtt_address)} topic={shlex.quote(cfg.mqtt_topic)}",
            ]
        )
    return " ! ".join(parts)


def build_gst_pipeline(cfg: DlStreamerConfig) -> str:
    """Build a complete single-stream ``gst-launch-1.0`` pipeline description."""
    sync = "true" if cfg.realtime else "false"
    chain = [_single_stream_branch(cfg, shared_instances=False)]

    if cfg.display or cfg.output_video is not None:
        # gvafpscounter must follow gvawatermark for displ-avgfps to draw the FPS.
        # Draw only the decision (EMERGENCY / lightbar regions added by gvapython), not every detected vehicle.
        chain.append("gvawatermark displ-avgfps=true displ-cfg=hide-roi=vehicle,font-scale=0.4 ! gvafpscounter")

    if cfg.output_video is not None:
        out_mp4 = shlex.quote(str(Path(cfg.output_video).resolve()))
        Path(cfg.output_video).parent.mkdir(parents=True, exist_ok=True)
        chain.append(f"{_h264_encoder(cfg.zero_copy)} ! h264parse ! mp4mux ! filesink location={out_mp4} sync={sync}")
    elif cfg.display:
        chain.append(f"{VIDEOCONVERT} ! autovideosink sync={sync}")
    else:
        chain.append(f"gvafpscounter ! fakesink sync={sync} async=false")

    return " ! ".join(chain)


def build_multistream_gst_pipeline(sources: list[str], base_cfg: DlStreamerConfig) -> str:
    """Build a multi-camera pipeline sharing detector and student weights via ``model-instance-id``."""
    if not sources:
        raise ValueError("sources must contain at least one file path or RTSP URI")
    branches = []
    for idx, src in enumerate(sources):
        sub = DlStreamerConfig(
            input_source=src,
            models_dir=base_cfg.models_dir,
            model_proc_dir=base_cfg.model_proc_dir,
            temporal=base_cfg.temporal,
            detector_device=base_cfg.detector_device,
            embed_device=base_cfg.embed_device,
            temporal_device=base_cfg.temporal_device,
            detect_every=base_cfg.detect_every,
            sample_fps=base_cfg.sample_fps,
            fps=base_cfg.fps,
            threshold=base_cfg.threshold,
            zero_copy=base_cfg.zero_copy,
            gva_classify=base_cfg.gva_classify,
            det_conf=base_cfg.det_conf,
            tracker=base_cfg.tracker,
            min_box=base_cfg.min_box,
            flicker_gate=base_cfg.flicker_gate,
            output_json=f"{Path(base_cfg.output_json).stem}_cam{idx}.jsonl" if base_cfg.output_json else None,
            mqtt_address=base_cfg.mqtt_address,
            mqtt_topic=base_cfg.mqtt_topic,
            stream_id=f"cam{idx}",
        )
        branches.append(_single_stream_branch(sub, shared_instances=True) + " ! fakesink sync=false async=false")
    return "  ".join(branches)


def frames_path(output_json: str | Path) -> Path:
    """JSON Lines file gvapython writes; a ``.json`` target is assembled from it afterwards.

    gvapython has no end-of-stream hook and gst-launch may exit without
    finalising Python, so the callback streams one flushed record per frame.
    """
    path = Path(output_json)
    return path if path.suffix.lower() == ".jsonl" else path.with_name(path.name + ".part.jsonl")


def probe_video(source: str | Path) -> dict[str, Any] | None:
    """``{"path", "width", "height", "fps", "frame_count"}`` of a local file (None for streams)."""
    if "://" in str(source) or not Path(source).is_file():
        return None
    import cv2

    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        return {
            "path": Path(source).as_posix(),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(fps) if fps and fps > 0 else 30.0,
            "frame_count": max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0),
        }
    finally:
        cap.release()


_FPS_LINE = re.compile(r"FpsCounter\((?:overall|average)[^)]*\):\s*total=([0-9.]+)\s*fps")


def assemble_json(cfg: DlStreamerConfig, average_fps: float | None, interrupted: bool) -> None:
    """Turn the per-frame JSON Lines of gvapython into the CLI's ``.json`` document."""
    if not cfg.output_json or cfg.output_json == "-" or Path(cfg.output_json).suffix.lower() == ".jsonl":
        return
    part = frames_path(cfg.output_json)
    if not part.is_file():
        return
    frames = [line for line in part.read_text(encoding="utf-8").splitlines() if line.strip()]
    emergency = sum(1 for line in frames if '"emergency_active":true' in line)
    video = probe_video(cfg.input_source) or {"path": str(cfg.input_source), "fps": cfg.fps}
    summary = {
        "frames": len(frames),
        "average_pipeline_fps": round(average_fps, 2) if average_fps is not None else None,
        "emergency_frames": emergency,
        "interrupted": interrupted,
        "backend": "dlstreamer",
    }
    out = Path(cfg.output_json)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write('{"video": ' + json.dumps(video) + ', "frames": [\n')
        fh.write(",\n".join(frames))
        fh.write('\n], "summary": ' + json.dumps(summary) + "}\n")
    part.unlink()


def run_dlstreamer_pipeline(cfg: DlStreamerConfig) -> int:
    """Execute the configured Intel DL Streamer pipeline via ``gst-launch-1.0``."""
    if not str(cfg.input_source).startswith(("rtsp://", "rtsps://", "http://", "https://")):
        if not Path(cfg.input_source).is_file():
            raise FileNotFoundError(f"Input video not found: {cfg.input_source}")
    if not dlstreamer_available():
        raise RuntimeError(
            "Intel DL Streamer GStreamer plugins ('gvadetect') are not installed in this environment. "
            "Run inside 'docker compose -f docker-compose.dlstreamer.yml', use '--print-gst-pipeline' "
            "to inspect the generated pipeline, or use '--backend python'."
        )
    pipeline_str = build_gst_pipeline(cfg)
    cmd = ["gst-launch-1.0", "-e", *shlex.split(pipeline_str)]
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_py}" if existing_py else str(REPO_ROOT)
    average_fps = None
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            match = _FPS_LINE.search(line)
            if match:
                average_fps = float(match.group(1))  # the last report covers the whole run
    assemble_json(cfg, average_fps, interrupted=proc.returncode != 0)
    return proc.returncode
