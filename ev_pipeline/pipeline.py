"""Main processing loop."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .annotate import annotate_frame
from .detection import Detector, FrameResult, NullDetector
from .display import CONTROLS_HELP, DisplayWindow
from .fps import FpsMeter
from .manual import ManualBoxEditor
from .metadata import JsonMetadataWriter
from .video_io import VideoSink, VideoSource

log = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Runtime options of the pipeline."""

    input_path: Path
    output_video: Path | None = None
    output_json: str | None = None
    display: bool = True
    realtime: bool = False
    max_frames: int | None = None
    prefetch: int = 8
    hw_decode: bool = False
    encoder: str = "cv2"
    mqtt_address: str | None = None
    mqtt_topic: str = "lamki/emergency"


@dataclass
class PipelineSummary:
    """Statistics of a finished pipeline run."""

    frames: int
    average_fps: float
    emergency_frames: int
    interrupted: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the summary to a dictionary."""
        return {
            "frames": self.frames,
            "average_pipeline_fps": round(self.average_fps, 2),
            "emergency_frames": self.emergency_frames,
            "interrupted": self.interrupted,
        }


def run_pipeline(config: PipelineConfig, detector: Detector | None = None) -> PipelineSummary:
    """Process the input video frame by frame and write all requested outputs."""
    detector = detector or NullDetector()
    meter = FpsMeter()
    emergency_frames = 0
    interrupted = False
    sink: VideoSink | None = None
    metadata: JsonMetadataWriter | None = None
    publisher = None
    window: DisplayWindow | None = None

    with VideoSource(config.input_path, prefetch=config.prefetch, hw_decode=config.hw_decode) as source:
        info = source.info
        log.info("Input %s: %dx%d @ %.2f FPS, %d frames", info.path, info.width, info.height, info.fps, info.frame_count)
        frame_size = (info.width, info.height)
        editor = ManualBoxEditor(frame_size)
        frame_period = 1.0 / info.fps
        if hasattr(detector, "start_video"):
            detector.start_video(info.fps)
        try:
            if config.output_video is not None:
                sink = VideoSink(config.output_video, info.fps, frame_size, encoder=config.encoder)
            if config.output_json is not None:
                metadata = JsonMetadataWriter(config.output_json, video=info.to_dict())
            if config.mqtt_address:
                from .mqtt import MqttPublisher

                publisher = MqttPublisher(config.mqtt_address, config.mqtt_topic)
            if config.display:
                window = DisplayWindow(frame_size, editor)
                log.info(CONTROLS_HELP)

            started = time.perf_counter()
            for index, frame in enumerate(source):
                if config.max_frames is not None and index >= config.max_frames:
                    break
                vehicles = detector.detect(frame)
                manual = editor.detections()
                emergency, lights = getattr(detector, "independent_alerts", (None, None))
                result = FrameResult(
                    frame_index=index,
                    timestamp_ms=index * frame_period * 1000.0,
                    vehicles=vehicles + manual,
                    pipeline_fps=meter.current,
                    emergency_vehicle_detected=True if manual else emergency,
                    warning_lights_detected=lights,
                )
                emergency_frames += result.emergency_active
                annotate_frame(frame, result, meter.current, meter.average)
                if sink is not None:
                    sink.write(frame)
                if metadata is not None:
                    metadata.write(result)
                if publisher is not None:
                    publisher.write(result)
                keep_running = window.show(frame) if window is not None else True
                elapsed = time.perf_counter() - started
                meter.update(elapsed)
                if not keep_running or (window is not None and not window.hold()):
                    interrupted = True
                    break
                if config.realtime and elapsed < frame_period:
                    time.sleep(frame_period - elapsed)
                started = time.perf_counter()
        finally:
            summary = PipelineSummary(meter.frames, meter.average, emergency_frames, interrupted)
            if sink is not None:
                sink.close()
            if metadata is not None:
                metadata.close(summary.to_dict())
            if publisher is not None:
                publisher.close(summary.to_dict())
            if window is not None:
                window.close()

    log.info(
        "Processed %d frames, average pipeline FPS %.1f, emergency frames %d",
        summary.frames,
        summary.average_fps,
        summary.emergency_frames,
    )
    return summary
