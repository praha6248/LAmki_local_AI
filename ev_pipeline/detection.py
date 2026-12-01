"""Detection data model and detector interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

BoxXYXY = tuple[int, int, int, int]


def clip_box(box: tuple[float, float, float, float], width: int, height: int) -> BoxXYXY:
    """Return the box as ordered integer pixel coordinates clipped to the frame."""
    x1, x2 = sorted((box[0], box[2]))
    y1, y2 = sorted((box[1], box[3]))
    return (
        int(min(max(x1, 0), width - 1)),
        int(min(max(y1, 0), height - 1)),
        int(min(max(x2, 0), width - 1)),
        int(min(max(y2, 0), height - 1)),
    )


@dataclass(frozen=True)
class FlickerHeatmap:
    """Explanation of an alarm: where in the vehicle box and at what frequency the light flickered.

    ``energy`` and ``freq_hz`` are ``(rows, cols)`` arrays over ``rect`` (pixel
    ``xyxy``); ``energy`` is normalised to a maximum of 1. ``source`` is
    ``grid`` (1-5 Hz band energy of the flicker grid) or ``mask`` (fallback
    from the thresholded flash masks, one frequency for the whole track).
    """

    rect: BoxXYXY
    energy: np.ndarray = field(repr=False)
    freq_hz: np.ndarray = field(repr=False)
    source: str = "grid"

    def peak(self) -> tuple[int, int, float]:
        """``(row, col, frequency_hz)`` of the cell with the highest energy."""
        r, c = np.unravel_index(int(np.argmax(self.energy)), self.energy.shape)
        return int(r), int(c), float(self.freq_hz[r, c])


@dataclass(frozen=True)
class Detection:
    """Single active emergency vehicle detection in pixel coordinates."""

    box_2d: BoxXYXY
    confidence: float
    lightbar_box_2d: BoxXYXY | None = None
    source: str = "model"
    # Diagnostic fields; they are drawn on the video but not written to JSON.
    vehicle_type: str | None = field(default=None, compare=False)
    track_id: int | None = field(default=None, compare=False)
    flash_trace: tuple[float, ...] | None = field(default=None, compare=False, repr=False)
    flicker: FlickerHeatmap | None = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the detection to the output JSON schema."""
        data: dict[str, Any] = {
            "confidence": round(float(self.confidence), 4),
            "box_2d": [int(v) for v in self.box_2d],
        }
        if self.lightbar_box_2d is not None:
            data["lightbar_box_2d"] = [int(v) for v in self.lightbar_box_2d]
        if self.source != "model":
            data["source"] = self.source
        return data


@dataclass
class FrameResult:
    """Per-frame pipeline output."""

    frame_index: int
    timestamp_ms: float
    vehicles: list[Detection] = field(default_factory=list)
    pipeline_fps: float = 0.0
    emergency_vehicle_detected: bool | None = None
    warning_lights_detected: bool | None = None

    @property
    def emergency_active(self) -> bool:
        """Return True when at least one active emergency vehicle is present."""
        return bool(self.vehicles)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the frame result to the output JSON schema."""
        return {
            "frame_index": self.frame_index,
            "timestamp_ms": round(self.timestamp_ms, 3),
            "pipeline_fps": round(self.pipeline_fps, 2),
            "emergency_active": self.emergency_active,
            "emergency_vehicle_detected": self.emergency_vehicle_detected,
            "warning_lights_detected": self.warning_lights_detected,
            "vehicles": [v.to_dict() for v in self.vehicles],
        }


class Detector(Protocol):
    """Interface for emergency vehicle detectors."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return active emergency vehicle detections for a BGR frame."""
        ...


class NullDetector:
    """Placeholder detector that never reports detections."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return an empty detection list."""
        return []
