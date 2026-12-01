"""Drawing of detections and the FPS/status overlay."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .detection import BoxXYXY, Detection, FrameResult

COLOR_ALERT = (0, 0, 255)
COLOR_CLEAR = (0, 150, 0)
COLOR_MANUAL = (255, 0, 255)
COLOR_LIGHTBAR = (0, 255, 255)
COLOR_PENDING = (255, 255, 0)
COLOR_TEXT = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text_style(frame: np.ndarray) -> tuple[float, int]:
    """Return font scale and line thickness suited to the frame resolution."""
    scale = max(0.45, frame.shape[0] / 1080.0 * 0.8)
    return scale, max(1, round(scale * 2))


def draw_label(
    frame: np.ndarray,
    text: str,
    anchor: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
    thickness: int,
    above: bool = True,
) -> None:
    """Draw text on a filled box placed above (or below) the anchor point."""
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(2, thickness * 2)
    box_height = height + baseline + 2 * pad
    x, y = anchor
    if not above:
        y += box_height
    y = max(y, box_height)
    cv2.rectangle(frame, (x, y - box_height), (x + width + 2 * pad, y), color, cv2.FILLED)
    cv2.putText(frame, text, (x + pad, y - baseline - pad), FONT, scale, COLOR_TEXT, thickness, cv2.LINE_AA)


def draw_box(
    frame: np.ndarray,
    box: BoxXYXY,
    color: tuple[int, int, int],
    thickness: int,
    label: str | None = None,
    label_above: bool = True,
) -> None:
    """Draw a rectangle with an optional label above or below it."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        scale, text_thickness = text_style(frame)
        anchor = (x1, y1) if label_above else (x1, y2)
        draw_label(frame, label, anchor, color, scale * 0.75, text_thickness, above=label_above)


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> None:
    """Draw vehicle and lightbar boxes for all detections."""
    _, thickness = text_style(frame)
    for det in detections:
        manual = det.source == "manual"
        color = COLOR_MANUAL if manual else COLOR_ALERT
        tag = "manual" if manual else (det.vehicle_type or "emergency")
        draw_box(frame, det.box_2d, color, thickness + 1, f"{tag} {det.confidence:.2f}")
        if det.lightbar_box_2d is not None:
            draw_box(frame, det.lightbar_box_2d, COLOR_LIGHTBAR, thickness, "lights", label_above=False)
        if det.flash_trace:
            draw_flash_trace(frame, det.box_2d, det.flash_trace, thickness)


def draw_flash_trace(frame: np.ndarray, box: BoxXYXY, trace: tuple[float, ...], thickness: int) -> None:
    """Draw the recent flash signal of a track as a small live waveform above its box.

    A strobe shows up as a square-ish wave, which makes the detection evident.
    """
    values = np.asarray(trace[-60:], dtype=np.float32)
    if len(values) < 2:
        return
    x1, y1, x2, _ = box
    width = max(60, x2 - x1)
    height = max(18, frame.shape[0] // 25)
    top = max(0, y1 - height - 6 * thickness - 14)
    peak = float(values.max()) or 1.0
    xs = np.linspace(x1, x1 + width, len(values))
    ys = top + height - values / peak * height
    pts = np.stack([xs, ys], 1).astype(np.int32)
    cv2.rectangle(frame, (x1, top), (x1 + width, top + height), (40, 40, 40), cv2.FILLED)
    cv2.polylines(frame, [pts], False, COLOR_LIGHTBAR, max(1, thickness - 1), cv2.LINE_AA)


def draw_hud(frame: np.ndarray, result: FrameResult, current_fps: float, average_fps: float) -> None:
    """Draw the pipeline FPS panel and emergency status banner."""
    scale, thickness = text_style(frame)
    lines = [
        f"Pipeline FPS: {current_fps:5.1f} (avg {average_fps:5.1f})",
        f"Frame {result.frame_index}  t={result.timestamp_ms / 1000.0:.2f}s",
    ]
    sizes = [cv2.getTextSize(line, FONT, scale, thickness) for line in lines]
    pad = max(4, thickness * 4)
    line_height = max(h + b for (_, h), b in sizes) + pad
    panel_w = min(max(w for (w, _), _ in sizes) + 2 * pad, frame.shape[1])
    panel_h = min(line_height * len(lines) + pad, frame.shape[0])
    roi = frame[0:panel_h, 0:panel_w]
    roi[:] = cv2.convertScaleAbs(roi, alpha=0.35)
    for i, line in enumerate(lines):
        y = pad + line_height * (i + 1) - sizes[i][1] - pad // 2
        cv2.putText(frame, line, (pad, y), FONT, scale, COLOR_TEXT, thickness, cv2.LINE_AA)
    if result.emergency_vehicle_detected is None and result.warning_lights_detected is None:
        status = f"EMERGENCY ACTIVE ({len(result.vehicles)})" if result.emergency_active else "No active emergency vehicle"
        color = COLOR_ALERT if result.emergency_active else COLOR_CLEAR
        draw_label(frame, status, (0, panel_h + line_height + pad), color, scale, thickness)
        return
    for i, (name, active) in enumerate((
        ("Emergency vehicle", result.emergency_vehicle_detected),
        ("Warning lights on", result.warning_lights_detected),
    ), 1):
        color = COLOR_ALERT if active else COLOR_CLEAR
        state = "unavailable" if active is None else ("detected" if active else "no alert")
        draw_label(frame, f"{name}: {state}", (0, panel_h + i * (line_height + pad)), color, scale, thickness)


def annotate_frame(frame: np.ndarray, result: FrameResult, current_fps: float, average_fps: float,
                   *, boxes: list[Detection] | None = None) -> np.ndarray:
    """Draw detections and the overlay onto the frame in place and return it."""
    draw_detections(frame, result.vehicles if boxes is None else boxes)
    draw_hud(frame, result, current_fps, average_fps)
    return frame
