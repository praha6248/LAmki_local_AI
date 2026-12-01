"""Drawing of detections and the HUD panel (baseline-branch style + vehicle type, light bar, debug)."""
from __future__ import annotations

import cv2
import numpy as np

COLOR_ALERT = (0, 0, 255)
COLOR_CLEAR = (0, 150, 0)
COLOR_MANUAL = (255, 0, 255)
COLOR_LIGHTBAR = (0, 255, 255)
COLOR_PENDING = (255, 255, 0)
COLOR_TEXT = (255, 255, 255)
COLOR_OTHER = (160, 160, 160)
FONT = cv2.FONT_HERSHEY_SIMPLEX

TYPE_LABEL = {"police": "POLICE", "fire_truck": "FIRE", "ambulance": "AMBULANCE", None: "EMERGENCY"}


def text_style(frame: np.ndarray) -> tuple[float, int]:
    """Font scale and line thickness suited to the frame resolution."""
    scale = max(0.45, frame.shape[0] / 1080.0 * 0.8)
    return scale, max(1, round(scale * 2))


def draw_label(frame, text, anchor, color, scale, thickness, above=True) -> None:
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(2, thickness * 2)
    box_height = height + baseline + 2 * pad
    x, y = anchor
    if not above:
        y += box_height
    y = max(y, box_height)
    cv2.rectangle(frame, (x, y - box_height), (x + width + 2 * pad, y), color, cv2.FILLED)
    cv2.putText(frame, text, (x + pad, y - baseline - pad), FONT, scale, COLOR_TEXT, thickness, cv2.LINE_AA)


def draw_box(frame, box, color, thickness, label=None, label_above=True) -> None:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        scale, text_thickness = text_style(frame)
        anchor = (x1, y1) if label_above else (x1, y2)
        draw_label(frame, label, anchor, color, scale * 0.75, text_thickness, above=label_above)


def draw_detections(frame, tracks, active, types=None, flashes=None, draw_all=True, debug=False) -> None:
    scale, thickness = text_style(frame)
    active_ids = {a.track_id for a in active}
    if draw_all:
        for t in tracks:
            if t.track_id in active_ids:
                continue
            draw_box(frame, t.box, COLOR_OTHER, 1)
            if debug and flashes and t.track_id in flashes:
                fl = flashes[t.track_id]
                vt, vc = (types or {}).get(t.track_id, (None, 0.0))
                txt = f"#{t.track_id} {vt or '-'}:{vc:.2f} {fl.color or '-'} tr{fl.transitions} s{fl.score:.2f}"
                x1, y1 = int(t.box[0]), int(t.box[1])
                cv2.putText(frame, txt, (x1, max(12, y1 - 4)), FONT, scale * 0.5, COLOR_OTHER, 1, cv2.LINE_AA)
    for a in active:
        if a.source == "manual":
            draw_box(frame, a.box, COLOR_MANUAL, thickness + 1, "manual")
            continue
        draw_box(frame, a.box, COLOR_ALERT, thickness + 1, f"{TYPE_LABEL.get(a.vtype, 'EMERGENCY')} {a.confidence:.2f}")
        if a.lightbar_box:
            draw_box(frame, a.lightbar_box, COLOR_LIGHTBAR, thickness, "lightbar", label_above=False)


def draw_hud(frame, frame_index, timestamp_ms, n_active, current_fps, average_fps, info="") -> None:
    """Whole-pipeline FPS panel + status bar (green / red)."""
    scale, thickness = text_style(frame)
    lines = [
        f"Pipeline FPS: {current_fps:5.1f} (avg {average_fps:5.1f})",
        f"Frame {frame_index}  t={timestamp_ms / 1000.0:.2f}s",
    ]
    if info:
        lines.append(info)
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
    if n_active:
        status, color = f"EMERGENCY ACTIVE ({n_active})", COLOR_ALERT
    else:
        status, color = "No active emergency vehicle", COLOR_CLEAR
    draw_label(frame, status, (0, panel_h + line_height + pad), color, scale, thickness)


def annotate_frame(frame, frame_index, timestamp_ms, tracks, active, current_fps, average_fps,
                   types=None, flashes=None, info="", draw_all=True, debug=False) -> np.ndarray:
    draw_detections(frame, tracks, active, types, flashes, draw_all, debug)
    draw_hud(frame, frame_index, timestamp_ms, len(active), current_fps, average_fps, info)
    return frame
