"""Per-frame metadata.

.jsonl (default) -> one JSON object per frame, streamed (complete even if interrupted); "-" -> stdout
.json            -> document {"video": {...}, "frames": [...], "summary": {...}}
Per frame: frame_id, timestamp_ms, emergency_active, vehicles[box_2d, confidence, lightbar_box_2d, track_id, type], fps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STDOUT = "-"


def frame_record(frame_id: int, timestamp_ms: float, fps: float, active) -> dict:
    vehicles = []
    for v in active:
        d = {"box_2d": [int(c) for c in v.box], "confidence": round(float(v.confidence), 4)}
        if v.lightbar_box:
            d["lightbar_box_2d"] = [int(c) for c in v.lightbar_box]
        d["track_id"] = int(v.track_id)
        if v.vtype:
            d["type"] = v.vtype
        vehicles.append(d)
    return {
        "frame_id": frame_id,
        "timestamp_ms": round(timestamp_ms, 1),
        "emergency_active": len(vehicles) > 0,
        "vehicles": vehicles,
        "fps": round(fps, 1),
    }


class JsonMetadataWriter:
    def __init__(self, target: str | Path, video: dict | None = None) -> None:
        self.target = str(target)
        self._first = True
        if self.target == STDOUT:
            self._stream, self._lines, self._owns = sys.stdout, True, False
            return
        path = Path(self.target)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("w", encoding="utf-8", newline="\n")
        self._owns = True
        self._lines = path.suffix.lower() == ".jsonl"
        if not self._lines:
            self._stream.write('{"video": ' + json.dumps(video or {}) + ', "frames": [\n')

    def write(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":"))
        if self._lines:
            self._stream.write(line + "\n")
            if not self._owns:
                self._stream.flush()
            return
        if not self._first:
            self._stream.write(",\n")
        self._stream.write(line)
        self._first = False

    def close(self, summary: dict | None = None) -> None:
        if not self._lines:
            self._stream.write('\n], "summary": ' + json.dumps(summary or {}) + "}\n")
        if self._owns:
            self._stream.close()
        else:
            self._stream.flush()
