"""Per-frame metadata (same format as the baseline branch).

.json  -> document {"video": {...}, "frames": [...], "summary": {...}}
.jsonl -> one JSON line per frame (streamed, complete even if interrupted); "-" -> JSON Lines to stdout
Required keys: emergency_active, vehicles[].confidence, vehicles[].box_2d (+ lightbar_box_2d, type).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STDOUT = "-"


def frame_record(frame_index: int, timestamp_ms: float, pipeline_fps: float, active) -> dict:
    vehicles = []
    for v in active:
        d = {"confidence": round(float(v.confidence), 4), "box_2d": [int(c) for c in v.box]}
        if v.lightbar_box:
            d["lightbar_box_2d"] = [int(c) for c in v.lightbar_box]
        if v.vtype:
            d["type"] = v.vtype
        if v.source != "model":
            d["source"] = v.source
        vehicles.append(d)
    return {
        "frame_index": frame_index,
        "timestamp_ms": round(timestamp_ms, 3),
        "pipeline_fps": round(pipeline_fps, 2),
        "emergency_active": len(vehicles) > 0,
        "vehicles": vehicles,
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
