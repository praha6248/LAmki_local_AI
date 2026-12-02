"""Per-frame JSON metadata output."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from .detection import FrameResult

STDOUT = "-"


class JsonMetadataWriter:
    """Streams per-frame metadata as a JSON document, JSON Lines file or stdout."""

    def __init__(self, target: str | Path, video: dict[str, Any] | None = None) -> None:
        """Open the target; `.jsonl` or `-` selects JSON Lines, otherwise a JSON document."""
        self.target = str(target)
        self._first = True
        if self.target == STDOUT:
            self._stream: TextIO = sys.stdout
            self._lines = True
            self._owns_stream = False
            return
        path = Path(self.target)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("w", encoding="utf-8", newline="\n")
        self._owns_stream = True
        self._lines = path.suffix.lower() == ".jsonl"
        if not self._lines:
            self._stream.write('{"video": ')
            self._stream.write(json.dumps(video or {}))
            self._stream.write(', "frames": [\n')

    def write(self, result: FrameResult) -> None:
        """Write metadata of a single frame."""
        line = json.dumps(result.to_dict(), separators=(",", ":"))
        if self._lines:
            self._stream.write(line + "\n")
            if not self._owns_stream:
                self._stream.flush()
            return
        if not self._first:
            self._stream.write(",\n")
        self._stream.write(line)
        self._first = False

    def flush(self) -> None:
        """Push buffered records to the target (for writers in short-lived hosts)."""
        self._stream.flush()

    def close(self, summary: dict[str, Any] | None = None) -> None:
        """Finish the document, optionally appending a run summary."""
        if not self._lines:
            self._stream.write('\n], "summary": ')
            self._stream.write(json.dumps(summary or {}))
            self._stream.write("}\n")
        if self._owns_stream:
            self._stream.close()
        else:
            self._stream.flush()
