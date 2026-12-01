"""Video file reading and writing."""

from __future__ import annotations

import math
import queue
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

DEFAULT_FPS = 30.0


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties of an input video."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize video properties to a dictionary."""
        return asdict(self)


class VideoSource:
    """Video reader that decodes frames on a background thread."""

    def __init__(self, path: str | Path, prefetch: int = 8, hw_decode: bool = False) -> None:
        """Open the video file and start prefetching frames.

        With ``hw_decode`` the FFmpeg backend is asked for VA-API hardware
        decoding (Intel iGPU / Quick Sync); OpenCV silently falls back to
        software decoding when no accelerator is available.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Input video not found: {path}")
        if hw_decode:
            params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_VAAPI]
            self._cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
        else:
            self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 0:
            fps = DEFAULT_FPS
        self.info = VideoInfo(
            path=path.as_posix(),
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(fps),
            frame_count=max(int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0),
        )
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(prefetch, 1))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read_loop, name="video-reader", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        """Decode frames and push them to the queue until the video ends."""
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    break
                self._put(frame)
        finally:
            self._put(None)

    def _put(self, item: np.ndarray | None) -> None:
        """Put an item on the queue unless the reader is being stopped."""
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield decoded BGR frames in order."""
        while True:
            frame = self._queue.get()
            if frame is None:
                return
            yield frame

    def close(self) -> None:
        """Stop the reader thread and release the capture."""
        self._stop.set()
        self._thread.join(timeout=5)
        self._cap.release()

    def __enter__(self) -> VideoSource:
        """Return the source for use in a with-statement."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the source on context exit."""
        self.close()


class VideoSink:
    """Writes annotated frames to an MP4 file.

    ``encoder="qsv"`` pipes raw frames to FFmpeg's ``h264_qsv`` encoder (Intel
    iGPU), which is much cheaper than software encoding. When FFmpeg or Quick
    Sync is unavailable the OpenCV ``mp4v`` writer is used.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], encoder: str = "cv2") -> None:
        """Create the output file for frames of the given (width, height)."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen | None = None
        self._writer = None
        if encoder == "qsv" and shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.3f}", "-i", "-",
                "-c:v", "h264_qsv", "-preset", "veryfast", str(self.path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            return
        self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {self.path}")

    def write(self, frame: np.ndarray) -> None:
        """Append a frame to the video."""
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self._writer.write(frame)

    def close(self) -> None:
        """Finalize the video file."""
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait()
        else:
            self._writer.release()
