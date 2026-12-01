"""Shared test fixtures."""

from pathlib import Path

import cv2
import numpy as np
import pytest

FRAME_SIZE = (320, 240)
FRAME_COUNT = 12
FPS = 25.0


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """Create a short synthetic MP4 video."""
    path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, FRAME_SIZE)
    for i in range(FRAME_COUNT):
        frame = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path
