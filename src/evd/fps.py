"""Whole-pipeline FPS measurement (sliding window + overall average), from the baseline branch."""

from __future__ import annotations

from collections import deque


class FpsMeter:
    """Measures pipeline throughput from per-frame processing times."""

    def __init__(self, window: int = 30) -> None:
        """Create a meter averaging the current FPS over the last `window` frames."""
        self._durations: deque[float] = deque(maxlen=window)
        self._window_sum = 0.0
        self._total_time = 0.0
        self._frames = 0

    def update(self, seconds: float) -> None:
        """Record the processing time of one frame."""
        seconds = max(seconds, 1e-9)
        if len(self._durations) == self._durations.maxlen:
            self._window_sum -= self._durations[0]
        self._durations.append(seconds)
        self._window_sum += seconds
        self._total_time += seconds
        self._frames += 1

    @property
    def current(self) -> float:
        """Return the FPS averaged over the sliding window."""
        if not self._durations:
            return 0.0
        return len(self._durations) / self._window_sum

    @property
    def average(self) -> float:
        """Return the FPS averaged over all processed frames."""
        if not self._frames:
            return 0.0
        return self._frames / self._total_time

    @property
    def frames(self) -> int:
        """Return the number of processed frames."""
        return self._frames
