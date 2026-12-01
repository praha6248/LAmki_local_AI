"""Manual bounding box marking with the mouse."""

from __future__ import annotations

import cv2

from .detection import BoxXYXY, Detection, clip_box

MIN_BOX_SIZE = 4
MANUAL_CONFIDENCE = 1.0


class ManualBoxEditor:
    """Mouse-driven editor for manually marked emergency vehicle boxes."""

    def __init__(self, frame_size: tuple[int, int]) -> None:
        """Create an editor for frames of the given (width, height)."""
        self.width, self.height = frame_size
        self.boxes: list[BoxXYXY] = []
        self._anchor: tuple[int, int] | None = None
        self._cursor: tuple[int, int] | None = None

    def handle_mouse(self, event: int, x: int, y: int, flags: int = 0, param: object = None) -> None:
        """OpenCV mouse callback: left drag adds a box, right click removes one."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._anchor = self._cursor = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._anchor is not None:
            self._cursor = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self._anchor is not None:
            box = clip_box((*self._anchor, x, y), self.width, self.height)
            if box[2] - box[0] >= MIN_BOX_SIZE and box[3] - box[1] >= MIN_BOX_SIZE:
                self.boxes.append(box)
            self._anchor = self._cursor = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.remove_at(x, y)

    @property
    def pending_box(self) -> BoxXYXY | None:
        """Return the box currently being dragged, if any."""
        if self._anchor is None or self._cursor is None:
            return None
        return clip_box((*self._anchor, *self._cursor), self.width, self.height)

    def remove_at(self, x: int, y: int) -> bool:
        """Remove the most recently added box containing the point."""
        for i in range(len(self.boxes) - 1, -1, -1):
            x1, y1, x2, y2 = self.boxes[i]
            if x1 <= x <= x2 and y1 <= y <= y2:
                del self.boxes[i]
                return True
        return False

    def undo(self) -> None:
        """Remove the most recently added box."""
        if self.boxes:
            self.boxes.pop()

    def clear(self) -> None:
        """Remove all boxes."""
        self.boxes.clear()

    def detections(self) -> list[Detection]:
        """Return manual boxes as detections."""
        return [Detection(box_2d=box, confidence=MANUAL_CONFIDENCE, source="manual") for box in self.boxes]
