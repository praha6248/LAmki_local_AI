"""Interactive preview window."""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from .annotate import COLOR_MANUAL, COLOR_PENDING, draw_box, text_style
from .manual import ManualBoxEditor

WINDOW_NAME = "Emergency Vehicle Detection"
KEY_ESC = 27
CONTROLS_HELP = (
    "Controls: SPACE pause/resume | N next frame (paused) | "
    "left drag add box | right click remove box | U undo | C clear | Q/ESC quit"
)


def display_available() -> bool:
    """Return True when a graphical display can be opened."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


class DisplayWindow:
    """OpenCV window with playback controls and manual box drawing."""

    def __init__(self, frame_size: tuple[int, int], editor: ManualBoxEditor, max_width: int = 1280) -> None:
        """Open the window sized to fit `max_width` and attach the box editor."""
        self.editor = editor
        self.paused = False
        self._step = False
        self._closed = False
        self._frame: np.ndarray | None = None
        width, height = frame_size
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        if width > max_width:
            cv2.resizeWindow(WINDOW_NAME, max_width, int(height * max_width / width))
        cv2.setMouseCallback(WINDOW_NAME, editor.handle_mouse)

    def show(self, frame: np.ndarray) -> bool:
        """Display a frame and process UI events; return False when the user quits."""
        self._frame = frame
        self._render()
        return self._handle_key(cv2.waitKey(1))

    def hold(self) -> bool:
        """Block while playback is paused; return False when the user quits."""
        while self.paused and not self._step:
            self._render()
            if not self._handle_key(cv2.waitKey(30)):
                return False
        self._step = False
        return True

    def close(self) -> None:
        """Destroy the window."""
        cv2.destroyWindow(WINDOW_NAME)
        cv2.waitKey(1)

    def _render(self) -> None:
        """Show the current frame with in-progress manual boxes on top."""
        if self._frame is None:
            return
        pending = self.editor.pending_box
        if not self.paused and pending is None:
            cv2.imshow(WINDOW_NAME, self._frame)
            return
        canvas = self._frame.copy()
        _, thickness = text_style(canvas)
        for box in self.editor.boxes:
            draw_box(canvas, box, COLOR_MANUAL, thickness + 1)
        if pending is not None:
            draw_box(canvas, pending, COLOR_PENDING, thickness)
        cv2.imshow(WINDOW_NAME, canvas)

    def _handle_key(self, key: int) -> bool:
        """Apply a keyboard command; return False when playback should stop."""
        if self._window_closed():
            return False
        key &= 0xFF
        if key in (ord("q"), ord("Q"), KEY_ESC):
            self._closed = True
        elif key == ord(" "):
            self.paused = not self.paused
        elif key in (ord("n"), ord("N")) and self.paused:
            self._step = True
        elif key in (ord("u"), ord("U")):
            self.editor.undo()
        elif key in (ord("c"), ord("C")):
            self.editor.clear()
        return not self._closed

    def _window_closed(self) -> bool:
        """Return True when the user closed the window."""
        try:
            self._closed = self._closed or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            self._closed = True
        return self._closed
