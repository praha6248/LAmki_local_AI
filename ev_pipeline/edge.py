"""Constants of the edge (OpenVINO) runtime shared with the training code."""

from __future__ import annotations

# COCO class ids of car, motorcycle, bus and truck.
COCO_VEHICLE_CLASSES: tuple[int, ...] = (2, 3, 5, 7)
WINDOW = 16
# Size of the student embedding. Kept here so the runtime does not import
# the PyTorch model definition (models/student.py) just for this number.
EMBED_DIM = 128
