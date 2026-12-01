"""Vehicle taxonomy shared by training and inference.

All source datasets use their own class lists. They are mapped here onto the
five vehicle types predicted by the multi-task head.
"""

from __future__ import annotations

VEHICLE_TYPES: tuple[str, ...] = ("police", "fire", "ambulance", "other_service", "civilian")
CIVILIAN = VEHICLE_TYPES.index("civilian")
LIGHT_STATES: tuple[str, ...] = ("inactive", "active")
IGNORE = -100

# Polish class names used in the video manifests and JSONL annotations.
VIDEO_CLASS_MAP: dict[str, int] = {
    "policja": 0,
    "policja_nieoznakowana": 0,
    "straz_pozarna": 1,
    "karetki": 2,
    "ratownictwo_medyczne_inne": 2,
    "straz_graniczna": 3,
    "lawety_i_pomoc_drogowa": 3,
    "pojazdy_robot_drogowych": 3,
    "plugi_i_solarki": 3,
    "pojazdy_rolnicze": 3,
}

# EVdet: ["police force", "emergency medical services", "car", "motorcycle",
#         "fire department", "bus", "rescue vehicle", "truck", "military vehicle"]
EVDET_CLASS_MAP: dict[int, int] = {0: 0, 1: 2, 2: 4, 3: 4, 4: 1, 5: 4, 6: 3, 7: 4, 8: 3}

# BDD100K: ["car", "truck", "bus", "motor", "bike", "train"]; bikes and trains are dropped.
BDD_CLASS_MAP: dict[int, int] = {0: 4, 1: 4, 2: 4, 3: 4}


def is_emergency(vehicle_type: int) -> bool:
    """Return True for every non-civilian vehicle type."""
    return vehicle_type != CIVILIAN
