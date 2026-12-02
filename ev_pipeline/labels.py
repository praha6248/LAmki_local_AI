"""Vehicle taxonomy shared by training and inference.

All source datasets use their own class lists. They are mapped here onto the
five vehicle types predicted by the multi-task head, while keeping amber-only
warning vehicles distinguishable from blue/red emergency services during dataset
assembly.
"""

from __future__ import annotations

VEHICLE_TYPES: tuple[str, ...] = ("police", "fire", "ambulance", "other_service", "civilian")
OTHER_SERVICE = VEHICLE_TYPES.index("other_service")
CIVILIAN = VEHICLE_TYPES.index("civilian")
LIGHT_STATES: tuple[str, ...] = ("inactive", "active")
IGNORE = -100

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

WARNING_VIDEO_CLASSES: frozenset[str] = frozenset(
    {
        "lawety_i_pomoc_drogowa",
        "pojazdy_robot_drogowych",
        "plugi_i_solarki",
        "pojazdy_rolnicze",
    }
)

EVDET_CLASS_MAP: dict[int, int] = {0: 0, 1: 2, 2: 4, 3: 4, 4: 1, 5: 4, 6: 3, 7: 4, 8: 3}

BDD_CLASS_MAP: dict[int, int] = {0: 4, 1: 4, 2: 4, 3: 4}


def is_emergency(vehicle_type: int, include_other_service: bool = True) -> bool:
    """Return True for priority emergency vehicle types."""
    if vehicle_type == CIVILIAN:
        return False
    if not include_other_service and vehicle_type == OTHER_SERVICE:
        return False
    return True
