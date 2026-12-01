"""Flash patterns of emergency-vehicle beacons, warning beacons and indicators.

Pure Python + NumPy (no ``bpy``), shared by the Blender compositor
(``sim/blender/compose.py``) and the Omniverse Replicator script
(``sim/omniverse/replicator_beacons.py``).

A vehicle carries four lamp *groups*:

* ``g0`` - left half of the roof light bar (plus left rear upper corner lamp),
* ``g1`` - right half of the roof light bar (plus right rear upper corner lamp),
* ``g2`` - left low lamps (grille / front corner; also the left turn indicator),
* ``g3`` - right low lamps (grille / front corner; also the right turn indicator).

A :class:`Pattern` maps a time ``t`` (seconds) to a per-group drive level in
``[0, 1]`` and gives each group an RGB colour. Real LED beacons are
pulse-width modulated (PWM, a few hundred Hz); :func:`sample_exposure` samples
the drive level through the PWM carrier and integrates it over the exposure
window of a pixel row, so a global shutter (one window per frame) and a rolling
shutter (one window per row, shifted by ``readout * row / height``) come from
the same function.

Label semantics follow the CARLA clips: ``lights_active`` is the state of the
emergency signal (blue / red beacons), not the instantaneous on/off phase.
Amber warning beacons, hazards and turn indicators are ``lights_active =
False`` with ``warning_light = True`` for the amber beacon.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GROUPS = ("g0", "g1", "g2", "g3")

# Linear-RGB emitter colours (relative; multiplied by the per-clip gain).
COLOURS: dict[str, tuple[float, float, float]] = {
    "blue": (0.02, 0.16, 1.0),
    "red": (1.0, 0.03, 0.01),
    "amber": (1.0, 0.38, 0.02),
    "white": (1.0, 0.95, 0.85),
}


def _square(t: np.ndarray, freq: float, duty: float, phase: float = 0.0) -> np.ndarray:
    """Square wave in ``{0, 1}`` with the given frequency, duty cycle and phase (cycles)."""
    return ((t * freq + phase) % 1.0 < duty).astype(np.float64)


def _burst(t: np.ndarray, period: float, n: int, on: float, off: float, offset: float = 0.0) -> np.ndarray:
    """``n`` short flashes (``on`` s each, ``off`` s apart) at the start of every ``period``."""
    local = (t - offset) % period
    out = np.zeros_like(t, dtype=np.float64)
    for k in range(n):
        start = k * (on + off)
        out = np.maximum(out, ((local >= start) & (local < start + on)).astype(np.float64))
    return out


def _rotating(t: np.ndarray, freq: float, phase: float = 0.0, sharpness: float = 6.0) -> np.ndarray:
    """Rotating-mirror beacon emulation: a sharp cosine lobe per revolution."""
    return np.clip(np.cos(2 * np.pi * (t * freq + phase)), 0, None) ** sharpness


@dataclass
class Pattern:
    """A flash pattern: per-group drive function, colours and label semantics."""

    name: str
    emergency: bool
    colours: dict[str, str]
    params: dict = field(default_factory=dict)
    warning_light: bool = False

    def drive(self, t: np.ndarray | float) -> dict[str, np.ndarray]:
        """Drive level in ``[0, 1]`` of every group at times ``t`` (before PWM)."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        p = self.params
        zero = np.zeros_like(t)
        f = p.get("freq", 2.0)
        ph = p.get("phase", 0.0)
        tt = t + ph / max(f, 1e-6)
        if self.name in ("off",):
            return {g: zero for g in GROUPS}
        if self.name == "pl_blue_alternate":
            # Left / right halves alternate; each half fires a triple burst.
            period = 1.0 / f
            on, off = p.get("on", 0.045), p.get("off", 0.04)
            a = _burst(tt, period, 3, on, off)
            b = _burst(tt, period, 3, on, off, offset=period / 2)
            c = _burst(tt, period / 2, 2, on * 0.8, off, offset=period / 4)
            return {"g0": a, "g1": b, "g2": c * _square(tt, f, 0.5), "g3": c * (1 - _square(tt, f, 0.5))}
        if self.name == "uk_blue_double":
            period = 1.0 / f
            a = _burst(tt, period, 2, 0.06, 0.06)
            b = _burst(tt, period, 2, 0.06, 0.06, offset=period / 2)
            return {"g0": a, "g1": b, "g2": b, "g3": a}
        if self.name == "de_blue_rotating":
            a = _rotating(tt, f)
            b = _rotating(tt, f, phase=0.5)
            return {"g0": a, "g1": b, "g2": _square(tt, 2 * f, 0.25), "g3": _square(tt, 2 * f, 0.25, 0.5)}
        if self.name == "us_red_blue_quad":
            period = 1.0 / f
            a = _burst(tt, period, 4, 0.035, 0.03)
            b = _burst(tt, period, 4, 0.035, 0.03, offset=period / 2)
            wig = _square(tt, 2.0, 0.5)
            return {"g0": a, "g1": b, "g2": wig, "g3": 1 - wig}
        if self.name == "fr_blue_slow":
            return {"g0": _square(tt, f, 0.5), "g1": _square(tt, f, 0.5, 0.5), "g2": zero, "g3": zero}
        if self.name == "steady_all":
            # Steady-burn beacon (e.g. a parked unit with "cruise" lights); still emergency-coloured.
            one = np.ones_like(t)
            return {"g0": one, "g1": one, "g2": zero, "g3": zero}
        if self.name == "amber_warning":
            a = _rotating(tt, f)
            b = _rotating(tt, f, phase=0.5)
            return {"g0": a, "g1": b, "g2": zero, "g3": zero}
        if self.name == "hazards":
            s = _square(tt, f, 0.5)
            return {"g0": zero, "g1": zero, "g2": s, "g3": s}
        if self.name == "turn_left":
            return {"g0": zero, "g1": zero, "g2": _square(tt, f, 0.5), "g3": zero}
        if self.name == "turn_right":
            return {"g0": zero, "g1": zero, "g2": zero, "g3": _square(tt, f, 0.5)}
        raise ValueError(f"unknown pattern {self.name}")


EMERGENCY_PATTERNS = ("pl_blue_alternate", "uk_blue_double", "de_blue_rotating", "us_red_blue_quad", "fr_blue_slow")
NEGATIVE_PATTERNS = ("off", "amber_warning", "hazards", "turn_left", "turn_right")


def make_pattern(name: str, rng: np.random.Generator) -> Pattern:
    """Build a pattern with randomised frequency / phase / colours."""
    blue = {g: "blue" for g in GROUPS}
    amber = {g: "amber" for g in GROUPS}
    if name == "pl_blue_alternate":
        return Pattern(name, True, blue, {"freq": rng.uniform(1.2, 2.2), "phase": rng.uniform(0, 1)})
    if name == "uk_blue_double":
        return Pattern(name, True, blue, {"freq": rng.uniform(1.4, 2.4), "phase": rng.uniform(0, 1)})
    if name == "de_blue_rotating":
        return Pattern(name, True, blue, {"freq": rng.uniform(1.8, 3.2), "phase": rng.uniform(0, 1)})
    if name == "us_red_blue_quad":
        return Pattern(name, True, {"g0": "red", "g1": "blue", "g2": "white", "g3": "red"},
                       {"freq": rng.uniform(1.0, 1.8), "phase": rng.uniform(0, 1)})
    if name == "fr_blue_slow":
        return Pattern(name, True, blue, {"freq": rng.uniform(0.8, 1.3), "phase": rng.uniform(0, 1)})
    if name == "amber_warning":
        return Pattern(name, False, amber, {"freq": rng.uniform(1.2, 2.5), "phase": rng.uniform(0, 1)}, warning_light=True)
    if name in ("hazards", "turn_left", "turn_right"):
        return Pattern(name, False, amber, {"freq": rng.uniform(1.3, 1.8), "phase": rng.uniform(0, 1)})
    if name == "off":
        return Pattern(name, False, blue)
    raise ValueError(name)


@dataclass
class Camera:
    """Sensor timing: exposure, rolling-shutter readout and the LED PWM carrier."""

    exposure_s: float = 1 / 250
    readout_s: float = 0.0          # 0 -> global shutter
    pwm_hz: float = 400.0
    pwm_duty: float = 0.5
    pwm_phase: float = 0.0
    samples: int = 24               # integration samples per exposure window


def sample_exposure(pattern: Pattern, cam: Camera, t_frame: float, rows: int) -> dict[str, np.ndarray]:
    """Mean drive of every group over the exposure window of each of ``rows`` row bands.

    Returns ``{group: (rows,)}``; with a global shutter all rows are equal.
    The PWM carrier multiplies the pattern drive (an LED is either fully on or
    off within a PWM period).
    """
    row_t0 = t_frame + (np.arange(rows) + 0.5) / rows * cam.readout_s
    offs = (np.arange(cam.samples) + 0.5) / cam.samples * cam.exposure_s
    t = row_t0[:, None] + offs[None, :]
    pwm = _square(t, cam.pwm_hz, cam.pwm_duty, cam.pwm_phase) if cam.pwm_hz > 0 else np.ones_like(t)
    flat = t.ravel()
    drv = pattern.drive(flat)
    return {g: (drv[g].reshape(t.shape) * pwm).mean(axis=1) for g in GROUPS}
