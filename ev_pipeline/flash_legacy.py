"""Legacy 6-D flash features (``thd = mean(V) * k``) that ``temporal_tcn_lab`` was trained on.

The photometry in :mod:`ev_pipeline.flash` (rolling roof baseline, blown-out
halo recovery) produces a different feature distribution, which the 6-D
``tcn_lab`` model was never trained on: on the test clips its light alarm
dropped from 80 % to 0 % of the frames on ev_048, ev_087 and ev_111. The 6-D
model therefore keeps these features; the new photometry is used only by
models trained on the extended 12-D features.

Original description:
Path B: adaptive flash analysis of a vehicle crop (CPU, OpenCV).

The roof band (top part of the box) and the grille band are analysed in HSV.
Instead of a fixed brightness threshold the threshold follows the mean
brightness of the region (``thd = mean(V) * k``), which keeps the detector
usable by day, at night and in tunnels. Bright blobs are filtered by their
convex-hull solidity so that diffuse reflections are rejected, and the
remaining pixels are split into blue, red and orange hue bands.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "blue_share",
    "red_share",
    "orange_share",
    "blue_brightness",
    "red_brightness",
    "orange_brightness",
)
NUM_FLASH_FEATURES = len(FEATURE_NAMES)

# OpenCV hue range is 0..179.
_HUE_BANDS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((95, 135),),  # blue
    ((0, 7), (165, 179)),  # red (wraps around)
    ((8, 24),),  # orange / amber
)


@dataclass(frozen=True)
class FlashConfig:
    """Parameters of the adaptive flash extractor."""

    roof_fraction: float = 0.30
    grille_band: tuple[float, float] = (0.45, 0.75)
    k: float = 1.6
    min_threshold: float = 120.0
    min_saturation: int = 70
    min_blob_area: int = 2
    min_solidity: float = 0.5
    max_side: int = 160


def _band_masks(hue: np.ndarray) -> list[np.ndarray]:
    """Return boolean masks of the blue, red and orange hue bands."""
    masks = []
    for ranges in _HUE_BANDS:
        mask = np.zeros(hue.shape, dtype=bool)
        for lo, hi in ranges:
            mask |= (hue >= lo) & (hue <= hi)
        masks.append(mask)
    return masks


def _adaptive_mask(hsv: np.ndarray, cfg: FlashConfig) -> np.ndarray:
    """Return the mask of compact bright and saturated blobs inside one ROI."""
    value = hsv[..., 2]
    threshold = max(float(value.mean()) * cfg.k, cfg.min_threshold)
    raw = ((value >= min(threshold, 250.0)) & (hsv[..., 1] >= cfg.min_saturation)).astype(np.uint8)
    if not raw.any():
        return raw
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = np.zeros_like(raw)
    for contour in contours:
        area = cv2.contourArea(contour)
        pixels = len(contour)
        if pixels < 3:
            # Contours of 1-2 pixels have zero area; distant beacons look like that.
            if cfg.min_blob_area <= 2:
                cv2.drawContours(keep, [contour], -1, 1, thickness=cv2.FILLED)
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area > 0 else 1.0
        if max(area, pixels) >= cfg.min_blob_area and solidity >= cfg.min_solidity:
            cv2.drawContours(keep, [contour], -1, 1, thickness=cv2.FILLED)
    return keep & raw


class LegacyFlashAnalyzer:
    """Extracts the 6-dimensional light feature vector from a vehicle crop."""

    def __init__(self, config: FlashConfig | None = None) -> None:
        """Store the extractor configuration."""
        self.config = config or FlashConfig()

    def _prepare(self, crop: np.ndarray) -> np.ndarray:
        """Downscale large crops so the cost stays constant."""
        h, w = crop.shape[:2]
        side = max(h, w)
        if side > self.config.max_side:
            scale = self.config.max_side / side
            crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return crop

    def analyze(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(features, mask)`` for a BGR crop.

        ``features`` holds the share of ROI pixels and the mean brightness of
        the blue, red and orange flash pixels. ``mask`` is a ``uint8`` map of
        the accepted flash pixels at the (possibly downscaled) crop size; it
        supervises the spatial attention of the embedding network.
        """
        cfg = self.config
        features = np.zeros(NUM_FLASH_FEATURES, dtype=np.float32)
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 4:
            return features, np.zeros((1, 1), dtype=np.uint8)
        crop = self._prepare(crop)
        h = crop.shape[0]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        roof_end = max(1, int(round(h * cfg.roof_fraction)))
        g0, g1 = (int(round(h * f)) for f in cfg.grille_band)
        rois = [(0, roof_end), (g0, max(g0 + 1, g1))]
        total = 0
        for y0, y1 in rois:
            mask[y0:y1] |= _adaptive_mask(hsv[y0:y1], cfg)
            total += (y1 - y0) * crop.shape[1]
        on = mask.astype(bool)
        if on.any():
            hue, value = hsv[..., 0], hsv[..., 2].astype(np.float32)
            for i, band in enumerate(_band_masks(hue)):
                sel = on & band
                count = int(sel.sum())
                if count:
                    features[i] = count / max(total, 1)
                    features[3 + i] = float(value[sel].mean()) / 255.0
        return features, mask

    def __call__(self, crop: np.ndarray) -> np.ndarray:
        """Return only the feature vector for a BGR crop."""
        return self.analyze(crop)[0]
