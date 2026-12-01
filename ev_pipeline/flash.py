"""Path B: adaptive flash and blown-out halo analysis of a vehicle crop (CPU, OpenCV).

The roof band (top part of the box) and the grille band are analysed in HSV.
Instead of a fixed brightness threshold, the threshold follows a reference
brightness (either a per-track rolling median passed by the caller or a robust
ROI baseline), so a bright light bar does not inflate its own threshold.
Saturated LED cores (``V >= blown_level``, low ``S``) are recovered from the
hue of their surrounding halo ring, and optional extended mode adds blown-out,
halo and left/right anti-phase features.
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

EXTENDED_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + (
    "blown_share",
    "ring_blue",
    "ring_red",
    "peak_rel",
    "left_signal",
    "right_signal",
)
NUM_EXTENDED_FLASH_FEATURES = len(EXTENDED_FEATURE_NAMES)

# OpenCV hue range is 0..179.
_HUE_BANDS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((95, 135),),  # blue
    ((0, 7), (165, 179)),  # red (wraps around)
    ((8, 24),),  # orange / amber
)
_RING_KERNEL = np.ones((5, 5), dtype=np.uint8)


@dataclass(frozen=True)
class FlashConfig:
    """Parameters of the adaptive flash extractor."""

    roof_fraction: float = 0.32
    grille_band: tuple[float, float] = (0.45, 0.75)
    k: float = 1.6
    min_threshold: float = 120.0
    min_saturation: int = 70
    min_blob_area: int = 2
    min_solidity: float = 0.5
    max_side: int = 160
    blown_level: int = 248
    ring_min_saturation: int = 40


def _band_masks(hue: np.ndarray) -> list[np.ndarray]:
    """Return boolean masks of the blue, red and orange hue bands."""
    return [
        (hue >= 95) & (hue <= 135),
        (hue <= 7) | (hue >= 165),
        (hue >= 8) & (hue <= 24),
    ]


def _filter_compact_blobs(raw: np.ndarray, cfg: FlashConfig) -> np.ndarray:
    """Keep compact bright blobs while rejecting thin specular streaks."""
    if not raw.any():
        return raw
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(raw)
    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < cfg.min_blob_area:
            continue
        if area <= 3:
            keep_lut[idx] = 1
            continue
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        # Since convex_hull_area <= bw * bh, passing box extent guarantees solidity.
        if area >= cfg.min_solidity * (bw * bh):
            keep_lut[idx] = 1
            continue
        x0, y0 = int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP])
        sub = (labels[y0 : y0 + bh, x0 : x0 + bw] == idx).astype(np.uint8)
        contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull_area = cv2.contourArea(cv2.convexHull(contours[0]))
            solidity = area / hull_area if hull_area > 0 else 1.0
            if solidity >= cfg.min_solidity:
                keep_lut[idx] = 1
    return keep_lut[labels]


def _adaptive_roi(
    hsv: np.ndarray,
    cfg: FlashConfig,
    ref_value: float | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Return ``(accepted_mask, blown_band_override, (blown_n, ring_blue, ring_red))``.

    ``blown_band_override`` holds ``1..3`` (1=blue, 2=red, 3=orange) for saturated
    white LED core pixels recovered via their coloured halo ring, or ``0`` otherwise.
    """
    hue, sat, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    base = float(ref_value) if ref_value is not None else min(float(value.mean()), float(np.median(value)) * 1.15)
    threshold = min(max(base * cfg.k, cfg.min_threshold), 250.0)
    raw = ((value >= threshold) & (sat >= cfg.min_saturation)).astype(np.uint8)
    keep = _filter_compact_blobs(raw, cfg)

    blown = (value >= cfg.blown_level) & (sat < cfg.min_saturation)
    override = np.zeros(hue.shape, dtype=np.uint8)
    blown_n, ring_blue, ring_red = 0.0, 0.0, 0.0
    if blown.any():
        blown_u8 = _filter_compact_blobs(blown.astype(np.uint8), cfg)
        if blown_u8.any():
            blown_b = blown_u8.astype(bool)
            blown_n = float(blown_b.sum())
            ring = cv2.dilate(blown_u8, _RING_KERNEL).astype(bool) & ~blown_b
            ring_sat = ring & (sat >= cfg.ring_min_saturation)
            rn = max(1.0, float(ring.sum()))
            bands = _band_masks(hue)
            rb = float((ring_sat & bands[0]).sum()) / rn
            rr = float((ring_sat & bands[1]).sum()) / rn
            ro = float((ring_sat & bands[2]).sum()) / rn
            ring_blue, ring_red = rb, rr
            if rb + rr + ro >= 0.08:
                keep |= blown_u8
                dom = int(np.argmax((rb, rr, ro))) + 1
                override[blown_b] = dom
    return keep, override, (blown_n, ring_blue, ring_red)


class FlashAnalyzer:
    """Extracts the 6-D (or 12-D extended) light feature vector from a vehicle crop."""

    def __init__(self, config: FlashConfig | None = None, extended: bool = False) -> None:
        """Store the extractor configuration."""
        self.config = config or FlashConfig()
        self.extended = extended

    @property
    def num_features(self) -> int:
        """Dimensionality of the feature vector returned by this analyser."""
        return NUM_EXTENDED_FLASH_FEATURES if self.extended else NUM_FLASH_FEATURES

    def _prepare(self, crop: np.ndarray) -> np.ndarray:
        """Downscale large crops so the cost stays constant."""
        h, w = crop.shape[:2]
        side = max(h, w)
        if side > self.config.max_side:
            scale = self.config.max_side / side
            crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return crop

    def analyze_with_level(
        self,
        crop: np.ndarray,
        ref_value: float | None = None,
        extended: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(features, mask, roof_median_value)`` for a BGR crop."""
        cfg = self.config
        ext = self.extended if extended is None else extended
        dim = NUM_EXTENDED_FLASH_FEATURES if ext else NUM_FLASH_FEATURES
        features = np.zeros(dim, dtype=np.float32)
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 4:
            return features, np.zeros((1, 1), dtype=np.uint8), 0.0
        crop = self._prepare(crop)
        h, w = crop.shape[:2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = np.zeros((h, w), dtype=np.uint8)
        override = np.zeros((h, w), dtype=np.uint8)
        roof_end = max(1, int(round(h * cfg.roof_fraction)))
        roof_median = float(np.median(hsv[:roof_end, :, 2]))
        g0, g1 = (int(round(h * f)) for f in cfg.grille_band)
        rois = [(0, roof_end, ref_value), (g0, max(g0 + 1, g1), None)]
        total = 0
        blown_total, rb_acc, rr_acc, ring_rois = 0.0, 0.0, 0.0, 0
        for y0, y1, ref in rois:
            if y1 <= y0:
                continue
            sub_m, sub_ov, (bn, rb, rr) = _adaptive_roi(hsv[y0:y1], cfg, ref_value=ref)
            mask[y0:y1] |= sub_m
            override[y0:y1] = np.maximum(override[y0:y1], sub_ov)
            total += (y1 - y0) * w
            blown_total += bn
            if bn > 0:
                rb_acc += rb
                rr_acc += rr
                ring_rois += 1

        on = mask.astype(bool)
        denom = float(max(total, 1))
        if on.any():
            hue, value = hsv[..., 0], hsv[..., 2].astype(np.float32)
            bands = _band_masks(hue)
            for i, band in enumerate(bands):
                sel = on & ((band & (override == 0)) | (override == (i + 1)))
                count = int(sel.sum())
                if count:
                    features[i] = count / denom
                    features[3 + i] = float(value[sel].mean()) / 255.0
        if ext:
            roof_val = hsv[:roof_end, :, 2].astype(np.float32)
            ref = max(1.0, float(ref_value) if ref_value is not None else roof_median)
            features[6] = blown_total / denom
            features[7] = rb_acc / max(1, ring_rois)
            features[8] = rr_acc / max(1, ring_rois)
            features[9] = min(float(roof_val.max()) / ref, 10.0) / 10.0 if roof_val.size else 0.0
            half = max(1, w // 2)
            roof_on = mask[:roof_end]
            features[10] = float(roof_on[:, :half].mean()) if roof_on.size else 0.0
            features[11] = float(roof_on[:, half:].mean()) if roof_on.size and w > 1 else 0.0
        return features, mask, roof_median

    def analyze(self, crop: np.ndarray, ref_value: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(features, mask)`` for a BGR crop."""
        feats, mask, _ = self.analyze_with_level(crop, ref_value=ref_value)
        return feats, mask

    def __call__(self, crop: np.ndarray, ref_value: float | None = None) -> np.ndarray:
        """Return only the feature vector for a BGR crop."""
        return self.analyze_with_level(crop, ref_value=ref_value)[0]
