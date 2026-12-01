"""Shared helpers of the training scripts (preprocessing, augmentation, metrics)."""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch

from ev_pipeline.models.student import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32) * 255.0
_STD = np.array(IMAGENET_STD, dtype=np.float32) * 255.0


def letterbox(image: np.ndarray, size: int = INPUT_SIZE, value: int = 114) -> tuple[np.ndarray, tuple[float, int, int]]:
    """Resize keeping the aspect ratio and pad to a square ``size`` x ``size`` image.

    Returns the padded image and ``(scale, pad_x, pad_y)``.
    """
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    out = np.full((size, size) + image.shape[2:], value, dtype=image.dtype)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py : py + nh, px : px + nw] = resized
    return out, (scale, px, py)


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """Convert a BGR uint8 image to a normalised RGB CHW float tensor."""
    rgb = image_bgr[..., ::-1].astype(np.float32)
    return torch.from_numpy(((rgb - _MEAN) / _STD).transpose(2, 0, 1).copy())


def preprocess_batch(crops: list[np.ndarray], size: int = INPUT_SIZE) -> np.ndarray:
    """Letterbox and normalise BGR crops into an ``NCHW`` float32 array."""
    out = np.empty((len(crops), 3, size, size), dtype=np.float32)
    for i, crop in enumerate(crops):
        img, _ = letterbox(crop, size)
        out[i] = ((img[..., ::-1].astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1)
    return out


def robust_augment(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Photometric degradations (night, noise, blur, rain, compression).

    Hue is deliberately never changed: the colour of the beacons carries the
    vehicle type and light state.
    """
    img = image
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.3:
        # Random crop jitter that keeps most of the vehicle.
        h, w = img.shape[:2]
        dx, dy = int(w * rng.uniform(0, 0.12)), int(h * rng.uniform(0, 0.12))
        x0, y0 = rng.randint(0, dx), rng.randint(0, dy)
        img = img[y0 : h - (dy - y0), x0 : w - (dx - x0)]
    f = img.astype(np.float32)
    if rng.random() < 0.8:
        alpha = rng.uniform(0.6, 1.4)
        beta = rng.uniform(-30, 30)
        f = f * alpha + beta
    if rng.random() < 0.25:
        # Night: gamma darkening keeps bright lamps bright.
        gamma = rng.uniform(1.5, 2.5)
        f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** gamma
    if rng.random() < 0.3:
        f = f + np.random.normal(0, rng.uniform(3, 15), f.shape)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        img = _rain(img, rng)
    if rng.random() < 0.2:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.15:
        # Downscale-upscale imitates distant, low-resolution vehicles.
        h, w = img.shape[:2]
        s = rng.uniform(0.3, 0.7)
        small = cv2.resize(img, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        quality = rng.randint(20, 80)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def _rain(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Overlay thin bright slanted streaks."""
    h, w = img.shape[:2]
    layer = np.zeros((h, w), dtype=np.uint8)
    for _ in range(max(1, (h * w) // 400)):
        x, y = rng.randrange(w), rng.randrange(h)
        length = rng.randint(3, max(4, h // 6))
        cv2.line(layer, (x, y), (x + length // 4, y + length), 200, 1)
    layer = cv2.blur(layer, (3, 3))
    return cv2.addWeighted(img, 1.0, cv2.cvtColor(layer, cv2.COLOR_GRAY2BGR), 0.35, 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> tuple[float, list[float]]:
    """Return the macro F1 score and per-class F1 scores."""
    scores = []
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        scores.append(float(2 * tp / denom) if denom else float("nan"))
    valid = [s for s in scores if not np.isnan(s)]
    return (float(np.mean(valid)) if valid else 0.0), scores


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return precision, recall, F1 and accuracy of a binary prediction."""
    tp = float(np.sum(y_pred & y_true))
    fp = float(np.sum(y_pred & ~y_true))
    fn = float(np.sum(~y_pred & y_true))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": float(np.mean(y_pred == y_true)), "support": int(y_true.sum())}
