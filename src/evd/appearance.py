"""Vehicle type: civilian / police / fire_truck / ambulance.

Backends (config.type_backend="auto" picks the first available):
- dinov2: frozen DINOv2-small (OpenVINO) + trained classifier (models/type_classifier.pkl)
- clip:   CLIP ViT-B/32 zero-shot (OpenVINO), no training needed
- none:   no classifier, the decision uses the lights only (stricter rule)

Predictions per track are averaged with weights = crop height x recency, so close-up,
recent views dominate early far-away guesses.
"""
import pickle
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from . import devices
from .config import Config

CLASSES = ("civilian", "police", "fire_truck", "ambulance")

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class FullProba:
    """sklearn classifier wrapper that always returns 4 probability columns (missing classes = 0)."""

    def __init__(self, clf, n):
        self.clf, self.n = clf, n

    def predict_proba(self, X):
        p = np.zeros((len(X), self.n), np.float32)
        p[:, self.clf.classes_] = self.clf.predict_proba(X)
        return p


def preprocess(crop_bgr: np.ndarray, mean, std, size=224) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return x.transpose(2, 0, 1)[None]


def crop(frame: np.ndarray, box, pad=0.05) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return frame[y1:y2, x1:x2]


class TypeClassifier:
    def __init__(self, cfg: Config, root: Path):
        self.cfg = cfg
        self.history = defaultdict(lambda: deque(maxlen=cfg.type_history))
        self.last_run = {}
        self.backend = "none"
        want = cfg.type_backend
        dino, clf = root / cfg.dinov2_model, root / cfg.classifier_path
        clip, txt = root / cfg.clip_model, root / cfg.clip_text
        dev = devices.pick(cfg.appearance_device)

        if want in ("auto", "dinov2") and dino.exists() and clf.exists():
            self.model = devices.core().compile_model(str(dino), dev)
            with open(clf, "rb") as f:
                obj = pickle.load(f)
            self.clf, clf_classes = obj["clf"], list(obj["classes"])
            self.order = [clf_classes.index(c) for c in CLASSES]
            self.backend = "dinov2"
        elif want in ("auto", "clip") and clip.exists() and txt.exists():
            self.model = devices.core().compile_model(str(clip), dev)
            d = np.load(txt, allow_pickle=True)
            self.text = d["embeds"]                 # (P, D), L2-normalised
            self.prompt_cls = d["classes"]          # (P,) class index into CLASSES
            self.backend = "clip"
        print(f"[appearance] backend = {self.backend} ({dev if self.backend != 'none' else '-'})")

    def _probs(self, img: np.ndarray) -> np.ndarray:
        if self.backend == "dinov2":
            emb = self.model(preprocess(img, IMNET_MEAN, IMNET_STD))[0][0]
            p = self.clf.predict_proba(emb[None])[0]
            return p[self.order]
        # CLIP zero-shot
        emb = self.model(preprocess(img, CLIP_MEAN, CLIP_STD))[0][0]
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        logits = 100.0 * self.text @ emb
        e = np.exp(logits - logits.max())
        p_prompt = e / e.sum()
        p = np.zeros(len(CLASSES), np.float32)
        np.add.at(p, self.prompt_cls, p_prompt)
        return p

    def maybe_update(self, frame, track, frame_id: int, is_candidate: bool) -> None:
        if self.backend == "none" or not is_candidate:
            return
        tid = track.track_id
        if frame_id - self.last_run.get(tid, -10**9) < self.cfg.type_every_n:
            return
        img = crop(frame, track.box)
        if img is None:
            return
        self.last_run[tid] = frame_id
        self.history[tid].append((self._probs(img), float(track.box[3] - track.box[1])))

    def probs(self, tid: int) -> np.ndarray | None:
        """Weighted mean of the stored predictions: weight = crop height x recency^age."""
        h = self.history.get(tid)
        if not h:
            return None
        n = len(h)
        w = np.array([size * self.cfg.type_recency ** (n - 1 - i) for i, (_, size) in enumerate(h)])
        p = np.stack([pr for pr, _ in h])
        return (w[:, None] * p).sum(0) / max(w.sum(), 1e-9)

    def get(self, tid: int) -> tuple[str | None, float]:
        p = self.probs(tid)
        if p is None:
            return None, 0.0
        i = int(np.argmax(p))
        return CLASSES[i], float(p[i])

    def reset(self) -> None:
        self.history.clear()
        self.last_run.clear()

    def forget(self, alive: set[int]) -> None:
        for tid in list(self.history):
            if tid not in alive:
                self.history.pop(tid, None)
                self.last_run.pop(tid, None)
