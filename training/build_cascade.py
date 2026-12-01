"""Variant B data: per-frame photometry and sparse DINOv2-S appearance per track.

Every frame of every tracked video is processed (full frame rate, because the
45-frame T3 window measures flash frequency). Per track the stateful
photometric extractor produces 10 features and the left/right signal shares.
Every ``--app-every`` frames the frozen DINOv2-S CLS embedding of the vehicle
crop is stored as the appearance descriptor.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

from ev_pipeline.cascade import TrackPhotometry, roof_roi
from training.common import preprocess_batch
from training.prepare_crops import expand_crop

DINO_SIZE = 224


class Dino:
    """Frozen DINOv2-S feature extractor (CLS token)."""

    def __init__(self, name: str, device: torch.device) -> None:
        """Load the pretrained model."""
        self.model = timm.create_model(name, pretrained=True, num_classes=0, img_size=DINO_SIZE).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalised CLS embeddings for BGR crops."""
        if not crops:
            return np.zeros((0, self.model.num_features), np.float32)
        out = []
        for i in range(0, len(crops), 64):
            x = torch.from_numpy(preprocess_batch(crops[i : i + 64], DINO_SIZE)).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(F.normalize(self.model(x).float(), dim=1).cpu().numpy())
        return np.concatenate(out)


def main() -> None:
    """Parse arguments and extract variant-B features for all tracked videos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dino", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--app-every", type=int, default=10)
    parser.add_argument("--max-tracks-per-frame", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dino = Dino(args.dino, torch.device("cuda"))
    for track_file in sorted(args.tracks.glob("*.json")):
        target = args.out / f"{track_file.stem}.npz"
        if target.exists():
            continue
        meta = json.loads(track_file.read_text())
        cap = cv2.VideoCapture(str(args.data / meta["mp4"]))
        states: dict[int, TrackPhotometry] = defaultdict(TrackPhotometry)
        seen: dict[int, int] = defaultdict(int)
        ids, frames, photo, lr = [], [], [], []
        app_ids, app_frames, app_crops = [], [], []
        for entry in meta["frames"]:
            ok, frame = cap.read()
            if not ok:
                break
            if not entry["objs"]:
                continue
            h, w = frame.shape[:2]
            objs = sorted(entry["objs"], key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
            for obj in objs[: args.max_tracks_per_frame]:
                x1, y1, x2, y2 = obj["box"]
                box = (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
                if min(box[2] - box[0], box[3] - box[1]) < 16:
                    continue
                roi = roof_roi(frame, box, states[obj["id"]].cfg)
                if roi is None:
                    continue
                feats, _, side = states[obj["id"]](roi)
                ids.append(obj["id"])
                frames.append(entry["f"])
                photo.append(feats)
                lr.append(side)
                if seen[obj["id"]] % args.app_every == 0:
                    crop = expand_crop(frame, box)
                    if crop is not None:
                        app_ids.append(obj["id"])
                        app_frames.append(entry["f"])
                        app_crops.append(crop)
                seen[obj["id"]] += 1
        cap.release()
        emb = dino(app_crops)
        np.savez_compressed(
            target,
            ids=np.array(ids, np.int32),
            frames=np.array(frames, np.int32),
            photo=np.array(photo, np.float32).reshape(-1, 10),
            lr=np.array(lr, np.float32).reshape(-1, 2),
            app_ids=np.array(app_ids, np.int32),
            app_frames=np.array(app_frames, np.int32),
            app=emb.astype(np.float16),
        )
        print(f"{track_file.stem}: {len(ids)} rows, {len(app_ids)} appearance", flush=True)


if __name__ == "__main__":
    main()
