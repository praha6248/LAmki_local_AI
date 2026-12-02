"""Turn vehicle tracks into labelled windows for the temporal model.

Stage ``extract``: for every tracked video the frames are decoded at about
15 FPS, every track box is cropped and described by the student embedding
(path A) and the photometric flash features (path B, 6-D or 12-D extended with
per-track rolling roof brightness baseline).

Stage ``assemble``: tracks are labelled and cut into windows.

* A track that overlaps a manually annotated box (IoU >= 0.3) gets the vehicle
  type of the annotation. Track fragments that continue it (ByteTrack id
  switches) inherit the label.
* Only blue/red ``emergency_light == "flashing"`` intervals count as positive
  light labels by default; amber ``warning_light`` beacons (tow trucks, roadwork
  and snowploughs) become hard light negatives unless ``--include-warning-lights``
  is passed.
* Optional synthetic CARLA clips (``--carla-root``, ``--carla-tracks``,
  ``--carla-features``; tracks from ``training/extract_tracks.py --carla``) are
  labelled from their per-frame ground truth: a track takes the CARLA actor it
  overlaps most (IoU >= 0.3); an emergency actor gives the vehicle type and,
  per window, the light label (``lights_active`` in >= 75 % of the annotated
  frames -> 1, in none -> 0, otherwise ignored). A light-on window also needs
  calibrated lamp boxes (the units that carry the painted LED glow of the
  generator) in >= 30 % of its frames, otherwise it is ignored: e.g. a fire
  truck seen from the side shows no beacon. CARLA train and valid clips
  go to the ``train`` split only (source ``carla``); CARLA test clips stay out
  for ``training/evaluate_carla.py``, and model selection stays on real valid.
* Further synthetic sets in the CARLA format (e.g. the Blender close-ups with
  pixel-identical lights-on / lights-off twins) can be added with
  ``--synthetic-extra ROOT:TRACKS:FEATURES[:WEIGHT]``; they are labelled and
  split exactly like CARLA and use the same ``carla`` source id.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import zlib
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch

from ev_pipeline.edge import WINDOW
from ev_pipeline.flash import NUM_EXTENDED_FLASH_FEATURES, NUM_FLASH_FEATURES, FlashAnalyzer
from ev_pipeline.flicker import NUM_GRID_FEATURES, flicker_grid
from ev_pipeline.labels import CIVILIAN, IGNORE, VIDEO_CLASS_MAP, WARNING_VIDEO_CLASSES
from ev_pipeline.models.student import StudentNet
from training.common import preprocess_batch
from training.prepare_crops import expand_crop

TARGET_FPS = 15.0
EMBED_DIM_STUDENT = 128
SOURCE_IDS = {"matched": 0, "unmatched": 1, "intersection": 2, "still": 3, "carla": 4, "paired_aug": 5}
CARLA_TYPES = {"policja": 0, "straz_pozarna": 1, "karetki": 2}
CARLA_MIN_LAMP_FRAC = 0.3    # share of window frames with visible (glowing) lamp units for a light-on label
CARLA_MIN_BEACON = 0.2       # share of light-on frames with visible lamp units below which a clip counts as weak


def carla_beacon_visibility(jsonl: Path) -> float | None:
    """Share of the light-on frames of the emergency vehicle (>= 40 px wide) that show calibrated lamp units.

    The generator paints the LED glow exactly on these units (``beacon_boost``),
    so the share says how much of the clip shows a visible beacon. ``None`` if
    the clip has no such frame (e.g. lights off).
    """
    vis = []
    for line in jsonl.read_text().splitlines():
        for o in json.loads(line)["objects"]:
            if o.get("emergency") and o.get("lights_active") and (o["xyxy_norm"][2] - o["xyxy_norm"][0]) * 1280 >= 40:
                vis.append(bool(o.get("lamps")))
    return float(np.mean(vis)) if vis else None


def load_student(path: Path, device: torch.device) -> StudentNet:
    """Load the trained student checkpoint in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = StudentNet(
        ckpt["backbone"],
        teacher_dim=ckpt["teacher_dim"],
        pretrained=False,
        subcenters=int(ckpt.get("subcenters", 1)),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


class FeatureExtractor:
    """Batched embedding + flash feature extraction for crops."""

    def __init__(self, student: StudentNet, device: torch.device, extended_flash: bool = False) -> None:
        """Wrap the student and the flash analyser."""
        self.student = student
        self.device = device
        self.flash = FlashAnalyzer(extended=extended_flash)

    @property
    def out_dim(self) -> int:
        """Total per-frame feature dimensionality."""
        return self.student.embed_dim + self.flash.num_features

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray], track_ids: list[int] | None = None) -> np.ndarray:
        """Return ``(N, embed_dim + flash_dim)`` features for BGR crops."""
        if not crops:
            return np.zeros((0, self.out_dim), dtype=np.float32)
        out = []
        use_amp = self.device.type == "cuda"
        for i in range(0, len(crops), 128):
            batch = torch.from_numpy(preprocess_batch(crops[i : i + 128])).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                emb = self.student(batch)["embedding"].float().cpu().numpy()
            out.append(emb)
        emb = np.concatenate(out)
        if track_ids is None:
            flash = np.stack([self.flash(c) for c in crops])
        else:
            levels: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=20))
            flash_rows = []
            for crop, tid in zip(crops, track_ids):
                hist = levels[tid]
                ref = float(np.median(hist)) if hist else None
                f, _, med = self.flash.analyze_with_level(crop, ref_value=ref)
                if med > 0:
                    hist.append(med)
                flash_rows.append(f)
            flash = np.stack(flash_rows)
        return np.concatenate([emb, flash], axis=1).astype(np.float32)


def extract(args: argparse.Namespace) -> None:
    """Compute per-frame features of every track in every video."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fx = FeatureExtractor(load_student(args.student, device), device, extended_flash=args.extended_flash)
    args.features.mkdir(parents=True, exist_ok=True)
    if args.flicker_grid:
        print(f"flicker grid on: +{NUM_GRID_FEATURES} dims per frame", flush=True)
    for track_file in sorted(args.tracks.glob("*.json")):
        target = args.features / f"{track_file.stem}.npz"
        if target.exists():
            continue
        meta = json.loads(track_file.read_text())
        step = max(1, round(meta["fps"] / TARGET_FPS))
        cap = cv2.VideoCapture(str(args.data / meta["mp4"]))
        ids, frames, boxes, crops, grids = [], [], [], [], []
        prev = None
        for entry in meta["frames"]:
            ok, frame = cap.read()
            if not ok:
                break
            last, prev = prev, frame
            if entry["f"] % step or not entry["objs"]:
                continue
            h, w = frame.shape[:2]
            objs = sorted(entry["objs"], key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
            for obj in objs[: args.max_tracks_per_frame]:
                x1, y1, x2, y2 = obj["box"]
                if min((x2 - x1) * w, (y2 - y1) * h) < 16:
                    continue
                crop = expand_crop(frame, (x1 * w, y1 * h, x2 * w, y2 * h))
                if crop is None:
                    continue
                ids.append(obj["id"])
                frames.append(entry["f"])
                boxes.append(obj["box"])
                crops.append(crop)
                if args.flicker_grid:
                    grids.append(flicker_grid(frame, last, (x1 * w, y1 * h, x2 * w, y2 * h)))
        cap.release()
        feats = fx(crops, track_ids=ids)
        if args.flicker_grid:
            g = np.stack(grids) if grids else np.zeros((0, NUM_GRID_FEATURES), np.float32)
            feats = np.concatenate([feats, g], axis=1)
        np.savez_compressed(
            target,
            ids=np.array(ids, np.int32),
            frames=np.array(frames, np.int32),
            boxes=np.array(boxes, np.float32).reshape(-1, 4),
            feats=feats.astype(np.float16),
            step=step,
        )
        print(f"{track_file.stem}: {len(ids)} crops ({feats.shape[1]} dims)", flush=True)


def iou(a, b) -> float:
    """Intersection over union of two ``xyxy`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_light_intervals(
    data: Path,
    labels: Path = Path("labels/light_state_long.csv"),
    include_warning_lights: bool = False,
) -> tuple[dict, dict]:
    """Return per-clip ``[(start, end, state)]`` intervals and the clip-level light state."""
    with open(data / "wideo/dlugie/manifest.csv", newline="") as fh:
        clip_classes = {r["id"]: r.get("klasa", "") for r in csv.DictReader(fh)}

    intervals: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    for line in (data / "lampa/wideo/dlugie/okna_wideo.jsonl").read_text().splitlines():
        e = json.loads(line)
        is_warn_clip = clip_classes.get(e["clip_id"], e.get("class", "")) in WARNING_VIDEO_CLASSES
        if e["emergency_light"] == "flashing":
            intervals[e["clip_id"]].append((e["start_s"], e["end_s"], 1))
        elif include_warning_lights and e["warning_light"] == "flashing":
            intervals[e["clip_id"]].append((e["start_s"], e["end_s"], 1))
        elif not include_warning_lights and e["warning_light"] == "flashing":
            intervals[e["clip_id"]].append((e["start_s"], e["end_s"], 0))
        elif e["emergency_light"] == "no_flash_visible" and not (include_warning_lights and is_warn_clip and e["warning_light"] == "unknown"):
            intervals[e["clip_id"]].append((e["start_s"], e["end_s"], 0))
    for line in (data / "lampa/wideo/dlugie/sekwencje_migania.jsonl").read_text().splitlines():
        e = json.loads(line)
        if not include_warning_lights and e.get("light_type") == "warning":
            intervals[e["id"]].append((e["start_s"], e["end_s"], 0))
        else:
            intervals[e["id"]].append((e["start_s"], e["end_s"], 1 if e["state"] == "flashing" else 0))

    def _active_val(cid: str, raw: str) -> int | None:
        if raw == "active":
            return 0 if (not include_warning_lights and clip_classes.get(cid) in WARNING_VIDEO_CLASSES) else 1
        if raw in ("inactive", "off"):
            return 0
        return None

    active: dict[str, int] = {}
    with open(data / "wideo/dlugie/manifest.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            v = _active_val(r["id"], r["sygnaly_pojazdu"])
            if v is not None:
                active[r["id"]] = v
    manual_ds = data / "wideo/dlugie/stany_lamp_reczne.csv"
    if manual_ds.exists():
        with open(manual_ds, newline="") as fh:
            for r in csv.DictReader(fh):
                v = _active_val(r["id"], r.get("stan_reczny", ""))
                if v is not None:
                    active.setdefault(r["id"], v)
    if labels.exists():
        with open(labels, newline="") as fh:
            for r in csv.DictReader(fh):
                v = _active_val(r["id"], r.get("label", ""))
                if v is not None:
                    active.setdefault(r["id"], v)
    return intervals, active


def window_light(clip: str, t0: float, t1: float, intervals: dict, active: dict) -> int:
    """Light label of a time span of a clip (1 active, 0 inactive, IGNORE unknown)."""
    best, best_overlap = None, 0.0
    for s, e, state in intervals.get(clip, []):
        overlap = min(t1, e) - max(t0, s)
        if overlap > best_overlap:
            best, best_overlap = state, overlap
    if best is not None and best_overlap >= 0.5 * (t1 - t0):
        return best
    return active.get(clip, IGNORE)


def link_fragments(tracks: dict[int, dict], labelled: dict[int, tuple[int, bool]], max_gap: int) -> dict[int, tuple[int, bool]]:
    """Propagate labels to track fragments that continue a labelled track."""
    changed = True
    while changed:
        changed = False
        for tid, tr in tracks.items():
            if tid in labelled:
                continue
            for lid in list(labelled):
                other = tracks[lid]
                for a, b in ((other, tr), (tr, other)):
                    gap = b["frames"][0] - a["frames"][-1]
                    if 0 <= gap <= max_gap and iou(a["boxes"][-1], b["boxes"][0]) > 0.2:
                        labelled[tid] = labelled[lid]
                        changed = True
                        break
                if tid in labelled:
                    break
    return labelled


def raw_tracks(meta: dict) -> dict[int, dict]:
    """Group the per-frame tracker output of a video into tracks."""
    tracks: dict[int, dict] = {}
    for entry in meta["frames"]:
        for obj in entry["objs"]:
            tr = tracks.setdefault(obj["id"], {"frames": [], "boxes": []})
            tr["frames"].append(entry["f"])
            tr["boxes"].append(obj["box"])
    return tracks


def load_annotations(data: Path) -> dict[str, list[dict]]:
    """Return manual and propagated vehicle boxes of the long clips by clip id."""
    annotations: dict[str, list[dict]] = defaultdict(list)
    for line in (data / "pojazd/wideo/klatki_pojazdow.jsonl").read_text().splitlines():
        e = json.loads(line)
        annotations[e["id"]].append(e)
    return annotations


def label_video(meta: dict, annotations: dict[str, list[dict]]) -> dict[int, tuple[int, bool]]:
    """Assign ``(vehicle_type, is_amber_warning)`` to the tracks of one video."""
    fps, clip = meta["fps"], meta["id"]
    tracks = raw_tracks(meta)
    by_frame = {e["f"]: e["objs"] for e in meta["frames"]}
    votes: dict[int, list[tuple[int, bool]]] = defaultdict(list)
    for ann in annotations.get(clip, []):
        f = int(round(ann["timestamp_s"] * fps))
        cands = [o for df in (0, -1, 1, -2, 2) for o in by_frame.get(f + df, [])]
        for obj in ann["objects"]:
            cls_name = obj["class"]
            vt = VIDEO_CLASS_MAP.get(cls_name)
            if vt is None or not cands:
                continue
            best = max(cands, key=lambda o: iou(o["box"], obj["xyxy_norm"]))
            if iou(best["box"], obj["xyxy_norm"]) >= 0.3:
                votes[best["id"]].append((vt, cls_name in WARNING_VIDEO_CLASSES))
    labelled = {tid: max(set(v), key=v.count) for tid, v in votes.items()}
    return link_fragments(tracks, labelled, max_gap=int(fps))


def label_carla(meta: dict, root: Path) -> dict[int, tuple[int, dict[int, tuple[bool, bool]]]]:
    """Map tracker ids of a CARLA clip to ``(vehicle_type, {frame: (lights_active, lamps_visible)})`` from the ground truth."""
    gt: dict[int, list[dict]] = {}
    for line in (root / meta["frame_annotations"]).read_text().splitlines():
        e = json.loads(line)
        gt[int(round(e["timestamp_s"] * meta["fps"]))] = e["objects"]
    votes: dict[int, list[int]] = defaultdict(list)
    actors: dict[int, dict] = {}
    for entry in meta["frames"]:
        objs = gt.get(entry["f"], [])
        for obj in entry["objs"]:
            best = max(objs, key=lambda o: iou(obj["box"], o["xyxy_norm"]), default=None)
            if best is not None and iou(obj["box"], best["xyxy_norm"]) >= 0.3:
                votes[obj["id"]].append(best["track_id"])
                actors.setdefault(best["track_id"], {})[entry["f"]] = best
    out = {}
    for tid, v in votes.items():
        actor = max(set(v), key=v.count)
        first = next(iter(actors[actor].values()))
        if first.get("emergency") and first["cls"] in CARLA_TYPES:
            out[tid] = (CARLA_TYPES[first["cls"]], {f: (bool(o.get("lights_active")), bool(o.get("lamps"))) for f, o in actors[actor].items()})
        else:
            out[tid] = (CIVILIAN, {})
    return out


def carla_window_light(lights: dict[int, tuple[bool, bool]], f0: int, f1: int) -> int:
    """Light label of frames ``f0..f1`` of a CARLA emergency actor (1, 0 or IGNORE)."""
    states = [lights[f] for f in range(f0, f1 + 1) if f in lights]
    if not states:
        return IGNORE
    frac = sum(a for a, _ in states) / len(states)
    if frac == 0:
        return 0
    if frac >= 0.75 and sum(v for _, v in states) / len(states) >= CARLA_MIN_LAMP_FRAC:
        return 1
    return IGNORE


def pair_key(clip: str, tid: int, last_frame: int) -> int:
    """Stable key of a window of a real track (shared by its ``paired_aug`` versions)."""
    return zlib.crc32(f"{clip}:{int(tid)}:{int(last_frame)}".encode())


def add_paired(args: argparse.Namespace, add) -> None:
    """Add the ``paired_aug`` windows (``training/paired_aug.py``) to the ``train`` split."""
    for feat_file in sorted(args.paired_features.glob("*.npz")):
        meta = json.loads((args.tracks / f"{feat_file.stem}.json").read_text())
        if meta["split"] != "train":
            continue
        z = np.load(feat_file)
        orig = np.load(args.features / feat_file.name)
        step = int(orig["step"])
        for pid in np.unique(z["ids"]):
            tid = int(pid) // 10
            sel = np.where(z["ids"] == pid)[0]
            order = sel[np.argsort(z["frames"][sel])]
            tr = {"frames": z["frames"][order].tolist(), "feats": z["feats"][order].astype(np.float32)}
            origin = int(orig["frames"][orig["ids"] == tid].min())
            light = z["light"][order]
            vt = int(z["type"][order][0])
            for x, m, f0, f1 in windows_for_track(tr, step, args.em_stride, args.min_valid, args.window, origin=origin):
                inside = (np.asarray(tr["frames"]) >= f0) & (np.asarray(tr["frames"]) <= f1)
                yl = int(round(float(light[inside].mean()))) if inside.any() else IGNORE
                add("train", x, m, vt, yl, args.paired_weight, "paired_aug", meta["id"], pair_key(meta["id"], tid, f1))


def add_carla(args: argparse.Namespace, add, root: Path | None = None, tracks: Path | None = None,
              features: Path | None = None, weight: float | None = None) -> None:
    """Add windows of the train / valid clips of a CARLA-format set (default: the CARLA one) to the ``train`` split."""
    root = root or args.carla_root
    tracks = tracks or args.carla_tracks
    features = features or args.carla_features
    weight = args.carla_weight if weight is None else weight
    for feat_file in sorted(features.glob("*.npz")):
        meta = json.loads((tracks / f"{feat_file.stem}.json").read_text())
        if meta["split"] not in ("train", "valid"):
            continue
        z = np.load(feat_file)
        step = int(z["step"])
        labelled = label_carla(meta, root)
        for tid in np.unique(z["ids"]):
            if int(tid) not in labelled:
                continue
            sel = np.where(z["ids"] == tid)[0]
            order = sel[np.argsort(z["frames"][sel])]
            tr = {"frames": z["frames"][order].tolist(), "feats": z["feats"][order].astype(np.float32)}
            vt, lights = labelled[int(tid)]
            stride = args.em_stride if vt != CIVILIAN else args.civ_stride
            for x, m, f0, f1 in windows_for_track(tr, step, stride, args.min_valid, args.window):
                yl = 0 if vt == CIVILIAN else carla_window_light(lights, f0, f1)
                add("train", x, m, vt, yl, weight, "carla", meta["id"])


def windows_for_track(tr: dict, step: int, stride: int, min_valid: int, window: int = WINDOW, origin: int | None = None):
    """Yield ``(features, mask, first_frame, last_frame)`` windows of a track."""
    frames = np.asarray(tr["frames"])
    origin = int(frames[0]) if origin is None else int(origin)
    frames_rel = frames - origin
    if frames_rel.min() < 0:
        raise ValueError("origin after the first frame of the track")
    slots = frames_rel // step
    n = int(slots[-1]) + 1
    if n < min_valid:
        return
    dense = np.zeros((n, tr["feats"].shape[1]), np.float32)
    mask = np.zeros(n, np.float32)
    dense[slots] = tr["feats"]
    mask[slots] = 1.0
    starts = range(0, max(1, n - window + 1), stride)
    for s in starts:
        x = np.zeros((window, dense.shape[1]), np.float32)
        m = np.zeros(window, np.float32)
        seg = dense[s : s + window]
        # Right-aligned like the runtime buffer: the newest frame is always last.
        x[window - len(seg) :] = seg
        m[window - len(seg) :] = mask[s : s + window]
        if m.sum() >= min_valid:
            yield x, m, int(origin + s * step), int(origin + (s + window - 1) * step)


def assemble(args: argparse.Namespace) -> None:
    """Label tracks, cut windows and write one ``.npz`` file per split."""
    rng = random.Random(0)
    intervals, active = load_light_intervals(args.data, include_warning_lights=args.include_warning_lights)
    annotations = load_annotations(args.data)
    out: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    feat_dim: int | None = None

    def add(split, x, m, yt, yl, w, src, clip, pair=-1):
        d = out[split]
        d["pair"].append(pair)
        d["x"].append(x.astype(np.float16))
        d["m"].append(m)
        d["type"].append(yt)
        d["light"].append(yl)
        d["w"].append(w)
        d["src"].append(SOURCE_IDS[src])
        d["clip"].append(clip)

    for feat_file in sorted(args.features.glob("*.npz")):
        meta = json.loads((args.tracks / f"{feat_file.stem}.json").read_text())
        z = np.load(feat_file)
        if feat_dim is None and z["feats"].ndim == 2 and len(z["feats"]):
            feat_dim = int(z["feats"].shape[1])
        step, fps, clip, split = int(z["step"]), meta["fps"], meta["id"], meta["split"]
        intersection = meta["klasa"] == "sygnalizacja_swietlna"
        tracks: dict[int, dict] = {}
        for tid in np.unique(z["ids"]):
            sel = np.where(z["ids"] == tid)[0]
            order = sel[np.argsort(z["frames"][sel])]
            tracks[int(tid)] = {
                "frames": z["frames"][order].tolist(),
                "boxes": z["boxes"][order].tolist(),
                "feats": z["feats"][order].astype(np.float32),
            }
        labelled = {} if intersection else label_video(meta, annotations)
        for tid, tr in tracks.items():
            if intersection:
                src, stride = "intersection", args.civ_stride
            elif tid in labelled:
                src, stride = "matched", args.em_stride
            else:
                src, stride = "unmatched", args.civ_stride
            for x, m, f0, f1 in windows_for_track(tr, step, stride, args.min_valid, args.window):
                if src == "matched":
                    vt, amber_only = labelled[tid]
                    if amber_only and not args.include_warning_lights:
                        yl = 0
                    else:
                        yl = window_light(clip, f0 / fps, (f1 + 1) / fps, intervals, active)
                    add(split, x, m, vt, yl, 1.0, src, clip, pair_key(clip, tid, f1))
                elif src == "unmatched":
                    add(split, x, m, CIVILIAN, 0, args.unmatched_weight, src, clip)
                else:
                    if rng.random() < args.intersection_keep:
                        add(split, x, m, CIVILIAN, 0, 1.0, src, clip)

    if args.carla_features:
        add_carla(args, add)
    for spec in args.synthetic_extra:
        parts = spec.split(":")
        add_carla(args, add, Path(parts[0]), Path(parts[1]), Path(parts[2]), float(parts[3]) if len(parts) > 3 else None)
    if args.paired_features:
        add_paired(args, add)
    if args.stills:
        flash_part = (feat_dim or 0) - EMBED_DIM_STUDENT
        use_grid = args.flicker_grid or flash_part in (NUM_FLASH_FEATURES + NUM_GRID_FEATURES, NUM_EXTENDED_FLASH_FEATURES + NUM_GRID_FEATURES)
        use_ext = args.extended_flash or (flash_part - (NUM_GRID_FEATURES if use_grid else 0)) == NUM_EXTENDED_FLASH_FEATURES
        add_stills(args, add, extended_flash=use_ext, grid=use_grid)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, d in out.items():
        arrays = {k: np.stack(v) if k in ("x", "m") else np.array(v) for k, v in d.items()}
        np.savez(args.out / f"{split}.npz", **arrays)
        src = arrays["src"]
        print(
            split,
            {name: int((src == i).sum()) for name, i in SOURCE_IDS.items()},
            "light+",
            int((arrays["light"] == 1).sum()),
            "light-",
            int((arrays["light"] == 0).sum()),
            "types",
            np.bincount(arrays["type"][arrays["type"] >= 0], minlength=5).tolist(),
        )


def add_stills(args: argparse.Namespace, add, extended_flash: bool = False, grid: bool = False) -> None:
    """Create pseudo-sequences from still crops with per-frame jitter.

    With ``grid`` the flicker grid is measured on the whole jittered crop, with
    the frame itself as "previous frame" (a still has no intra-frame change).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fx = FeatureExtractor(load_student(args.student, device), device, extended_flash=extended_flash)
    rng = random.Random(1)
    with open(args.crops / "crops.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] != "video"]
    rng.shuffle(rows)
    per_split: dict[str, int] = defaultdict(int)
    for row in rows:
        if per_split[row["split"]] >= args.max_stills.get(row["split"], 0):
            continue
        per_split[row["split"]] += 1
        img = cv2.imread(str(args.crops / row["path"]))
        frames = [_jitter(img, rng) for _ in range(args.window)]
        x = fx(frames, track_ids=[0] * args.window)
        if grid:
            g = np.stack([flicker_grid(f, None, (0, 0, f.shape[1], f.shape[0])) for f in frames])
            x = np.concatenate([x, g], axis=1)
        label = int(row["label"])
        light = 0 if label == CIVILIAN or args.still_light_neg else IGNORE
        add(row["split"], x, np.ones(args.window, np.float32), label, light, 0.5, "still", row["path"])


def _jitter(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Small per-frame shift, brightness and noise change of a still crop."""
    h, w = img.shape[:2]
    dx, dy = rng.randint(-max(1, w // 30), max(1, w // 30)), rng.randint(-max(1, h // 30), max(1, h // 30))
    mat = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    out = out * rng.uniform(0.9, 1.1) + np.random.normal(0, 2.0, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    """Parse arguments and run the requested stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "assemble"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--crops", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-tracks-per-frame", type=int, default=12)
    parser.add_argument("--em-stride", type=int, default=2)
    parser.add_argument("--civ-stride", type=int, default=8)
    parser.add_argument("--min-valid", type=int, default=6)
    parser.add_argument("--unmatched-weight", type=float, default=0.3)
    parser.add_argument("--intersection-keep", type=float, default=0.5)
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--window", type=int, default=WINDOW, help="samples per window (at about 15 FPS)")
    parser.add_argument("--still-light-neg", action="store_true", help="label emergency stills as lights not flashing")
    parser.add_argument("--extended-flash", action="store_true", help="extract 12-D flash features (blown halo + L/R halves)")
    parser.add_argument("--flicker-grid", action="store_true",
                        help="append the threshold-free 2x8 flicker grid of the frame and the previous frame (+96 dims)")
    parser.add_argument("--include-warning-lights", action="store_true", help="treat amber warning lights as positive")
    parser.add_argument("--carla-root", type=Path, help="CARLA dataset root (per-frame ground truth)")
    parser.add_argument("--carla-tracks", type=Path, help="track files of training/extract_tracks.py --carla")
    parser.add_argument("--carla-features", type=Path, help="features of the CARLA tracks (stage extract)")
    parser.add_argument("--carla-weight", type=float, default=1.0, help="sample weight of CARLA windows")
    parser.add_argument("--synthetic-extra", nargs="+", default=[], metavar="ROOT:TRACKS:FEATURES[:WEIGHT]",
                        help="more CARLA-format sets (e.g. Blender twins) added like CARLA to train")
    parser.add_argument("--paired-features", type=Path, help="output of training/paired_aug.py (train split only)")
    parser.add_argument("--paired-weight", type=float, default=1.0, help="sample weight of paired_aug windows")
    args = parser.parse_args()
    args.max_stills = {"train": 6000, "valid": 1500, "test": 1500}
    if args.stage == "extract":
        extract(args)
    else:
        assemble(args)


if __name__ == "__main__":
    main()
