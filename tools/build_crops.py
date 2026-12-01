"""Vehicle crops from YOLO-format datasets -> data/crops/<class>/*.jpg (training data for the type classifier).

    uv run python tools/build_crops.py --src ../dataset_ujednolicony/pojazd/evdet ../dataset_ujednolicony/pojazd/bdd100k
Each dataset needs data.yaml (names) and */images + */labels folders. Class names are mapped by keywords
(map_class); unmatched classes are skipped. Only the train split is used by default.
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "data" / "crops"
MIN_SIDE = 32


def map_class(name: str) -> str | None:
    n = name.lower().replace("_", "-").strip()
    if any(k in n for k in ("non", "normal", "civil", "not-emergency")):
        return "civilian"
    if any(k in n for k in ("police", "cop", "patrol")):
        return "police"
    if "fire" in n:
        return "fire_truck"
    if "ambul" in n or "medical" in n or n == "ems":
        return "ambulance"
    if n in ("car", "cars", "vehicle", "vehicles", "truck", "bus", "van", "taxi", "motorcycle", "motor"):
        return "civilian"
    return None  # e.g. "siren", "rescue vehicle", "military vehicle": skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=None, help="dataset folders (with data.yaml)")
    ap.add_argument("--splits", nargs="*", default=["train"])
    ap.add_argument("--max-per-class", type=int, default=3000)
    a = ap.parse_args()

    if a.src:
        sources = [Path(s) for s in a.src]
    else:
        base = ROOT / "data" / "roboflow"
        if not base.exists():
            sys.exit(f"{base} not found. Pass --src or unpack datasets into data/roboflow/<name>/")
        sources = sorted(p for p in base.iterdir() if p.is_dir())

    counts: dict[str, int] = {}
    random.seed(0)
    for ds in sources:
        cfg_file = ds / "data.yaml"
        if not cfg_file.exists():
            print(f"[skip] {ds}: no data.yaml")
            continue
        names = yaml.safe_load(cfg_file.read_text())["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        mapping = {i: map_class(n) for i, n in enumerate(names)}
        print(f"[{ds.name}] " + ", ".join(f"{n}->{mapping[i]}" for i, n in enumerate(names)))

        labels = []
        for sp in a.splits:
            labels += list((ds / sp / "labels").glob("*.txt"))
        random.shuffle(labels)
        for lbl in labels:
            img_dir = lbl.parent.parent / "images"
            img_path = next((img_dir / (lbl.stem + e) for e in (".jpg", ".jpeg", ".png")
                             if (img_dir / (lbl.stem + e)).exists()), None)
            if img_path is None:
                continue
            rows = []
            for k, line in enumerate(lbl.read_text().splitlines()):
                p = line.split()
                if len(p) == 5 and mapping.get(int(p[0])) and counts.get(mapping[int(p[0])], 0) < a.max_per_class:
                    rows.append((k, mapping[int(p[0])], *map(float, p[1:])))
            if not rows:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            H, W = img.shape[:2]
            for k, cls, cx, cy, bw, bh in rows:
                if counts.get(cls, 0) >= a.max_per_class:
                    continue
                x1, y1 = int((cx - bw / 2 * 1.05) * W), int((cy - bh / 2 * 1.05) * H)
                x2, y2 = int((cx + bw / 2 * 1.05) * W), int((cy + bh / 2 * 1.05) * H)
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
                    continue
                out = DST / cls
                out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / f"{ds.name}_{lbl.stem}_{k}.jpg"), img[y1:y2, x1:x2])
                counts[cls] = counts.get(cls, 0) + 1
        print("  total:", counts)
    print("Crops:", counts, "->", DST)


if __name__ == "__main__":
    main()
