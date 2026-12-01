"""Train the vehicle-type classifier on frozen DINOv2 embeddings.

Needs models/dinov2_small_ov/model.xml (export_models.py) and data/crops/<class>/*.jpg (build_crops.py).
    python scripts/train_classifier.py
Output: models/type_classifier.pkl; the app then switches from CLIP to DINOv2 automatically.
"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evd import devices  # noqa: E402
from src.evd.appearance import CLASSES, IMNET_MEAN, IMNET_STD, FullProba, preprocess  # noqa: E402

CROPS = ROOT / "data" / "crops"
CACHE = ROOT / "data" / "dinov2_embeds.npz"
MAX_PER_CLASS = 3000


def embed_all():
    xml = ROOT / "models" / "dinov2_small_ov" / "model.xml"
    if not xml.exists():
        sys.exit("DINOv2 IR not found, run: python scripts/export_models.py --only dinov2")
    model = devices.core().compile_model(str(xml), devices.pick("GPU"))
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        files = sorted((CROPS / c).glob("*.jpg"))[:MAX_PER_CLASS]
        print(f"{c}: {len(files)} crops")
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is None:
                continue
            X.append(model(preprocess(img, IMNET_MEAN, IMNET_STD))[0][0])
            y.append(ci)
            if i % 500 == 0 and i:
                print(f"  {i}/{len(files)}")
    X, y = np.array(X, np.float32), np.array(y)
    np.savez(CACHE, X=X, y=y)
    return X, y


def main():
    if CACHE.exists() and "--recompute" not in sys.argv:
        d = np.load(CACHE)
        X, y = d["X"], d["y"]
        print(f"Embeddings from cache: {X.shape}")
    else:
        X, y = embed_all()
    present = sorted(set(y.tolist()))
    if len(present) < 2:
        sys.exit("Not enough classes in data/crops")
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    clf.fit(Xtr, ytr)
    print(classification_report(yva, clf.predict(Xva), labels=present, target_names=[CLASSES[i] for i in present], zero_division=0))
    clf.fit(X, y)  # final fit on all data
    out = ROOT / "models" / "type_classifier.pkl"
    with open(out, "wb") as f:
        pickle.dump({"clf": FullProba(clf, len(CLASSES)), "classes": CLASSES}, f)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
