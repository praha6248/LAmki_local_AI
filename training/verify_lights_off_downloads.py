"""Audit downloaded lights-off candidate videos and emit a clean real-only manifest.

Reads ``manifest.json``, ``manifest_wiki.json`` and ``manifest_parent_downloads.json``
from ``dataset_pobrane/lights_off/``, filters out entries flagged as AI-generated,
lights-on, tiny or corrupted, verifies video decodability/resolution with OpenCV,
and writes ``verified_real_lights_off.json`` plus a contact sheet of middle frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _parse_md_verdicts(md_path: Path | None) -> dict[str, str]:
    """Extract ``{local_file: light_state}`` from ``candidate_lights_off_videos.md``."""
    verdicts: dict[str, str] = {}
    if md_path is None or not md_path.exists():
        return verdicts
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "lo_" not in line:
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) >= 11 and cols[-1].startswith("lo_"):
            verdicts[cols[-1]] = cols[8].replace("*", "").strip()
    return verdicts


def _is_clean_off(entry: dict, md_verdict: str = "") -> tuple[bool, str]:
    raw_state = str(md_verdict or entry.get("light_state") or entry.get("lights") or "").lower()
    notes = " ".join(str(entry.get(k, "")) for k in ("visible", "notes", "note", "title", "description")).lower()
    if "ai-generated" in raw_state or "ai-generated" in notes or "synthetic" in notes:
        return False, "ai_generated"
    if "uncertain" in raw_state or "tiny" in raw_state or "?" in raw_state or "verify" in raw_state:
        return False, "uncertain_or_verify"
    if raw_state.startswith("on") or "flashing" in raw_state or "steady" in raw_state:
        return False, "lights_on_or_steady"
    if raw_state in ("off", "inactive", "lights_off") or raw_state.startswith("off"):
        return True, "verified_off"
    return False, f"unverified:{raw_state[:24] or 'unchecked'}"


def audit_downloads(root: Path, sheet_path: Path | None = None, md_report: Path | None = None) -> dict:
    """Verify downloaded clips in ``root`` and write ``verified_real_lights_off.json``."""
    md_verdicts = _parse_md_verdicts(md_report)
    entries: dict[str, dict] = {}
    for mname in ("manifest.json", "manifest_wiki.json", "manifest_parent_downloads.json"):
        mp = root / mname
        if not mp.exists():
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("clips") or data.get("items") or []
        for it in items:
            fn = it.get("file") or it.get("filename") or it.get("local_file")
            if fn:
                entries[fn] = {**it, "_manifest": mname}

    accepted, rejected = [], []
    tiles = []
    for fn, meta in sorted(entries.items()):
        vp = root / fn
        if not vp.exists():
            rejected.append({"file": fn, "reason": "missing_file", "manifest": meta["_manifest"]})
            continue
        ok_flag, why = _is_clean_off(meta, md_verdicts.get(fn, ""))
        if not ok_flag:
            rejected.append({"file": fn, "reason": why, "manifest": meta["_manifest"]})
            continue
        cap = cv2.VideoCapture(str(vp))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or n < 15 or min(w, h) < 240:
            cap.release()
            rejected.append({"file": fn, "reason": f"bad_video:{w}x{h}@{fps:.1f}fps/{n}f", "manifest": meta["_manifest"]})
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            rejected.append({"file": fn, "reason": "decode_failed", "manifest": meta["_manifest"]})
            continue
        rec = {
            "file": fn,
            "manifest": meta["_manifest"],
            "reason": why,
            "width": w,
            "height": h,
            "fps": round(fps, 3),
            "frames": n,
            "duration_s": round(n / fps, 2),
            "licence": meta.get("licence") or meta.get("license", ""),
            "source": meta.get("source") or meta.get("page") or meta.get("url", ""),
        }
        accepted.append(rec)
        if len(tiles) < 36:
            tile = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{fn[:26]} {w}x{h}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(tile)

    summary = {"accepted_count": len(accepted), "rejected_count": len(rejected), "accepted": accepted, "rejected": rejected}
    (root / "verified_real_lights_off.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if sheet_path is not None and tiles:
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        while len(tiles) % 4 != 0:
            tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))
        rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(sheet_path), np.vstack(rows))
    return summary


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("../dataset_pobrane/lights_off"))
    ap.add_argument("--md-report", type=Path, default=None)
    ap.add_argument("--sheet", type=Path, default=None)
    args = ap.parse_args()
    res = audit_downloads(args.root, args.sheet, args.md_report)
    print(f"accepted={res['accepted_count']} rejected={res['rejected_count']}")


if __name__ == "__main__":
    main()
