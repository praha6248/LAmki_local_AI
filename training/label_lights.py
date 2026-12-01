"""Small desktop tool for labelling the light state of long clips.

Most long clips of the dataset have ``sygnaly_pojazdu = unknown``, so they
cannot be scored end-to-end. This tool plays such clips in a loop and stores
one label per clip in a CSV file (resumable):

* ``active``   - the emergency vehicle has its warning lights on;
* ``inactive`` - the emergency vehicle is visible, its lights are off;
* ``mixed``    - several emergency vehicles, some with lights on and some off;
* ``unclear``  - the light state cannot be judged (too small, occluded, glare).

Keys: 1-4 label, Space pause, Left / Right step one frame while paused,
S slower / faster, Backspace previous clip, N skip. The button "Uruchom douczanie
i testy" starts the systemd user service ``lamki-quality``
(``training/quality_run.py``; install with ``scripts/systemd/install.sh``).

Usage::

    python -m training.label_lights --data ../dataset_ujednolicony --splits valid test
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)

LABELS = (("active", "1  Światła włączone"), ("inactive", "2  Światła wyłączone"),
          ("mixed", "3  Różne pojazdy"), ("unclear", "4  Nie da się ocenić"))
FIELDS = ("id", "podzial", "label", "note", "labelled_at")
SPEEDS = (1.0, 0.5, 0.25)


def load_clips(data: Path, splits: list[str], only_unknown: bool) -> list[dict]:
    """Long clips of the given splits (by default only those with an unknown light state)."""
    with open(data / "wideo/dlugie/manifest.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["podzial"] in splits]
    if only_unknown:
        rows = [r for r in rows if r["sygnaly_pojazdu"] != "active"]
    order = {s: i for i, s in enumerate(splits)}
    return sorted(rows, key=lambda r: (order[r["podzial"]], r["id"]))


def load_labels(path: Path) -> dict[str, dict]:
    """Already stored labels, keyed by clip id."""
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["id"]: r for r in csv.DictReader(fh)}


def save_labels(path: Path, labels: dict[str, dict]) -> None:
    """Write all labels (atomic replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(labels.values(), key=lambda r: r["id"]):
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    tmp.replace(path)


class LabelWindow(QMainWindow):
    """Player with one button per label."""

    def __init__(self, data: Path, clips: list[dict], out: Path) -> None:
        """Open the first clip without a label."""
        super().__init__()
        self.data, self.clips, self.out = data, clips, out
        self.labels = load_labels(out)
        self.index = next((i for i, c in enumerate(clips) if c["id"] not in self.labels), 0)
        self.cap = None
        self.speed = 0
        self.paused = False
        self.setWindowTitle("Etykiety świateł - długie klipy")

        self.header = QLabel()
        self.header.setWordWrap(True)
        self.header.setStyleSheet("font-size: 15px;")
        self.video = QLabel()
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setMinimumSize(960, 540)
        self.video.setStyleSheet("background: #111;")
        self.status = QLabel()
        self.note = QLineEdit()
        self.note.setPlaceholderText("Uwaga (opcjonalnie), np. który pojazd")

        buttons = QHBoxLayout()
        for i, (key, text) in enumerate(LABELS):
            b = QPushButton(text)
            b.setMinimumHeight(44)
            b.clicked.connect(lambda _=False, k=key: self.set_label(k))
            buttons.addWidget(b)
            QShortcut(QKeySequence(str(i + 1)), self, activated=lambda k=key: self.set_label(k))
        nav = QHBoxLayout()
        for text, slot in (("← Poprzedni (Backspace)", self.prev_clip), ("Pauza (Spacja)", self.toggle_pause),
                           ("Tempo (S)", self.cycle_speed), ("Pomiń (N)", self.next_clip)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            nav.addWidget(b)
        QShortcut(QKeySequence(Qt.Key_Backspace), self, activated=self.prev_clip)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_pause)
        QShortcut(QKeySequence("S"), self, activated=self.cycle_speed)
        QShortcut(QKeySequence("N"), self, activated=self.next_clip)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.step(True))
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.step(False))

        box = QVBoxLayout()
        for w in (self.header, self.video):
            box.addWidget(w)
        box.addLayout(buttons)
        box.addWidget(self.note)
        box.addLayout(nav)
        run = QPushButton("Uruchom douczanie i testy (usługa lamki-quality)")
        run.setMinimumHeight(36)
        run.clicked.connect(self.start_service)
        box.addWidget(run)
        box.addWidget(self.status)
        root = QWidget()
        root.setLayout(box)
        self.setCentralWidget(root)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self.open_clip()

    # --- playback -------------------------------------------------------
    def open_clip(self) -> None:
        """Open the current clip and show its metadata."""
        if self.cap is not None:
            self.cap.release()
        clip = self.clips[self.index]
        self.cap = cv2.VideoCapture(str(self.data / clip["plik"]))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        done = sum(1 for c in self.clips if c["id"] in self.labels)
        current = self.labels.get(clip["id"], {})
        self.note.setText(current.get("note", ""))
        self.header.setText(
            f"<b>{clip['id']}</b> ({clip['podzial']}) · {clip['klasa']} · {clip['kraj']} · "
            f"{float(clip['czas_s']):.1f} s<br>{clip['uwagi']}"
            f"<br>Etykieta: <b>{current.get('label', '—')}</b> · oznaczone {done}/{len(self.clips)}")
        self.paused = False
        self.restart_timer()

    def restart_timer(self) -> None:
        """Frame timer for the current speed."""
        self.timer.start(int(1000 / (self.fps * SPEEDS[self.speed])))
        self.status.setText(f"Tempo {SPEEDS[self.speed]:g}×" + (" · pauza (←/→ klatka)" if self.paused else ""))

    def next_frame(self) -> None:
        """Show the next frame, loop at the end."""
        if self.paused:
            return
        self.show_frame()

    def show_frame(self) -> None:
        """Read and display one frame."""
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def step(self, forward: bool) -> None:
        """Step one frame while paused."""
        if not self.paused:
            return
        if not forward:
            pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(pos - 2, 0))
        self.show_frame()

    def toggle_pause(self) -> None:
        """Pause / resume."""
        self.paused = not self.paused
        self.restart_timer()

    def cycle_speed(self) -> None:
        """1x -> 0.5x -> 0.25x."""
        self.speed = (self.speed + 1) % len(SPEEDS)
        self.restart_timer()

    # --- labels ---------------------------------------------------------
    def set_label(self, label: str) -> None:
        """Store the label of the current clip and move on."""
        clip = self.clips[self.index]
        self.labels[clip["id"]] = {"id": clip["id"], "podzial": clip["podzial"], "label": label,
                                   "note": self.note.text().strip(), "labelled_at": datetime.now().isoformat(timespec="seconds")}
        save_labels(self.out, self.labels)
        self.next_clip()

    def next_clip(self) -> None:
        """Go to the next clip (stay on the last one)."""
        if self.index + 1 < len(self.clips):
            self.index += 1
            self.open_clip()
        else:
            self.open_clip()
            self.status.setText("Koniec listy. Etykiety zapisane w " + str(self.out))

    def start_service(self) -> None:
        """Start the retrain / tune / test run as the systemd user service ``lamki-quality``."""
        state = subprocess.run(["systemctl", "--user", "is-active", "lamki-quality"], capture_output=True, text=True).stdout.strip()
        if state in ("active", "activating"):
            QMessageBox.information(self, "lamki-quality", "Douczanie już trwa.\nPodgląd: journalctl --user -u lamki-quality -f")
            return
        done = sum(1 for c in self.clips if c["id"] in self.labels)
        if QMessageBox.question(self, "lamki-quality",
                                f"Oznaczone klipy: {done}/{len(self.clips)}.\nUruchomić douczanie, strojenie i test (kilka godzin, w tle)?") != QMessageBox.Yes:
            return
        proc = subprocess.run(["systemctl", "--user", "start", "--no-block", "lamki-quality"], capture_output=True, text=True)
        if proc.returncode:
            QMessageBox.warning(self, "lamki-quality", "Nie udało się uruchomić usługi (czy jest zainstalowana?\n"
                                "scripts/systemd/install.sh)\n\n" + proc.stderr.strip())
        else:
            self.status.setText("Usługa lamki-quality uruchomiona. Podgląd: journalctl --user -u lamki-quality -f; wynik w reports/runs/")

    def prev_clip(self) -> None:
        """Go back one clip."""
        self.index = max(self.index - 1, 0)
        self.open_clip()


def main() -> None:
    """Parse arguments and open the window."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["test", "valid"])
    parser.add_argument("--all", action="store_true", help="also clips already labelled active in the manifest")
    parser.add_argument("--out", type=Path, default=Path("labels/light_state_long.csv"))
    args = parser.parse_args()
    clips = load_clips(args.data, args.splits, not args.all)
    if not clips:
        sys.exit("No clips to label.")
    app = QApplication(sys.argv)
    win = LabelWindow(args.data, clips, args.out)
    win.resize(1100, 820)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
