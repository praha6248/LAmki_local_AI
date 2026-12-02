"""DL Streamer backend for the desktop app: same interface as :class:`ev_pipeline.gui_backend.GuiPipeline`.

The GStreamer pipeline runs in its own process: locally when the DL Streamer
plugins are installed, otherwise in the ``dlstreamer`` Docker Compose service.
``gvapython`` streams one JSON Lines record (spec output) and one track-state
line per frame; this class tails both files and hands every frame, with the
original video frame, to the app's ``hook`` at the video pace, so the app shows
the DL Streamer run live exactly like a Python-backend run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from ..gui_backend import gui_state
from ..video_io import VideoSource
from .pipeline import _FPS_LINE, REPO_ROOT, dlstreamer_available

COMPOSE_FILE = REPO_ROOT / "docker-compose.dlstreamer.yml"
RENDER_NODE = Path("/dev/dri/renderD128")
# Live view: start only with this much of DL Streamer's output in hand (model start-up is
# bursty). After that every frame is shown as soon as it is ready, at the video pace or, when
# DL Streamer is slower than the video (e.g. 1080p60), at its pace - never stop-and-burst.
LEAD_S = 0.5
RATE_WINDOW_S = 1.5   # window of DL Streamer's output rate used to pace the live view


def docker_available() -> bool:
    """True when the Docker CLI can reach a daemon and the DL Streamer compose file exists."""
    if not shutil.which("docker") or not COMPOSE_FILE.is_file():
        return False
    try:
        proc = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


class _JsonlTail:
    """Read the complete lines another process appends to a JSON Lines file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None
        self._buf = ""

    def read(self) -> list[dict]:
        """New complete records since the last call (a half-written last line waits)."""
        if self._fh is None:
            if not self.path.exists():
                return []
            self._fh = self.path.open("r", encoding="utf-8")
        chunk = self._fh.read()
        if not chunk:
            return []
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        return [json.loads(line) for line in lines if line.strip()]

    def close(self) -> None:
        """Close the file."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class DlsGuiPipeline:
    """Run ``--backend dlstreamer`` for the app and replay its per-frame results live."""

    def __init__(self, models_dir: Path, det_device: str = "GPU", app_device: str = "NPU", detect_every: int = 1,
                 runner: str | None = None) -> None:
        """Choose how to run DL Streamer: ``"local"`` plugins or the ``"docker"`` compose service."""
        self.models_dir = Path(models_dir)
        self.det_device, self.app_device, self.detect_every = det_device, app_device, int(detect_every)
        if runner is None:
            runner = "local" if dlstreamer_available() else "docker" if docker_available() else None
        if runner is None:
            raise RuntimeError(
                "DL Streamer jest niedostępny: brak wtyczek DL Streamer i działającego Dockera. "
                "Zainstaluj Docker (obraz z docker-compose.dlstreamer.yml) albo wybierz silnik Python."
            )
        self.runner = runner
        where = "Docker" if runner == "docker" else "lokalnie"
        self.info = f"DL Streamer ({where})  YOLO:{det_device}  student:{app_device}"
        self._name: str | None = None

    # ------------------------------------------------------------------ command
    def _command(self, video: Path, out_dir: Path, json_path: Path, tracks_path: Path, video_path: Path | None) -> tuple[list[str], dict]:
        """Command line and environment that run the DL Streamer CLI on ``video``."""
        env = os.environ.copy()
        if self.runner == "docker":
            to_c = lambda p: f"/out/{Path(p).name}"  # noqa: E731 - out_dir is mounted at /out
            self._name = f"lamki-dls-gui-{uuid.uuid4().hex[:8]}"
            if "RENDER_GID" not in env and RENDER_NODE.exists():
                env["RENDER_GID"] = str(RENDER_NODE.stat().st_gid)
            cmd = ["docker", "compose", "-f", str(COMPOSE_FILE), "run", "--rm", "--name", self._name,
                   "-v", f"{video.parent.resolve()}:/input:ro", "-v", f"{out_dir.resolve()}:/out",
                   "dlstreamer", f"/input/{video.name}"]
        else:
            to_c = lambda p: str(Path(p).resolve())  # noqa: E731
            env["PYTHONPATH"] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
            cmd = [sys.executable, "-m", "ev_pipeline", str(video.resolve()), "--backend", "dlstreamer",
                   "--models-dir", str(self.models_dir.resolve())]
        cmd += ["--no-display", "--detector-device", self.det_device, "--embed-device", self.app_device,
                "--detect-every", str(self.detect_every), "--json", to_c(json_path), "--tracks-jsonl", to_c(tracks_path)]
        cmd += ["--output-video", to_c(video_path)] if video_path is not None else ["--no-video"]
        return cmd, env

    def _stop(self, proc: subprocess.Popen) -> None:
        """Stop a running analysis (the container too, not only the docker CLI)."""
        if proc.poll() is not None:
            return
        if self.runner == "docker" and self._name:
            subprocess.run(["docker", "stop", "-t", "2", self._name], capture_output=True, check=False)
        proc.terminate()

    @staticmethod
    def _play_rate(arrivals: deque, src_fps: float, done: bool) -> float:
        """Playback pace: the video's, or 97 % of DL Streamer's recent output rate if that is lower."""
        if done or len(arrivals) < 2 or arrivals[-1][0] - arrivals[0][0] < 0.5:
            return src_fps
        (t0, n0), (t1, n1) = arrivals[0], arrivals[-1]
        return max(1.0, min(src_fps, 0.97 * (n1 - n0) / (t1 - t0)))

    @staticmethod
    def _rate(n: int, first_t: float | None, last_t: float | None) -> float:
        """Frames per second at which DL Streamer delivered results (not the playback pace)."""
        if not first_t or not last_t or last_t <= first_t or n < 2:
            return 0.0
        return (n - 1) / (last_t - first_t)

    # ------------------------------------------------------------------ run
    def process(self, video, out_dir=None, write_video: bool = True, realtime: bool = False, json_path: str | None = "",
                video_path=None, max_frames: int | None = None, prefetch: int = 8, hook=None) -> dict:
        """Run DL Streamer on one video, call ``hook(frame, state)`` per frame and return the run summary."""
        video = Path(video)
        if not video.is_file():
            raise FileNotFoundError(f"Input video not found: {video}")
        out_dir = Path(out_dir or "output")
        out_dir.mkdir(parents=True, exist_ok=True)
        keep_json = json_path is not None
        records_path = Path(json_path) if json_path else out_dir / f"{video.stem}.jsonl"
        if records_path.suffix.lower() != ".jsonl" or records_path.parent.resolve() != out_dir.resolve():
            records_path = out_dir / f"{video.stem}.jsonl"
        tracks_path = out_dir / f"{video.stem}.tracks.jsonl"
        if write_video and video_path is None:
            video_path = out_dir / f"{video.stem}_annotated.mp4"
        video_path = Path(video_path) if write_video else None
        if self.runner == "docker" and video_path is not None and video_path.parent.resolve() != out_dir.resolve():
            video_path = out_dir / video_path.name
        for stale in (records_path, tracks_path):
            stale.unlink(missing_ok=True)

        source = VideoSource(video, prefetch=max(prefetch, 32))  # decoding on its own thread
        info = source.info
        src_fps, total, size = info.fps, info.frame_count, (info.width, info.height)
        lead = max(1, int(round(LEAD_S * src_fps)))

        cmd, env = self._command(video, out_dir, records_path, tracks_path, video_path)
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        log_tail: deque[str] = deque(maxlen=30)
        dls_fps: list[float] = []

        def read_output() -> None:
            for line in proc.stdout:
                log_tail.append(line.rstrip())
                match = _FPS_LINE.search(line)
                if match:
                    dls_fps.append(float(match.group(1)))

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()

        records_tail, tracks_tail = _JsonlTail(records_path), _JsonlTail(tracks_path)
        records: list[dict] = []
        tracks_by_frame: dict[int, list] = {}
        frames = iter(source)
        alert_frames, first_alert, interrupted, playing = 0, None, False, False
        first_record_t = last_record_t = next_t = None
        arrivals: deque[tuple[float, int]] = deque()   # (time, records so far) over the last seconds
        index = 0
        try:
            while True:
                fresh = records_tail.read()
                records += fresh
                if fresh:
                    last_record_t = time.perf_counter()
                    first_record_t = first_record_t or last_record_t
                    arrivals.append((last_record_t, len(records)))
                    while arrivals and arrivals[0][0] < last_record_t - RATE_WINDOW_S:
                        arrivals.popleft()
                for t in tracks_tail.read():
                    tracks_by_frame[t["frame_index"]] = t["tracks"]
                done = proc.poll() is not None
                ready = index < len(records) and (index in tracks_by_frame or done)
                if not ready:
                    if done and not fresh:
                        break
                    time.sleep(0.002)   # slower than the video: show the next frame as soon as it is ready
                    continue
                if not playing:
                    playing = done or len(records) - index >= lead
                    if not playing:
                        time.sleep(0.005)
                        continue
                frame = next(frames, None)
                if frame is None:
                    break
                rec = records[index]
                if rec["emergency_active"]:
                    alert_frames += 1
                    first_alert = index if first_alert is None else first_alert
                rate = self._rate(len(records), first_record_t, last_record_t)
                state = gui_state(index, rec.get("timestamp_ms", index * 1000.0 / src_fps), total, src_fps, size,
                                  rate, rate, rec, tracks_by_frame.pop(index, []), {}, first_alert)
                if hook is not None and not hook(frame, state):
                    interrupted = True
                    break
                if realtime:
                    # Even frame spacing: the video pace, or just below DL Streamer's current pace
                    # when it is slower than the video, so frames never arrive in stop-and-burst.
                    pace = self._play_rate(arrivals, src_fps, done)
                    now = time.perf_counter()
                    next_t = (next_t if next_t is not None else now) + 1.0 / pace
                    if next_t < now - 2.0 / pace:
                        next_t = now   # fell behind: no catch-up burst
                    if next_t > now:
                        time.sleep(next_t - now)
                index += 1
        except BaseException:
            self._stop(proc)
            raise
        finally:
            if interrupted:
                self._stop(proc)
            returncode = proc.wait()
            reader.join(timeout=5)
            source.close()
            records_tail.close()
            tracks_tail.close()
            tracks_path.unlink(missing_ok=True)
            if not keep_json:
                records_path.unlink(missing_ok=True)

        if returncode != 0 and not interrupted:
            raise RuntimeError(f"DL Streamer zakończył się błędem (kod {returncode}):\n" + "\n".join(list(log_tail)[-12:]))
        n = index
        return {
            "frames": n, "fps": dls_fps[-1] if dls_fps else self._rate(len(records), first_record_t, last_record_t),
            "src_fps": src_fps, "alert_frames": alert_frames, "alert_frac": alert_frames / n if n else 0.0,
            "first_alert_s": first_alert / src_fps if first_alert is not None else None,
            "video": str(video_path) if video_path is not None else None, "json": str(records_path) if keep_json else None,
            "interrupted": interrupted,
        }

    def warmup(self, seconds: float = 1.0) -> float:
        """Run DL Streamer once on a short synthetic clip; return how long it took.

        The first run compiles YOLO (GPU), the embedder (NPU) and the TCN and stores them in
        the OpenVINO compile cache, so the first analysis in the app starts quickly.
        """
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="lamki-warmup-") as tmp:
            clip = Path(tmp) / "warmup.mp4"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
            rng = np.random.default_rng(0)
            for _ in range(max(2, int(seconds * 30))):
                writer.write(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8))
            writer.release()
            self.process(clip, Path(tmp) / "out", write_video=False, json_path=None)
        return time.perf_counter() - started
