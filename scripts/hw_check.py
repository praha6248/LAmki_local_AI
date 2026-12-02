"""Hardware check: which Intel devices (CPU, iGPU, NPU) the pipeline really uses.

Part 1 compiles every model on every device and measures its latency.
Part 2 runs the full pipeline on a video and samples device activity:

* CPU  - process CPU time (``os.times``), shown as busy cores on average,
* iGPU - DRM ``fdinfo`` engine time of this process (i915 / xe drivers) and
         the whole GPU's awake time (``1 - RC6 residency``) as a cross-check,
* NPU  - ``npu_busy_time_us`` of the ``intel_vpu`` driver (whole device).

Usage::

    .venv/bin/python -m scripts.hw_check data/video.mp4 --repeat 3
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from ev_pipeline.ov_runtime import core

MODELS = {
    "yolo_vehicle": "yolo11n_vehicle_ft_int8_openvino_model/yolo11n_vehicle_ft.xml",
    "yolo_lamp": "lamp_int8_openvino_model/best.xml",
    "student_embed": "student_int8.xml",
    "temporal_tcn_lab": "temporal_tcn_lab.xml",
}
NPU_BUSY = "/sys/class/accel/accel0/device/npu_busy_time_us"
RC6 = next(iter(glob.glob("/sys/class/drm/card*/gt/gt0/rc6_residency_ms")), None)
COUNTER_LAG = 0.6  # GuC updates per-client busyness with a delay
_ENGINE = re.compile(r"^drm-engine-(\w+):\s+(\d+)\s+ns", re.M)


def gpu_engine_ns() -> dict[str, int]:
    """Sum DRM engine busy time (ns) over all GPU file descriptors of this process."""
    total: dict[str, int] = {}
    seen: set[str] = set()
    for path in glob.glob("/proc/self/fdinfo/*"):
        try:
            text = Path(path).read_text()
        except OSError:
            continue
        if "drm-driver" not in text:
            continue
        cid = re.search(r"drm-client-id:\s+(\d+)", text)
        if cid and cid.group(1) in seen:  # dup'ed fds share one client
            continue
        if cid:
            seen.add(cid.group(1))
        for name, ns in _ENGINE.findall(text):
            total[name] = total.get(name, 0) + int(ns)
    return total


def npu_busy_us() -> int | None:
    """Cumulative NPU busy time, or ``None`` without the sysfs counter."""
    try:
        return int(Path(NPU_BUSY).read_text())
    except (OSError, ValueError):
        return None


def rc6_ms() -> int | None:
    """Cumulative time the GPU spent idle in RC6."""
    try:
        return int(Path(RC6).read_text()) if RC6 else None
    except (OSError, ValueError):
        return None


def cpu_seconds() -> float:
    """User + system CPU time of this process."""
    t = os.times()
    return t.user + t.system


def snapshot() -> dict:
    """One sample of all counters."""
    return {"t": time.perf_counter(), "cpu": cpu_seconds(), "gpu": gpu_engine_ns(), "rc6": rc6_ms(), "npu": npu_busy_us()}


def usage(a: dict, b: dict) -> dict:
    """Device usage between two snapshots."""
    dt = b["t"] - a["t"]
    gpu = {k: (v - a["gpu"].get(k, 0)) / 1e9 / dt * 100 for k, v in b["gpu"].items()}
    npu = None if a["npu"] is None else (b["npu"] - a["npu"]) / 1e6 / dt * 100
    awake = None if a["rc6"] is None else 100 - (b["rc6"] - a["rc6"]) / 1e3 / dt * 100
    return {
        "seconds": dt,
        "cpu_busy_cores": (b["cpu"] - a["cpu"]) / dt,
        "cpu_percent_of_machine": (b["cpu"] - a["cpu"]) / dt / os.cpu_count() * 100,
        "gpu_engine_percent": {k: round(v, 1) for k, v in gpu.items() if v > 0},
        "gpu_awake_percent": None if awake is None else round(max(0.0, awake), 1),
        "npu_busy_percent": None if npu is None else round(npu, 1),
    }


def bench_models(models_dir: Path, devices: list[str], iters: int) -> list[dict]:
    """Compile every model on every device and time synchronous inference."""
    c = core()
    rows = []
    for name, rel in MODELS.items():
        path = models_dir / rel
        if not path.exists():
            continue
        model = c.read_model(str(path))
        if any(i.get_partial_shape().is_dynamic for i in model.inputs):
            # The NPU needs static shapes: benchmark one sequence (batch 1).
            model.reshape({i.get_any_name(): [1, *[d.get_length() for d in list(i.get_partial_shape())[1:]]] for i in model.inputs})
        for dev in devices:
            row = {"model": name, "device": dev}
            try:
                t0 = time.perf_counter()
                cm = c.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"})
                row["compile_s"] = round(time.perf_counter() - t0, 2)
                row["execution_devices"] = list(cm.get_property("EXECUTION_DEVICES"))
                req = cm.create_infer_request()
                inputs = {i: np.random.rand(*i.get_shape()).astype(np.float32) for i in cm.inputs}
                for _ in range(5):
                    req.infer(inputs)
                time.sleep(COUNTER_LAG)
                a = snapshot()
                lat = []
                t_run = time.perf_counter()
                for _ in range(iters):
                    t = time.perf_counter()
                    req.infer(inputs)
                    lat.append((time.perf_counter() - t) * 1000)
                t_run = time.perf_counter() - t_run
                time.sleep(COUNTER_LAG)
                b = snapshot()
                b["t"] = a["t"] + t_run  # usage relative to the busy loop only
                row["latency_ms_median"] = round(float(np.median(lat)), 2)
                row["usage"] = usage(a, b)
            except Exception as exc:  # unsupported model / device
                row["error"] = str(exc).splitlines()[0][:160]
            rows.append(row)
    return rows


def run_full(video: Path, repeat: int, extra: list[str]) -> dict:
    """Run the pipeline ``repeat`` times while sampling device activity."""
    from ev_pipeline.cli import build_parser, config_from_args, detector_from_args
    from ev_pipeline.pipeline import run_pipeline

    args = build_parser().parse_args([str(video), "--no-display", "--no-video", "--no-json", *extra])
    detector = detector_from_args(args)
    placement = {
        "yolo_vehicle": list(detector.yolo.compiled.get_property("EXECUTION_DEVICES")),
        "yolo_lamp": None if detector.lamp is None else list(detector.lamp.compiled.get_property("EXECUTION_DEVICES")),
        "student_embed": list(detector.embed.get_property("EXECUTION_DEVICES")),
        # main keeps the TCN on the detector; feature/dlstreamer moved it into ``decider``.
        "temporal_tcn_lab": list((getattr(detector, "temporal", None) or detector.decider.temporal).get_property("EXECUTION_DEVICES")),
    }
    samples: list[dict] = []
    stop = threading.Event()

    def sampler() -> None:
        prev = snapshot()
        while not stop.wait(0.5):
            cur = snapshot()
            samples.append(usage(prev, cur))
            prev = cur

    th = threading.Thread(target=sampler, daemon=True)
    start = snapshot()
    th.start()
    fps = []
    for _ in range(repeat):
        summary = run_pipeline(config_from_args(args), detector)
        fps.append(round(summary.average_fps, 1))
    stop.set()
    th.join()
    t_end = time.perf_counter()
    time.sleep(COUNTER_LAG)
    end = snapshot()
    end["t"] = t_end
    total = usage(start, end)
    peak_npu = max((s["npu_busy_percent"] or 0 for s in samples), default=0)
    peak_gpu = max((max(s["gpu_engine_percent"].values(), default=0) for s in samples), default=0)
    return {
        "placement": placement,
        "fps_per_run": fps,
        "average_usage": total,
        "peak_gpu_engine_percent": round(peak_gpu, 1),
        "peak_npu_busy_percent": round(peak_npu, 1),
    }


def main() -> None:
    """Parse arguments and print the report."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("video", type=Path)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--repeat", type=int, default=3, help="pipeline runs over the video")
    p.add_argument("--iters", type=int, default=100, help="iterations per model/device benchmark")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports/hw_check.json"))
    args, extra = p.parse_known_args()
    logging.basicConfig(level=logging.WARNING)

    c = core()
    report = {
        "devices": {d: c.get_property(d, "FULL_DEVICE_NAME") for d in c.available_devices},
        "openvino": __import__("openvino").__version__,
    }
    print("Devices:", json.dumps(report["devices"], indent=1))
    if not args.skip_bench:
        report["model_bench"] = bench_models(args.models_dir, list(c.available_devices), args.iters)
        print(f"\n{'model':18} {'device':6} {'exec':10} {'compile s':>9} {'lat ms':>8}  usage during bench")
        for r in report["model_bench"]:
            if "error" in r:
                print(f"{r['model']:18} {r['device']:6} ERROR {r['error']}")
                continue
            u = r["usage"]
            print(f"{r['model']:18} {r['device']:6} {','.join(r['execution_devices']):10} {r['compile_s']:9} "
                  f"{r['latency_ms_median']:8}  CPU {u['cpu_busy_cores']:.2f} cores | GPU {u['gpu_engine_percent']} | NPU {u['npu_busy_percent']}%")
    report["pipeline"] = run_full(args.video, args.repeat, extra)
    pl = report["pipeline"]
    print("\nPipeline model placement:", json.dumps(pl["placement"]))
    print("FPS per run:", pl["fps_per_run"])
    print("Average usage:", json.dumps(pl["average_usage"], indent=1))
    print(f"Peak GPU engine {pl['peak_gpu_engine_percent']}%, peak NPU {pl['peak_npu_busy_percent']}%")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("Report:", args.out)


if __name__ == "__main__":
    main()
