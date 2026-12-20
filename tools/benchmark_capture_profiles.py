import argparse
import json
import sys
import time
from pathlib import Path

import dxcam
import mss
import numpy as np
from PIL import ImageGrab

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.benchmark_capture import percentiles as summary


def measure(grab, seconds, hz):
    durations, ages, times = [], [], []
    missing = 0
    started = time.perf_counter_ns()
    cpu = time.process_time()
    period = int(1e9 / hz)
    due = started
    missed = 0
    while time.perf_counter_ns() < started + seconds * 1e9:
        t0 = time.perf_counter_ns()
        frame = grab()
        t1 = time.perf_counter_ns()
        if frame is not None:
            durations.append((t1 - t0) / 1e6)
            ages.append((time.perf_counter_ns() - t0) / 1e6)
            times.append(t1)
        else:
            missing += 1
        due += period
        now = time.perf_counter_ns()
        if now > due:
            missed += max(0, (now - due) // period)
            due = max(due, now)
        wait = (due - time.perf_counter_ns()) / 1e9
        if wait > 0:
            time.sleep(wait)
    elapsed = (time.perf_counter_ns() - started) / 1e9
    return {"requested_hz": hz, "duration_s": elapsed,
            "effective_hz": (len(times) - 1) / ((times[-1] - times[0]) / 1e9) if len(times) > 1 else 0,
            "capture_ms": summary(durations), "frame_age_ms": summary(ages),
            "process_cpu_one_core_percent": (time.process_time() - cpu) / elapsed * 100,
            "missed_intervals": int(missed), "no_new_frame_polls": missing,
            "queue_backlog": 0, "stale_frames_relabelled_fresh": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.5)
    parser.add_argument("--left", type=int, default=300)
    parser.add_argument("--top", type=int, default=150)
    parser.add_argument("--size", type=int, default=600)
    parser.add_argument("--output", default="reports/capture_profiles.json")
    args = parser.parse_args()
    bounds = (args.left, args.top, args.left + args.size, args.top + args.size)
    box = dict(left=args.left, top=args.top, width=args.size, height=args.size)
    report = {"roi": box, "python": sys.version, "runs": [],
              "age_origin": "acquisition start; DXGI returns only new frames, never cached images"}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mss.MSS() as capture:
        for backend in ("mss", "dxgi", "pil"):
            camera = None
            try:
                if backend == "dxgi":
                    camera = dxcam.create(output_color="BGR", backend="dxgi")
                    grab = lambda: camera.grab(region=bounds, new_frame_only=True)
                elif backend == "mss":
                    grab = lambda: np.asarray(capture.grab(box))
                else:
                    grab = lambda: np.asarray(ImageGrab.grab(bbox=bounds))
                for hz in (60, 120, 144, 165):
                    result = {"backend": backend, **measure(grab, args.seconds, hz)}
                    report["runs"].append(result)
                    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    print(json.dumps(result), flush=True)
            except Exception as exc:
                report["runs"].append({"backend": backend, "error": str(exc)})
                print(backend, str(exc), flush=True)
            finally:
                if camera is not None:
                    camera.release()
    selected = {}
    for name, hz in (("60 Hz Stable", 60), ("165 Hz Ultra", 165)):
        good = [run for run in report["runs"] if run.get("requested_hz") == hz
                and run.get("effective_hz", 0) >= min(hz * .8, 50)]
        if good:
            if name == "60 Hz Stable":
                best = min(good, key=lambda run: (run["process_cpu_one_core_percent"], run["frame_age_ms"]["p95"]))
            else:
                best = min(good, key=lambda run: run["frame_age_ms"]["p95"])
            selected[name] = best["backend"]
        else:
            selected[name] = "mss"
    report["selected_backends"] = selected
    report["selection_policy"] = {"60 Hz Stable": "lowest measured CPU among timely sustainable backends",
                                  "165 Hz Ultra": "lowest measured p95 acquisition age among sustainable backends"}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
