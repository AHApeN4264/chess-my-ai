"""Persistent-capture backend comparison (read-only, never clicks).

Compares, on the SAME board ROI:
  A. MSS polling loop (current production path).
  B. DXCam background capture: camera.start(region, target_fps, video_mode)
     + get_latest_frame() consumer (persistent Desktop Duplication session,
     no per-frame create/destroy, no empty-poll counting as frames).

Writes reports/dxcam_bg.json. Run: python tools/benchmark_dxcam_bg.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROI = None


def detect_roi():
    import mss
    import numpy as np
    from screen_autoplay import ScreenBoardDetector
    import cv2
    with mss.MSS() as capture:
        mon = capture.monitors[0]
        full = np.asarray(capture.grab(mon))
    bgra = cv2.cvtColor(full[:, :, :3], cv2.COLOR_BGR2BGRA)
    geom = ScreenBoardDetector().find(bgra)
    if geom is None:
        return None
    return (geom.left, geom.top, geom.left + geom.size, geom.top + geom.size)


def bench_mss(roi, seconds, hz):
    import mss
    import numpy as np
    box = {"left": roi[0], "top": roi[1], "width": roi[2] - roi[0], "height": roi[3] - roi[1]}
    times, grabs = [], []
    period = 1.0 / hz
    due = time.perf_counter()
    cpu = time.process_time()
    started = time.perf_counter()
    with mss.MSS() as capture:
        while time.perf_counter() - started < seconds:
            t0 = time.perf_counter_ns()
            frame = np.asarray(capture.grab(box))
            t1 = time.perf_counter_ns()
            grabs.append((t1 - t0) / 1e6)
            times.append(t1)
            due += period
            wait = due - time.perf_counter_ns() / 1e9
            if wait > 0:
                time.sleep(wait)
            else:
                due = time.perf_counter_ns() / 1e9
    elapsed = time.perf_counter() - started
    return {"backend": "mss-poll", "frames": len(times),
            "effective_hz": (len(times) - 1) / ((times[-1] - times[0]) / 1e9),
            "grab_ms_p50": float(np.median(grabs)), "grab_ms_p95": float(np.percentile(grabs, 95)),
            "cpu_one_core_pct": (time.process_time() - cpu) / elapsed * 100,
            "elapsed_s": elapsed}


def bench_dxcam_bg(roi, seconds, hz):
    import dxcam
    import numpy as np
    camera = dxcam.create(output_color="BGR", backend="dxgi")
    old_handler = None
    try:
        camera.start(region=roi, target_fps=hz, video_mode=True)
        times, fresh = [], 0
        last = None
        cpu = time.process_time()
        started = time.perf_counter()
        while time.perf_counter() - started < seconds:
            frame = camera.get_latest_frame()
            now = time.perf_counter_ns()
            if frame is not None and not np.shares_memory(frame, frame):
                pass
            if frame is not None and (last is None or frame.ctypes.data != last):
                fresh += 1
                times.append(now)
                last = frame.ctypes.data
            time.sleep(0.001)
        elapsed = time.perf_counter() - started
        return {"backend": "dxcam-background", "fresh_frames": fresh,
                "effective_hz": (len(times) - 1) / ((times[-1] - times[0]) / 1e9) if len(times) > 1 else 0,
                "cpu_one_core_pct": (time.process_time() - cpu) / elapsed * 100,
                "elapsed_s": elapsed, "is_capturing": camera.is_capturing}
    finally:
        try:
            camera.stop()
        except Exception:
            pass
        try:
            camera.release()
        except Exception:
            pass


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--hz", type=int, default=165)
    parser.add_argument("--output", default="reports/dxcam_bg.json")
    args = parser.parse_args()
    roi = detect_roi()
    print("roi", roi, flush=True)
    report = {"roi": roi, "requested_hz": args.hz}
    if roi is None:
        report["error"] = "board not detected"
    else:
        report["mss"] = bench_mss(roi, args.seconds, args.hz)
        print("mss", json.dumps(report["mss"]), flush=True)
        try:
            report["dxcam"] = bench_dxcam_bg(roi, args.seconds, args.hz)
        except Exception as exc:
            report["dxcam"] = {"error": f"{type(exc).__name__}: {exc}"}
        print("dxcam", json.dumps(report["dxcam"]), flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
