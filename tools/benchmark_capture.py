import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import mss
import numpy as np
from PIL import ImageGrab


def percentiles(values):
    data = np.asarray(values, dtype=float)
    if not data.size:
        return {"count": 0}
    return {"count": len(data), "median": float(np.median(data)),
            "p90": float(np.percentile(data, 90)),
            "p95": float(np.percentile(data, 95)), "max": float(data.max())}


def benchmark(grab, duration, paced=False):
    samples, ages, timestamps = [], [], []
    start = time.perf_counter_ns()
    end = start + int(duration * 1e9)
    due = start
    missed = 0
    while time.perf_counter_ns() < end:
        t0 = time.perf_counter_ns()
        frame = grab()
        t1 = time.perf_counter_ns()
        if frame is None or frame.shape[:2] != (640, 640):
            raise RuntimeError("invalid-capture")
        samples.append((t1 - t0) / 1e6)
        timestamps.append(t1)
        ages.append((time.perf_counter_ns() - t0) / 1e6)
        if paced:
            due += round(1e9 / 60)
            now = time.perf_counter_ns()
            if now > due:
                missed += int((now - due) // round(1e9 / 60))
                due = max(due, now)
            remaining = (due - time.perf_counter_ns()) / 1e9
            if remaining > 0:
                time.sleep(remaining)
    span = (timestamps[-1] - timestamps[0]) / 1e9
    return {"duration_s": (time.perf_counter_ns() - start) / 1e9,
            "effective_fps": (len(samples) - 1) / span,
            "capture_ms": percentiles(samples), "frame_age_ms": percentiles(ages),
            "missed_intervals": missed, "paced": paced}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.5)
    parser.add_argument("--left", type=int, default=300)
    parser.add_argument("--top", type=int, default=150)
    parser.add_argument("--output", default="reports/realtime_capture.json")
    parser.add_argument("--broker", action="store_true",
                        help="broker-pipeline comparison: dxcam/mss x 60/165Hz")
    parser.add_argument("--broker-seconds", type=float, default=6.0)
    args = parser.parse_args()
    box = {"left": args.left, "top": args.top, "width": 640, "height": 640}
    bounds = (args.left, args.top, args.left + 640, args.top + 640)
    report = {"python": sys.version, "roi": box, "backends": {},
              "dxcam_available": importlib.util.find_spec("dxcam") is not None}

    def legacy():
        with mss.MSS() as capture:
            return np.array(capture.grab(box), dtype=np.uint8)

    with mss.MSS() as capture:
        variants = {"mss_per_call": legacy,
                    "mss_persistent": lambda: np.asarray(capture.grab(box)),
                    "pil": lambda: np.asarray(ImageGrab.grab(bbox=bounds))}
        for name, grab in variants.items():
            try:
                report["backends"][name] = benchmark(grab, args.seconds)
            except Exception as exc:
                report["backends"][name] = {"error": str(exc)}
            print(json.dumps({name: report["backends"][name]}), flush=True)
        report["paced_mss"] = benchmark(variants["mss_persistent"], args.seconds, True)
    available = {k: v for k, v in report["backends"].items() if "error" not in v}
    report["selected"] = min(available, key=lambda k: available[k]["capture_ms"]["p95"])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected": report["selected"], "paced": report["paced_mss"]}))


def broker_scenario(use_dxcam, target_hz, seconds, box):
    import threading
    import sys as _sys2
    from pathlib import Path as _Path2
    _root = str(_Path2(__file__).resolve().parent.parent)
    if _root not in _sys2.path:
        _sys2.path.insert(0, _root)
    import screen_autoplay as rt
    stop = threading.Event()
    capture = mss.MSS()
    mon = capture.monitors[0]

    def grab_full():
        arr = np.asarray(capture.grab(mon))
        try:
            broker._mon_shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
            broker._mon_origin = (int(mon.get("left", 0)), int(mon.get("top", 0)))
        except Exception:
            pass
        return arr

    def grab_box(b):
        return np.asarray(capture.grab(b))

    geom = ((box["left"], box["top"], box["width"]),
            {"left": box["left"], "top": box["top"],
             "width": box["width"], "height": box["height"]},
            (box["left"], box["top"], box["width"]))
    broker = rt.FrameBroker(grab_full, grab_box,
                            lambda: geom, stop)
    broker.realtime = True
    broker.target_capture_hz = target_hz
    broker.use_dxcam = bool(use_dxcam)
    broker.ensure_running()
    deadline = time.perf_counter() + seconds
    seq, got, timeouts, stale, ages = 0, 0, 0, 0, []
    revs = set()
    last_rev = None
    repeats = 0
    while time.perf_counter() < deadline and not stop.is_set():
        snap = broker.wait_after(seq, 0.05)
        if snap is None or snap.capture_seq <= seq:
            timeouts += 1
            continue
        seq = snap.capture_seq
        got += 1
        try:
            ages.append(snap.age() * 1000.0)
            if snap.age() * 1000.0 > 100.0:
                stale += 1
        except Exception:
            pass
        try:
            rev = getattr(snap, "content_rev", None)
            if rev == last_rev:
                repeats += 1
            last_rev = rev
            revs.add(rev)
        except Exception:
            pass
    stats = {}
    try:
        stats = broker.grab_stats()
    except Exception:
        pass
    finally:
        stop.set()
        try:
            capture.close()
        except Exception:
            pass
    span = max(0.5, seconds)
    out = {"use_dxcam": bool(use_dxcam), "target_hz": target_hz,
           "consumed_fps": round(got / span, 1), "timeouts": timeouts,
           "stale_over_100ms": stale, "repeated_revs": repeats,
           "unique_revs": len([r for r in revs if r is not None]),
           "frame_age_ms": percentiles(ages) if ages else {"count": 0}}
    for key in ("delivered_hz", "published_hz", "content_revision_hz", "pump_hz",
                "display_hz", "delivered_total", "unique_total", "dxcam_restarts",
                "missed_intervals"):
        try:
            out["broker_" + key] = stats.get(key)
        except Exception:
            pass
    try:
        out["broker_backends"] = dict((stats.get("backends") or {}))
    except Exception:
        pass
    return out


if __name__ == "__main__":
    import sys as _sys
    _argv = [a for a in list(_sys.argv) if a != "--broker"]
    if "--broker" in list(_sys.argv):
        _p = argparse.ArgumentParser()
        _p.add_argument("--broker-seconds", type=float, default=6.0)
        _p.add_argument("--left", type=int, default=300)
        _p.add_argument("--top", type=int, default=150)
        _b, _ = _p.parse_known_args(_argv[1:])
        _box = {"left": _b.left, "top": _b.top, "width": 640, "height": 640}
        _report = {}
        for _dx in (False, True):
            for _hz in (60, 165):
                _name = f"{'dxcam' if _dx else 'mss'}@{_hz}"
                try:
                    _report[_name] = broker_scenario(_dx, _hz, _b.broker_seconds, _box)
                except Exception as _exc:
                    _report[_name] = {"error": f"{type(_exc).__name__}: {_exc}"}
                print(json.dumps({_name: _report[_name]}), flush=True)
        Path("reports").mkdir(parents=True, exist_ok=True)
        Path("reports/capture_broker_compare.json").write_text(
            json.dumps(_report, indent=2), encoding="utf-8")
    else:
        main()
