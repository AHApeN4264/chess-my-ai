"""Change-to-capture latency benchmark (real screen, honest numbers).

A small Tk marker window flips a 32x32 patch black/white at recorded
perf_counter timestamps. A FrameBroker watches the marker region and
reports when each flip is first visible in a delivered snapshot.

Reports Target / Display / Pump / Delivered / Unique + latency
p50/p90/p95/max over N transitions. Run STANDALONE only (never while
Auto Play owns the DXCam session).

Usage (venv):
    python tools/benchmark_change_latency.py [--transitions 200] [--dxcam]
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _marker_window(size=64, patch=32):
    import tkinter as tk
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    try:
        x = (root.winfo_screenwidth() - size) // 2
        y = (root.winfo_screenheight() - size) // 2
    except Exception:
        x, y = 200, 200
    root.geometry(f"{size}x{size}+{x}+{y}")
    canvas = tk.Canvas(root, width=size, height=size, highlightthickness=0,
                       borderwidth=0)
    canvas.pack()
    state = {"on": False, "rect": None, "flip_ns": 0}

    def draw():
        color = "white" if state["on"] else "black"
        if state["rect"] is None:
            m = (size - patch) // 2
            state["rect"] = canvas.create_rectangle(m, m, m + patch, m + patch,
                                                    fill=color, outline=color)
        else:
            canvas.itemconfig(state["rect"], fill=color, outline=color)
        canvas.update_idletasks()

    draw()
    return root, canvas, state, (x, y, size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transitions", type=int, default=200)
    parser.add_argument("--dxcam", action="store_true")
    parser.add_argument("--interval-ms", type=float, default=90.0)
    args = parser.parse_args()

    import numpy as np
    from screen_autoplay import FrameBroker

    root, canvas, state, (mx, my, msize) = _marker_window()
    stop = threading.Event()
    box = {"left": mx, "top": my, "width": msize, "height": msize}

    import mss as _mss

    _sct = _mss.MSS()
    _mon = _sct.monitors[0]

    def grab_full():
        return np.asarray(_sct.grab(dict(_mon)))

    def grab_box(b):
        return np.asarray(_sct.grab(dict(b)))

    broker = FrameBroker(grab_full, grab_box,
                         lambda: ((mx, my, msize), dict(box), (mx, my, msize)),
                         stop)
    broker._mon_shape = (int(_mon["height"]), int(_mon["width"]), 4)
    broker._mon_origin = (int(_mon.get("left", 0)), int(_mon.get("top", 0)))
    broker.realtime = True
    broker.target_capture_hz = 165
    if args.dxcam:
        broker.use_dxcam = True
    broker.ensure_running()
    time.sleep(0.5)
    try:
        display_hz = broker.display_refresh_hz()
    except Exception:
        display_hz = 0.0
    print(f"display_hz={display_hz:.0f} target=165 dxcam={bool(args.dxcam)}")



    latencies = []
    flips = 0
    deadline = time.perf_counter() + args.transitions * args.interval_ms / 1000 + 15
    last_key = None
    pending_flip_ns = None
    seq = 0
    seen = 0
    next_flip = time.perf_counter() + 0.5
    while seen < args.transitions and time.perf_counter() < deadline:
        now = time.perf_counter()
        if flips < args.transitions and now >= next_flip:
            state["on"] = not state["on"]
            color = "white" if state["on"] else "black"
            canvas.itemconfig(state["rect"], fill=color, outline=color)
            canvas.update()
            pending_flip_ns = time.perf_counter_ns()
            flips += 1
            next_flip = now + args.interval_ms / 1000
        root.update()
        snap = broker.wait_after(seq, timeout=0.02)
        if snap is None:
            continue
        seq = snap.capture_seq
        try:
            key = broker._thumb_key(snap.roi if snap.roi is not None else snap.frame)
        except Exception:
            key = None
        if key is not None and last_key is not None and key != last_key and pending_flip_ns:
            latencies.append((time.perf_counter_ns() - pending_flip_ns) / 1e6)
            seen += 1
            pending_flip_ns = None
        if key is not None:
            last_key = key
    stop.set()
    try:
        root.destroy()
    except Exception:
        pass
    try:
        broker._dxcam_stop(release=True)
    except Exception:
        pass
    stats = broker.grab_stats()
    print(f"snapshots={stats.get('delivered_total')} unique={stats.get('unique_total')} "
          f"pump_hz={stats.get('pump_hz')} delivered_hz={stats.get('fps')} "
          f"unique_hz={stats.get('unique_hz')} backends={stats.get('backends')}")
    if latencies:
        ordered = sorted(latencies)
        n = len(ordered)
        print(f"change-to-capture latency over {n} transitions (ms): "
              f"p50={ordered[n // 2]:.1f} p90={ordered[min(n - 1, int(n * 0.90))]:.1f} "
              f"p95={ordered[min(n - 1, int(n * 0.95))]:.1f} max={ordered[-1]:.1f}")
    else:
        print("no transitions observed (marker may have been covered)")


if __name__ == "__main__":
    main()
