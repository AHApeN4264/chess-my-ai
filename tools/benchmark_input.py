import argparse
import json
import sys
import time
from pathlib import Path

import chess
import mss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_autoplay import NativeInput, PyAutoInput, faststart_proof, hwnd_at_point, summary, extract_roi
from tools.benchmark_local_game import request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=int, required=True)
    parser.add_argument("--top", type=int, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--output", default="reports/input_ab.json")
    args = parser.parse_args()
    report = {"cycles_per_backend": args.cycles, "runs": [],
              "movement_measurement": "explicit positioning before production click method",
              "click_measurement": "production click method including its own positioning",
              "fixture_settle_s": .3, "total_includes_visible_source_selection_wait": True,
              "clock": "perf_counter_ns; input timings are API completion, not compositor presentation"}
    box = dict(left=args.left, top=args.top, width=args.size, height=args.size)
    source = (round(args.left + args.size * 4.5 / 8), round(args.top + args.size * 6.5 / 8))
    destination = (source[0], round(args.top + args.size * 4.5 / 8))
    native = NativeInput()
    for name, backend in (("SendInput", native), ("PyAutoGUI", PyAutoInput())):
        rows, errors = [], []
        with mss.MSS() as capture:
            for cycle in range(args.cycles):
                time.sleep(.3)
                request("/api/new_game", "game_2", {"time_control_ms": 0})
                deadline = time.perf_counter() + 2
                proven, votes = False, 0
                while time.perf_counter() < deadline:
                    roi = np.asarray(capture.grab(box))
                    votes = votes + 1 if faststart_proof(roi, False, "white") else 0
                    if votes >= 2:
                        proven = True
                        break
                    time.sleep(.02)
                if not proven:
                    errors.append({"cycle": cycle, "reason": "start-position-not-visible"})
                    break
                before = extract_roi(roi)
                identity = native.window_identity()
                if identity is None or any(hwnd_at_point(*point) != identity[0]
                                           for point in (source, destination)):
                    errors.append({"cycle": cycle, "reason": "foreground-guard-refused"})
                    break
                row = {"cycle": cycle, "backend": name}
                started = time.perf_counter_ns()
                for label, point in (("source", source), ("destination", destination)):
                    if native.window_identity() != identity:
                        raise RuntimeError("foreground-changed")
                    t0 = time.perf_counter_ns()
                    if name == "SendInput":
                        native._send([native._move(*point)])
                    else:
                        backend.mouse.moveTo(*point, duration=0)
                    row[label + "_move_ms"] = (time.perf_counter_ns() - t0) / 1e6
                    t0 = time.perf_counter_ns()
                    backend.click(*point)
                    row[label + "_click_ms"] = (time.perf_counter_ns() - t0) / 1e6
                    if label == "source":
                        selected_at = time.perf_counter_ns()
                        selection_visible = False
                        deadline = time.perf_counter() + .25
                        while time.perf_counter() < deadline:
                            selected = extract_roi(np.asarray(capture.grab(box)))
                            if abs(float(selected.backgrounds[chess.E2] - before.backgrounds[chess.E2])) > 8:
                                selection_visible = True
                                break
                        row["selection_wait_ms"] = (time.perf_counter_ns() - selected_at) / 1e6
                        if not selection_visible:
                            errors.append({"cycle": cycle, "reason": "source-selection-not-visible"})
                            break
                if errors:
                    break
                row["input_total_ms"] = (time.perf_counter_ns() - started) / 1e6
                expected = chess.Board()
                expected.push_uci("e2e4")
                verified = False
                deadline = time.perf_counter() + 2
                while time.perf_counter() < deadline:
                    state = request("/api/state", "game_2")
                    if state["fen"] == expected.fen() and state["move_history"] == ["e4"]:
                        verified = True
                        break
                    time.sleep(.01)
                row["verified"] = verified
                row["input_to_server_confirmation_ms"] = (time.perf_counter_ns() - started) / 1e6
                rows.append(row)
                if not verified:
                    errors.append({"cycle": cycle, "reason": "physical-move-not-confirmed"})
                    break
        result = {"backend": name, "cycles": rows, "errors": errors,
                  "successful": sum(row["verified"] for row in rows),
                  "stages": {key: summary([row[key] for row in rows]) for key in
                             ("source_move_ms", "destination_move_ms", "source_click_ms",
                              "destination_click_ms", "selection_wait_ms", "input_total_ms", "input_to_server_confirmation_ms")}}
        report["runs"].append(result)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: result[key] for key in ("backend", "successful", "errors", "stages")}), flush=True)
        if errors:
            break


if __name__ == "__main__":
    main()
