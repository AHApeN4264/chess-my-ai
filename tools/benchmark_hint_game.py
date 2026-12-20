import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.benchmark_local_game import request
from screen_autoplay import ScreenAutoPlayer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=100)
    parser.add_argument("--output", default="reports/oct11_hint.json")
    args = parser.parse_args()
    path = Path(args.output)
    sandbox = path.parent / "hint_lab"
    sandbox.mkdir(parents=True, exist_ok=True)
    os.environ["CHESS_ELO_DIR"] = str(sandbox / "elo")
    os.environ["CHESS_NATIVE_ADAPTER"] = "1"
    os.environ["CHESS_NATIVE_GAME"] = "default"
    stream = path.with_suffix(".log").open("w", encoding="utf-8")
    errors = []
    def log(message):
        stream.write(str(message) + "\n")
        stream.flush()
        if "[ERROR]" in str(message):
            errors.append(str(message))
    player = ScreenAutoPlayer(side="white", engine_mode="stockfish", realtime_profile="165 Hz Ultra",
                              stockfish_path=str(Path("stockfish/stockfish-windows-x86-64-universal.exe").resolve()),
                              stockfish_threads=2, stockfish_hash_mb=64, vision_backend="builtin",
                              left=291, top=505, size=900, hint_mode=True, auto_new_game=False,
                              ollama_mode="off", human_clicks=False, stealth=False, think_spread=False, log=log)
    for name in ("_status_path", "_geometry_cache_path", "_resume_state_path", "_resume_visual_path",
                 "_template_bank_path", "_recognizer_cache_path"):
        old = getattr(player, name, None)
        if old is not None:
            setattr(player, name, sandbox / Path(old).name)
    player._hint_path = lambda: sandbox / "hint.json"
    player._restore_attempted = False
    started = time.perf_counter()
    publications = []
    def run():
        try:
            player.run()
        except Exception as exc:
            errors.append(repr(exc))
    request("/api/new_game", "default", {"time_control_ms": 0})
    request("/api/auto_opponent", "default", {"action": "arm", "color": "black", "depth": 5, "movetime": 100})
    worker = threading.Thread(target=run)
    worker.start()
    last = None
    try:
        while worker.is_alive() and time.perf_counter() - started < args.seconds:
            try:
                payload = json.loads((sandbox / "hint.json").read_text(encoding="utf-8"))
                key = (payload.get("fen"), payload.get("uci"))
                if payload.get("uci") and key != last:
                    publications.append({"elapsed_s": time.perf_counter() - started, **payload})
                    last = key
                    path.write_text(json.dumps({"publications": publications, "clicks": player._clicks, "state": player.state}, indent=2), encoding="utf-8")
            except (OSError, ValueError):
                pass
            time.sleep(.03)
    finally:
        player.request_stop("hint-benchmark-complete")
        worker.join(timeout=10)
        stats = player._broker.grab_stats() if getattr(player, "_broker", None) else {}
        path.write_text(json.dumps({"publications": publications, "clicks": player._clicks,
                                  "worker_alive": worker.is_alive(), "errors": errors,
                                  "elapsed_s": time.perf_counter() - started, "capture": stats}, indent=2, default=str), encoding="utf-8")
        request("/api/auto_opponent", "default", {"action": "disarm"})
        player._close_stockfish()
        stream.close()


if __name__ == "__main__":
    main()
