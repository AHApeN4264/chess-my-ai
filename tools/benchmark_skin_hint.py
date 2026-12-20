import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_autoplay import ScreenAutoPlayer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--backend", choices=("mss", "dxgi"), default="dxgi")
    args = parser.parse_args()
    path = Path(args.output)
    sandbox = path.with_suffix("")
    sandbox.mkdir(parents=True, exist_ok=True)
    os.environ["CHESS_ELO_DIR"] = str(sandbox / "elo")
    os.environ["CHESS_NATIVE_ADAPTER"] = "0"
    os.environ["CHESS_CAPTURE_BACKEND"] = args.backend
    stream = path.with_suffix(".log").open("w", encoding="utf-8")
    errors = []
    def log(message):
        stream.write(str(message) + "\n")
        stream.flush()
        if "[ERROR]" in str(message):
            errors.append(str(message))
    player = ScreenAutoPlayer(side="black", flipped=True, hint_mode=True, auto_new_game=False,
        engine_mode="stockfish", realtime_profile="165 Hz Ultra", vision_backend="builtin",
        stockfish_path=str(Path("stockfish/stockfish-windows-x86-64-universal.exe").resolve()),
        stockfish_threads=2, stockfish_hash_mb=64, ollama_mode="off", human_clicks=False,
        stealth=False, think_spread=False, log=log)
    for name in ("_status_path", "_geometry_cache_path", "_resume_state_path", "_resume_visual_path",
                 "_template_bank_path", "_recognizer_cache_path"):
        old = getattr(player, name, None)
        if old is not None:
            setattr(player, name, sandbox / Path(old).name)
    player._hint_path = lambda: sandbox / "hint.json"
    player._restore_attempted = False
    def run():
        try:
            player.run()
        except Exception as exc:
            errors.append(repr(exc))
    started = time.perf_counter()
    worker = threading.Thread(target=run)
    worker.start()
    publication = None
    while worker.is_alive() and time.perf_counter() - started < args.seconds:
        try:
            current = json.loads((sandbox / "hint.json").read_text(encoding="utf-8"))
            if current.get("uci"):
                publication = current
                break
        except (OSError, ValueError):
            pass
        time.sleep(.03)
    elapsed = time.perf_counter() - started
    broker = getattr(player, "_broker", None)
    if broker is not None:
        snapshot = broker.latest()
        if snapshot is not None:
            cv2.imwrite(str(sandbox / "last_capture.png"), snapshot.frame)
        broker.request_full_frame()
        snapshot = broker.wait_full_after(0, timeout=.3)
        if snapshot is not None:
            cv2.imwrite(str(sandbox / "full_capture.png"), snapshot.frame)
    player.request_stop("skin-browser-benchmark-complete")
    worker.join(10)
    player._close_stockfish()
    path.write_text(json.dumps({"elapsed_s": elapsed, "publication": publication,
        "fen": player.board.fen(), "clicks": player._clicks, "errors": errors,
        "worker_alive": worker.is_alive()}, indent=2), encoding="utf-8")
    stream.close()


if __name__ == "__main__":
    main()
