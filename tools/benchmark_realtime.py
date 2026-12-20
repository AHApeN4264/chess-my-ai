import argparse
import json
import random
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screen_autoplay import summary
from screen_autoplay import ScreenAutoPlayer


def request(route, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8766" + route, data=data), timeout=2) as response:
        return json.loads(response.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=int, default=None)
    parser.add_argument("--top", type=int, default=None)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--max-seconds", type=int, default=180)
    parser.add_argument("--output", default="reports/realtime_physical.json")
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--startup", action="store_true")
    parser.add_argument("--mode", choices=("clicks", "drag"), default="clicks")
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log").open("w", encoding="utf-8")

    def write(message):
        log.write(str(message) + "\n")
        log.flush()
        if "[realtime]" in str(message) or "GAME OVER" in str(message):
            print(message, flush=True)

    request("/reset", {})
    before = request("/state")
    player = ScreenAutoPlayer(side="white", engine_mode="stockfish",
                              stockfish_path=str(Path("stockfish/stockfish-windows-x86-64-universal.exe").resolve()),
                              stockfish_threads=2, stockfish_hash_mb=64,
                              flipped=False, left=args.left, top=args.top, size=args.size,
                              auto_new_game=False, ollama_mode="off", human_clicks=False,
                              stealth=False, think_spread=False, click_mode=args.mode, log=write)
    sandbox = out.parent / "realtime_lab"
    sandbox.mkdir(exist_ok=True)
    for name in ("_status_path", "_geometry_cache_path", "_resume_state_path", "_resume_visual_path",
                 "_template_bank_path", "_recognizer_cache_path"):
        old = getattr(player, name, None)
        if old is not None:
            setattr(player, name, sandbox / Path(old).name)
    player._restore_attempted = False
    result, error = [None], []

    def run():
        try:
            if args.startup:
                result[0] = player.run()
            else:
                player._screen_state_verified = True
                player._turn_uncertain = False
                result[0] = player._run_realtime()
        except Exception:
            error.append(traceback.format_exc())
            write(error[-1])

    worker = threading.Thread(target=run, name="benchmark-player")
    worker.start()
    started = time.perf_counter()
    rng = random.Random(args.seed)
    game_over_seen = False
    try:
        while worker.is_alive() and time.perf_counter() - started < args.max_seconds:
            state = request("/state")
            live = chess.Board(state["fen"])
            if live.is_game_over():
                game_over_seen = True
                break
            controller = getattr(player, "_realtime_controller", None)
            own_count = len(controller.ledger.turns) if controller is not None else 0
            if own_count >= args.cycles:
                player.request_stop("benchmark-cycles-complete")
                break
            if not live.is_game_over() and live.turn == chess.BLACK and player.board.fen() == live.fen():
                moves = sorted(live.legal_moves, key=lambda move: move.uci())
                move = rng.choice(moves)
                request("/opponent", {"move": move.uci()})
            if player.stop_event.wait(0.05):
                break
    finally:


        try:
            drain_until = time.perf_counter() + 10.0
            while time.perf_counter() < drain_until and worker.is_alive():
                try:
                    probe = request("/state")
                except Exception:
                    break
                try:
                    if player.board.fen() == probe["fen"]:
                        if probe.get("result", "*") != "*":
                            worker.join(timeout=3)
                        break
                except Exception:
                    break
                if player.stop_event.wait(0.05):
                    break
        except Exception:
            pass
        player.request_stop("benchmark-end")
        worker.join(timeout=8)
        controller = getattr(player, "_realtime_controller", None)
        report = controller.ledger.report() if controller is not None else {}
        final = request("/state")
        external = []
        own = [event for event in final["events"][len(before["events"]):] if event["source"] == "physical-input"]
        opponents = [event for event in final["events"][len(before["events"]):] if event["source"] == "opponent"]
        for row, event in zip(report.get("turns", []), own):
            earlier = [reply for reply in opponents if reply["requested_ns"] < event["requested_ns"]]
            if earlier:
                external.append((row["confirmed_ns"] - earlier[-1]["requested_ns"]) / 1e6)
        turn_moves = [row.get("move") for row in report.get("turns", [])]
        duplicates = sum(1 for first, second in zip(turn_moves, turn_moves[1:]) if first == second)
        try:
            elapsed_s = time.perf_counter() - started
            processed_hz = (float(getattr(controller, "frames_processed", 0) or 0) / elapsed_s
                            if controller is not None else 0.0)
        except Exception:
            elapsed_s, processed_hz = time.perf_counter() - started, 0.0
        report.update(environment="Windows physical DXCam/MSS ROI + Win32 input + local rendered board",
                      startup_exercised=args.startup, elapsed_s=elapsed_s,
                      runtime_return=result[0], errors=error, worker_alive=worker.is_alive(),
                      wrong_inputs=final["wrong_inputs"] - before["wrong_inputs"],
                      physical_moves=len(own), opponent_moves=len(opponents),
                      duplicate_inputs=duplicates,
                      pending_reuses=sum(1 for row in report.get("turns", [])
                                         if row.get("pending_reused")),
                      recoveries=controller.recoveries if controller else None,
                      recovery_durations_ms=(controller.recovery_durations_ms
                                             if controller is not None else []),
                      frames_processed=(getattr(controller, "frames_processed", 0)
                                        if controller is not None else 0),
                      processed_hz=round(processed_hz, 1),
                      capture=controller.broker.grab_stats() if controller else {},
                      external_request_to_confirmation_ms=summary(external),
                      full_game=chess.Board(final["fen"]).is_game_over(),
                      game_complete=bool(game_over_seen or chess.Board(final["fen"]).is_game_over()),
                      plies=len(final.get("events", [])),
                      game_result=final["result"],
                      final_fen=final["fen"], controller_fen=player.board.fen())
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: report[key] for key in ("physical_moves", "opponent_moves", "wrong_inputs",
                          "recoveries", "runtime_return", "errors", "full_game", "game_result",
                          "external_request_to_confirmation_ms", "capture")}), flush=True)
        player._close_stockfish()
        player.sct.close()
        log.close()


if __name__ == "__main__":
    main()
