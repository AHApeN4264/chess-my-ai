import argparse
import json
import os
import random
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_autoplay import PROFILES, summary
from screen_autoplay import ScreenAutoPlayer, RealtimeController


def request(route, game_id, payload=None):
    if payload is None:
        url = "http://127.0.0.1:5000" + route + "?game_id=" + game_id
        data = None
    else:
        url = "http://127.0.0.1:5000" + route
        data = json.dumps({**payload, "game_id": game_id}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data,
                                  headers={"Content-Type": "application/json"}), timeout=3) as response:
        return json.loads(response.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-id", default="game_2")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="165 Hz Ultra")
    parser.add_argument("--side", choices=("white", "black"), default="white")
    parser.add_argument("--flipped", action="store_true")
    parser.add_argument("--left", type=int, default=291)
    parser.add_argument("--top", type=int, default=505)
    parser.add_argument("--size", type=int, default=900)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--output", default="reports/local_ultra.json")
    parser.add_argument("--max-turns", type=int, default=0)
    parser.add_argument("--seed", type=int, default=105)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--stall-seconds", type=float, default=8)
    parser.add_argument("--capture-backend", choices=("mss", "dxgi"))
    parser.add_argument("--site-opponent", action="store_true")
    parser.add_argument("--setup-window", action="store_true",
                        help="position/foreground the board browser window automatically (test mode)")
    parser.add_argument("--window-title", default="ChessNNUE")
    parser.add_argument("--window-rect", default="1400,200,900,1000",
                        help="left,top,width,height for the board window")
    args = parser.parse_args()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["CHESS_ELO_DIR"] = str(path.parent / "local_game_lab" / "elo")
    os.environ["CHESS_NATIVE_ADAPTER"] = "1"
    os.environ["CHESS_NATIVE_GAME"] = args.game_id
    log = path.with_suffix(".log").open("w", encoding="utf-8")

    def write(message):
        log.write(str(message) + "\n")
        log.flush()
        if "[realtime]" in str(message):
            print(message, flush=True)
        if "[realtime] verify rejection " in str(message):
            import numpy as np
            current_controller = getattr(player, "_realtime_controller", None)
            if current_controller is not None:
                tracker = current_controller.tracker
                features = current_controller._last_verification_features
                samples = {"atlas_" + label: np.stack(bank) for label, bank in tracker.atlas.items() if len(bank)}
                np.savez_compressed(path.with_suffix(".failure.npz"), pixels=features.pixels,
                    texture=features.texture, backgrounds=features.backgrounds,
                    baseline_pixels=tracker.baseline.pixels, baseline_texture=tracker.baseline.texture,
                    baseline_backgrounds=tracker.baseline.backgrounds, fen=tracker.board.fen(),
                    geometry=tracker.geometry, empty_threshold=tracker.empty_threshold, **samples)

    if args.setup_window:
        try:
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from window_setup import setup_board_window
            rect = tuple(int(v) for v in str(args.window_rect).split(","))
            _hwnd, _ok, _msg = setup_board_window(args.window_title, rect)
            write(f"[harness-window] {_msg}")
            log.write(f"[harness-window] {_msg}\n")
            log.flush()
            if not _ok:
                print(f"window-setup-refused: {_msg}", flush=True)
                return
        except Exception as exc:
            write(f"[harness-window] setup error: {type(exc).__name__}: {exc}")
            return
    player = ScreenAutoPlayer(side=args.side, engine_mode="stockfish", realtime_profile=args.profile,
                              stockfish_path=str(Path("stockfish/stockfish-windows-x86-64-universal.exe").resolve()),
                              stockfish_threads=2, stockfish_hash_mb=64, vision_backend="builtin",
                              flipped=args.flipped, left=args.left, top=args.top, size=args.size,
                              auto_new_game=args.games > 1, ollama_mode="off", human_clicks=False,
                              stealth=False, think_spread=False, click_mode="clicks", log=write)
    sandbox = path.parent / "local_game_lab"
    sandbox.mkdir(exist_ok=True)
    for name in ("_status_path", "_geometry_cache_path", "_resume_state_path", "_resume_visual_path",
                 "_template_bank_path", "_recognizer_cache_path"):
        old = getattr(player, name, None)
        if old is not None:
            setattr(player, name, sandbox / Path(old).name)
    player._restore_attempted = False
    if args.capture_backend:
        def select_backend(controller):
            controller.broker.use_dxcam = args.capture_backend == "dxgi"
            return controller.broker.use_dxcam
        RealtimeController._select_capture_backend = select_backend
    result, errors = [None], []

    def run():
        try:
            result[0] = player.run()
        except Exception:
            errors.append(traceback.format_exc())
            write(errors[-1])

    request("/api/new_game", args.game_id, {"time_control_ms": 0})
    if args.site_opponent:
        request("/api/auto_opponent", args.game_id, {"action": "arm", "color": "black" if args.side == "white" else "white", "depth": 5, "movetime": 100})
    worker = threading.Thread(target=run, name="local-game-benchmark")
    worker.start()
    started, cpu = time.perf_counter(), time.process_time()
    rng = random.Random(args.seed)
    opponents = []
    completed_games = []
    completed_fen = None
    game_turn_offset = 0
    final = None
    last_progress = time.perf_counter()
    last_progress_key = None
    try:
        while worker.is_alive() and time.perf_counter() - started < args.seconds:
            final = request("/api/state", args.game_id)
            board = chess.Board(final["fen"])
            controller = getattr(player, "_realtime_controller", None)
            progress_key = (final["fen"], player.board.fen(), len(controller.ledger.turns) if controller else 0)
            if progress_key != last_progress_key:
                last_progress_key = progress_key
                last_progress = time.perf_counter()
            elif args.stall_seconds > 0 and time.perf_counter() - last_progress > args.stall_seconds:
                errors.append("controller-stall")
                break
            if board.is_game_over() and player.board.fen() == board.fen() and final["fen"] != completed_fen:
                game_board = chess.Board()
                expected = []
                for san in final["move_history"]:
                    game_move = game_board.parse_san(san)
                    if game_board.turn == (args.side == "white"):
                        expected.append(game_move.uci())
                    game_board.push(game_move)
                rows = list(controller.ledger.turns)[game_turn_offset:]
                agrees = (game_board.fen() == board.fen()
                          and [row["move"] for row in rows] == expected)
                completed_games.append({"state": final, "turns": rows, "lineage_agrees": agrees})
                game_turn_offset += len(rows)
                completed_fen = final["fen"]
                if len(completed_games) >= args.games:
                    player.request_stop("benchmark-series-complete")
                    break
            if args.max_turns and controller and len(controller.ledger.turns) >= args.max_turns:
                break
            if not args.site_opponent and not board.is_game_over() and board.turn != (args.side == "white"):
                synced = controller is not None and player.board.fen() == board.fen()
                if synced:
                    moves = sorted(board.legal_moves, key=lambda move: move.uci())
                    move = rng.choice(moves)
                    t0 = time.perf_counter_ns()
                    response = request("/api/move", args.game_id, {"move": move.uci()})
                    if not response.get("success"):
                        raise RuntimeError("opponent-request-rejected")
                    after_reply = board.copy()
                    after_reply.push(move)
                    opponents.append({"move": move.uci(), "requested_ns": t0, "fen": board.fen(),
                                      "result_fen": after_reply.fen()})
            if player.stop_event.wait(.03):
                break
    except KeyboardInterrupt:
        player.request_stop("benchmark-interrupted")
    finally:
        try:
            drain_until = time.perf_counter() + 10.0
            while time.perf_counter() < drain_until and worker.is_alive():
                try:
                    probe = request("/api/state", args.game_id)
                except Exception:
                    break
                final = probe
                try:
                    if player.board.fen() == probe["fen"]:
                        if probe.get("is_game_over"):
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
        report = controller.save_report(path) if controller is not None else {}
        final = request("/api/state", args.game_id)
        if controller is not None and controller.tracker is not None:
            import numpy as np
            tracker = controller.tracker
            snapshot = controller.broker.latest()
            if snapshot is not None:
                from screen_autoplay import extract_roi
                features = extract_roi(snapshot.roi, tracker.flipped)
                samples = {"atlas_" + label: np.stack(bank) for label, bank in tracker.atlas.items() if len(bank)}
                np.savez_compressed(path.with_suffix(".npz"), pixels=features.pixels,
                    texture=features.texture, backgrounds=features.backgrounds,
                    baseline_pixels=tracker.baseline.pixels, baseline_texture=tracker.baseline.texture,
                    baseline_backgrounds=tracker.baseline.backgrounds, fen=tracker.board.fen(),
                    geometry=tracker.geometry, empty_threshold=tracker.empty_threshold, **samples)
        external, to_input = [], []
        for row in report.get("turns", []):
            earlier = [reply for reply in opponents if reply["requested_ns"] < row["input_started_ns"]
                       and reply.get("result_fen") == row.get("fen_before")]
            if earlier:
                external.append((row["confirmed_ns"] - earlier[-1]["requested_ns"]) / 1e6)
                to_input.append((row["input_started_ns"] - earlier[-1]["requested_ns"]) / 1e6)
        elapsed = time.perf_counter() - started
        turn_moves = [row.get("move") for row in report.get("turns", [])]
        history_board = chess.Board()
        expected_own = []
        for san in final.get("move_history", []):
            move = history_board.parse_san(san)
            if history_board.turn == (args.side == "white"):
                expected_own.append(move.uci())
            history_board.push(move)
        lineage_agrees = history_board.fen() == final["fen"] == player.board.fen()
        input_sequence_agrees = turn_moves == expected_own
        if args.games > 1:
            expected_own = []
            offset = 0
            for game in completed_games:
                replay = chess.Board()
                game_expected = []
                for san in game["state"]["move_history"]:
                    historical_move = replay.parse_san(san)
                    if replay.turn == (args.side == "white"):
                        game_expected.append(historical_move.uci())
                    replay.push(historical_move)
                rows = report["turns"][offset:offset + len(game_expected)]
                game["turns"] = rows
                game["lineage_agrees"] = (replay.fen() == game["state"]["fen"]
                    and replay.is_game_over() and [row["move"] for row in rows] == game_expected)
                offset += len(game_expected)
                expected_own.extend(game_expected)
            lineage_agrees = (bool(completed_games) and all(game["lineage_agrees"] for game in completed_games)
                              and final["fen"] == player.board.fen())
            input_sequence_agrees = turn_moves == expected_own
        completed = bool(final["is_game_over"] and lineage_agrees and input_sequence_agrees
                         and not errors and not worker.is_alive()
                         and (args.games == 1 or len(completed_games) == args.games))
        rec_durations = report.get("recovery_durations_ms", {}) or {}
        report.update(url="http://127.0.0.1:5000/", game_id=args.game_id,
                      profile_name=args.profile, side=args.side, elapsed_s=elapsed,
                      capture_backend_override=args.capture_backend,
                      process_cpu_one_core_percent=(time.process_time() - cpu) / elapsed * 100,
                      runtime_return=result[0], errors=errors, worker_alive=worker.is_alive(),
                      own_confirmed=len(report.get("turns", [])), opponent_requests=opponents,
                      external_request_to_confirmation_ms=summary(external),
                      external_request_to_input_ms=summary(to_input),
                      server_game_over=bool(final["is_game_over"]),
                      full_game=completed, game_complete=completed,
                      lineage_agrees=lineage_agrees, input_sequence_agrees=input_sequence_agrees,
                      expected_own_moves=expected_own,
                      plies=len(final.get("move_history", [])),
                      server_wrong_inputs=final.get("wrong_inputs"),
                      recovery_count=report.get("recoveries"),
                      max_recovery_duration_ms=(rec_durations.get("max") if isinstance(rec_durations, dict) else None),
                      termination=final.get("termination"),
                      requested_games=args.games, completed_games=completed_games,
                      total_plies=(sum(len(game["state"]["move_history"]) for game in completed_games)
                                   if args.games > 1 else len(final["move_history"])),
                      move_history=final["move_history"], final_fen=final["fen"], controller_fen=player.board.fen())
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: report[key] for key in ("own_confirmed", "full_game", "runtime_return", "errors",
                                                      "final_fen", "controller_fen")}), flush=True)
        player._close_stockfish()
        player.sct.close()
        log.close()


if __name__ == "__main__":
    main()
