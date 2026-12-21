import json
import os
import subprocess
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from analysis.move_reviewer import _evaluate


def load_game(source):
    if isinstance(source, dict):
        data = source
        path = None
    else:
        path = Path(source)
        data = None
    if path is not None and path.suffix.lower() == ".pgn":
        with path.open(encoding="utf-8-sig") as stream:
            game = chess.pgn.read_game(stream)
        if game is None or game.errors:
            raise ValueError("PGN не удалось прочитать полностью")
        return game.board().fen(), [{"uci": m.uci()} for m in game.mainline_moves()], dict(game.headers)
    if data is None:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Выберите запись конкретной партии")
    moves = data.get("moves") or []
    if any(not isinstance(m, dict) or not m.get("uci") for m in moves):
        raise ValueError("В записи отсутствуют координаты ходов")
    return data.get("start_fen") or chess.STARTING_FEN, moves, data


def analyse_game(source, executable, destination, progress=lambda *_: None):
    start, moves, metadata = load_game(source)
    board = chess.Board(start)
    if not moves:
        raise ValueError("В партии нет ходов")
    positions = []
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with chess.engine.SimpleEngine.popen_uci(str(executable), timeout=10, creationflags=flags) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        previous_after = ""
        for index, record in enumerate(moves):
            uci = str(record.get("uci") or "")
            try:
                move = chess.Move.from_uci(uci)
                before = str(record.get("fen_before") or "")
                if before:
                    board = chess.Board(before)
            except (ValueError, TypeError) as exc:
                positions.append({"uci": uci, "san": uci, "number": index // 2 + 1,
                                  "side": "white" if index % 2 == 0 else "black",
                                  "rating": 0, "category": "Unavailable",
                                  "detail": f"Запись позиции повреждена: {exc}",
                                  "verified": False, "fen": chess.STARTING_FEN})
                continue
            continuous = index == 0 or not before or board.fen() == previous_after
            if move not in board.legal_moves:
                positions.append({"fen": board.fen(), "uci": uci, "san": uci,
                                  "number": board.fullmove_number,
                                  "side": "white" if board.turn else "black",
                                  "rating": 0, "category": "Unavailable",
                                  "detail": "Ход нелегален в сохранённой позиции. "
                                            "Этот полуход исключён из оценки.",
                                  "verified": False, "continuity": False})
                previous_after = str(record.get("fen_after") or "")
                continue
            progress(index + 1, len(moves))
            review = _evaluate(engine, board.copy(stack=True), move)
            after = board.copy(stack=False)
            after.push(move)
            saved_after = str(record.get("fen_after") or "")
            after_match = not saved_after or after.board_fen() == chess.Board(saved_after).board_fen()
            if saved_after:
                after_match = after_match and after.turn == chess.Board(saved_after).turn
            source_warning = bool(record.get("continuity_warning"))
            hint_uci = str(record.get("hint_uci") or "")
            hint_san = ""
            try:
                hint_move = chess.Move.from_uci(hint_uci)
                if hint_move in board.legal_moves:
                    hint_san = board.san(hint_move)
            except ValueError:
                hint_uci = ""
            positions.append({
                "fen": board.fen(), "uci": uci, "san": str(record.get("san") or board.san(move)),
                "number": board.fullmove_number, "side": "white" if board.turn else "black",
                "best": review.best_uci, "line": review.better_line,
                "rating": review.rating, "category": review.category,
                "detail": review.detail, "verified": continuous and after_match and not source_warning,
                "continuity": continuous, "after_match": after_match,
                "source_warning": source_warning, "hint_uci": hint_uci,
                "hint_san": hint_san, "hint_score_cp": record.get("hint_score_cp"),
                "hint_depth": record.get("hint_depth")
            })
            previous_after = saved_after or after.fen()
            board = after
    payload = json.dumps({"moves": positions, "final": board.fen(),
                          "result": metadata.get("Result", metadata.get("result", "*")),
                          "white": metadata.get("White", "Белые"),
                          "black": metadata.get("Black", "Чёрные"),
                          "opponent": metadata.get("opponent"),
                          "player_elo": metadata.get("player_elo_after"),
                          "ai_side": metadata.get("ai_side"),
                          "status": metadata.get("status"),
                          "game_id": metadata.get("id")}, ensure_ascii=False)
    payload = payload.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    template = (Path(__file__).resolve().parents[1] / "gui" / "game_review.html").read_text(encoding="utf-8")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("__GAME_DATA__", payload), encoding="utf-8")
    return destination
