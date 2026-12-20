import os
import sys
import time
import argparse

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import chess
from config import BEST_MODEL_PATH, resolve_device
from engine.uci import UCIEngine
from engine.search import SearchLimits
from gui.web_server import list_available_models, resolve_model_file

UNICODE_PIECES = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
    ".": "·"
}

def print_board(board, flipped=False):
    print("\n    a b c d e f g h")
    print("  +-----------------+")
    ranks = range(8) if flipped else range(7, -1, -1)
    files = range(7, -1, -1) if flipped else range(8)

    for rank in ranks:
        row_str = f"{rank + 1} | "
        for file in files:
            sq = chess.square(file, rank)
            piece = board.piece_at(sq)
            sym = piece.symbol() if piece else "."
            row_str += UNICODE_PIECES.get(sym, sym) + " "
        row_str += f"| {rank + 1}"
        print(row_str)
    print("  +-----------------+")
    print("    a b c d e f g h\n")

def run_match_cli(white_model=BEST_MODEL_PATH, black_model=BEST_MODEL_PATH, depth=4, movetime=500, delay=0.5):
    w_path = resolve_model_file(white_model)
    b_path = resolve_model_file(black_model)

    w_engine = UCIEngine(model_path=w_path)
    b_engine = UCIEngine(model_path=b_path)

    w_name = os.path.basename(w_path)
    b_name = os.path.basename(b_path)

    board = chess.Board()

    print("==================================================")
    print("         ⚔ Chess AI - Матч: ИИ vs ИИ              ")
    print("==================================================")
    print(f" Белые : {w_name}")
    print(f" Чёрные: {b_name}")
    print(f" Глубина: {depth}, Время: {movetime} мс")
    print(" Для остановки нажмите Ctrl+C")
    print("==================================================")

    ply = 0
    try:
        while not board.is_game_over():
            ply += 1
            is_white = (board.turn == chess.WHITE)
            engine = w_engine if is_white else b_engine
            curr_name = w_name if is_white else b_name
            turn_str = "Белые" if is_white else "Чёрные"

            print(f"\n[Ход { (ply + 1) // 2 }] {turn_str} ({curr_name}) думает...")
            limits = SearchLimits(depth=depth, movetime=movetime)
            best_move, score, pv = engine.searcher.iterative_deepening(board, limits)
            if best_move is None:
                legal = list(board.legal_moves)
                if legal:
                    best_move = legal[0]

            if best_move is None:
                print("Нет доступных ходов.")
                break

            san = board.san(best_move)
            board.push(best_move)
            print(f"Ход: {san} ({best_move.uci()}) | Оценка: {score} cp")
            print_board(board)

            if delay > 0:
                time.sleep(delay)

        outcome = board.outcome()
        if outcome:
            print(f"\nМатч завершён: {outcome.result()} ({outcome.termination.name})")
        else:
            print("\nМатч окончен.")

    except KeyboardInterrupt:
        print("\nМатч остановлен пользователем.")

def run_cli_board(model_path=BEST_MODEL_PATH, player_color="white", depth=5, movetime=1000):
    m_path = resolve_model_file(model_path)
    engine = UCIEngine(model_path=m_path)
    board = chess.Board()
    user_color = chess.WHITE if player_color.lower() == "white" else chess.BLACK
    flipped = (user_color == chess.BLACK)

    print("==================================================")
    print("         ♞ Chess AI - Человек vs ИИ              ")
    print("==================================================")
    print(f" Модель ИИ: {os.path.basename(m_path)}")
    print(f" Ваш цвет : {'Белые' if user_color == chess.WHITE else 'Чёрные'}")
    print(" Команды: ")
    print("  - Ввод хода: e2e4, e4, Nf3, e7e8q")
    print("  - undo     : отменить последний ход")
    print("  - ai       : заставить ИИ сделать ход")
    print("  - flip     : перевернуть доску")
    print("  - fen      : вывести FEN")
    print("  - quit     : выйти")
    print("==================================================")

    while not board.is_game_over():
        print_board(board, flipped=flipped)
        turn_str = "Белые" if board.turn == chess.WHITE else "Чёрные"
        
        if board.is_check():
            print(">>> ШАХ! <<<")

        if board.turn == user_color:
            try:
                cmd = input(f"Ваш ход ({turn_str}) > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nВыход из игры.")
                return

            if not cmd:
                continue

            low_cmd = cmd.lower()
            if low_cmd in ("quit", "exit", "q"):
                print("Выход из игры.")
                return
            elif low_cmd == "flip":
                flipped = not flipped
                continue
            elif low_cmd == "fen":
                print(f"FEN: {board.fen()}")
                continue
            elif low_cmd == "undo":
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                    print("Отменено 2 полухода.")
                elif len(board.move_stack) == 1:
                    board.pop()
                    print("Отменен 1 полуход.")
                continue
            elif low_cmd == "ai":
                pass
            else:
                move = None
                try:
                    move = board.parse_san(cmd)
                except Exception:
                    try:
                        move = chess.Move.from_uci(cmd)
                        if move not in board.legal_moves:
                            move = None
                    except Exception:
                        move = None

                if move is None:
                    print(f"Недопустимый ход: '{cmd}'. Попробуйте снова (например, e4 или e2e4).")
                    continue

                board.push(move)
                if board.is_game_over():
                    break

                 
        print_board(board, flipped=flipped)
        print("ИИ думает...")
        limits = SearchLimits(depth=depth, movetime=movetime)
        best_move, score, pv = engine.searcher.iterative_deepening(board, limits)
        if best_move is None:
            legal = list(board.legal_moves)
            if legal:
                best_move = legal[0]

        if best_move is not None:
            san = board.san(best_move)
            board.push(best_move)
            print(f"ИИ сделал ход: {san} ({best_move.uci()}) [Оценка: {score} cp]")
        else:
            print("ИИ не смог найти ход.")
            break

    print_board(board, flipped=flipped)
    outcome = board.outcome()
    if outcome:
        print(f"\nИгра завершена: {outcome.result()} ({outcome.termination.name})")
    else:
        print("\nИгра окончена.")

def main_cli(argv=None):
    parser = argparse.ArgumentParser(description="Терминальная игра Chess AI")
    parser.add_argument("--match", action="store_true", help="Запустить матч ИИ vs ИИ")
    parser.add_argument("--model", type=str, default=BEST_MODEL_PATH, help="Модель для игры против игрока")
    parser.add_argument("--white-model", type=str, default=BEST_MODEL_PATH, help="Модель белых для матча")
    parser.add_argument("--black-model", type=str, default=BEST_MODEL_PATH, help="Модель чёрных для матча")
    parser.add_argument("--color", type=str, default="white", choices=["white", "black"], help="Цвет игрока")
    parser.add_argument("--depth", type=int, default=5, help="Глубина поиска")
    parser.add_argument("--time", type=int, default=500, help="Время на ход в мс")
    parser.add_argument("--delay", type=float, default=0.5, help="Задержка между ходами в матче (сек)")

    args = parser.parse_args(argv)

    if args.match:
        run_match_cli(
            white_model=args.white_model,
            black_model=args.black_model,
            depth=args.depth,
            movetime=args.time,
            delay=args.delay,
        )
    else:
        run_cli_board(
            model_path=args.model,
            player_color=args.color,
            depth=args.depth,
            movetime=args.time,
        )

if __name__ == "__main__":
    main_cli()
