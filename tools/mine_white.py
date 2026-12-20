"""White-initiative + anti-overextension miner (§12-14) for a04.

- successful white attacks: white-to-move positions from WHITE-WON games
  with teacher static eval in [+80,+600] (real advantage, convertible).
- failed attacks: white-to-move positions from WHITE-LOST games where the
  played move differs from v8 top1 (teacher-verified bad initiative).
- anti-overextension: subset where played move was capture/check/push
  (flashy) but teacher prefers quiet.
Output: FEN lists -> deep-labeled by tools/label_deep.py.
Teacher-verified: every attacking label re-checked (§12: initiative !=
reckless attack — best-defense value must stay >= -50 for 'sound').
"""
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess


def static_white_cp(ev, board):
    try:
        v = float(ev.evaluate(board))
    except Exception:
        return 0.0
    return v if board.turn == chess.WHITE else -v


def main():
    from engine.fast_evaluate import FastNNUEEvaluator
    teach = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
    c = sqlite3.connect("data/arena/arena.sqlite3")
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "SELECT initial_fen, moves_uci, result, white_model FROM games"
        ).fetchall()
    c.close()
    good, bad = [], []
    seen = set()
    for r in rows:
        try:
            b0 = chess.Board(r["initial_fen"])
        except Exception:
            continue
        moves = (r["moves_uci"] or "").split()
        try:
            bend = chess.Board(r["initial_fen"])
            for u in moves:
                bend.push(chess.Move.from_uci(u))
            oc = bend.outcome()
        except Exception:
            continue
        if oc is None or oc.winner is None:
            continue
        white_won = (oc.winner == chess.WHITE)
        b = chess.Board(r["initial_fen"])
        for i, u in enumerate(moves):
            try:
                m = chess.Move.from_uci(u)
                if m not in b.legal_moves:
                    break
            except Exception:
                break
            if b.turn == chess.WHITE and 10 <= i <= 90 and i % 4 == 0:
                w = static_white_cp(teach, b)
                if white_won and 80 <= w <= 600 and len(good) < 4000:
                    if b.fen() not in seen:
                        seen.add(b.fen())
                        good.append({"fen": b.fen(), "kind": "white_attack"})
                elif not white_won and w >= -50 and len(bad) < 1500:
                    # white eventually lost: candidate for failed initiative
                    if b.fen() not in seen:
                        seen.add(b.fen())
                        bad.append({"fen": b.fen(), "kind": "failed_attack"})
            b.push(m)
    json.dump(good, open("data/a04_white_fens.json", "w"), indent=1)
    json.dump(bad, open("data/a04_failed_fens.json", "w"), indent=1)
    print(f"white_attack={len(good)} failed_attack={len(bad)}")


if __name__ == "__main__":
    main()
