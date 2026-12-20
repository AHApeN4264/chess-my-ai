"""Adjudicated analysis of max-length games (§25-26).

FIXED DETERMINISTIC RULE (declared upfront, identical for all candidates):
  teacher = v3_strong_1m, depth 12. Final position -> white-relative score
  W (cp) + material edge M (pawns, leader sign).
  W >= +300 and M >= +3  -> "white-winning"
  W <= -300 and M <= -3  -> "black-winning"
  otherwise              -> "drawn/unclear"

Official result is NEVER replaced: output shows official + adjudicated
side by side. Draws that are adjudicated one-sided are conversion-signal
statistics, not wins.

Usage: python -m tools.legacy.tools_adjudicate_v10 --report <arena json> [--report ...]
"""

import argparse
import glob
import json
import os
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from engine.search import Searcher, SearchLimits

VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900}


def material_cp(board):
    s = sum(v * (len(board.pieces(pt, True)) - len(board.pieces(pt, False)))
            for pt, v in VALUES.items())
    return s


def adjudicate(fen, searcher):
    board = chess.Board(fen)
    move, score, _pv = searcher.iterative_deepening(
        board.copy(stack=False), SearchLimits(depth=12), depth_cap=12)
    w = float(score) if board.turn == chess.WHITE else -float(score)
    m = material_cp(board)  # white-relative cp
    if w >= 300 and m >= 300:
        return "white-winning", w, m
    if w <= -300 and m <= -300:
        return "black-winning", w, m
    return "drawn/unclear", w, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", nargs="+", default=[])
    ap.add_argument("--teacher", default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    args = ap.parse_args()
    paths = args.report or sorted(glob.glob("reports/generation_v10_arena_*.json"))[-1:]
    teacher = FastNNUEEvaluator(args.teacher)
    searcher = Searcher(teacher)
    summary = {}
    for path in paths:
        rep = json.load(open(path, encoding="utf-8"))
        rows = []
        for g in rep["games"]:
            if g["result"] != "1/2-1/2-maxlength":
                continue
            verdict, w, m = adjudicate(g["fen_reached"], searcher)
            rows.append({"game": g["game"], "white": g["white"],
                         "black": g["black"], "official": g["result"],
                         "adjudicated": verdict,
                         "white_score_cp": round(w, 1),
                         "white_material_cp": m})
        key = os.path.basename(path)
        summary[key] = rows
        print(f"[adj] {key}: {len(rows)} maxlength games", flush=True)
        for r in rows:
            print(f"   game {r['game']} {r['white']}-{r['black']}: "
                  f"official={r['official']} adjudicated={r['adjudicated']} "
                  f"W={r['white_score_cp']} M={r['white_material_cp']}", flush=True)
    out = "reports/v10_adjudication_latest.json"
    json.dump(summary, open(out, "w", encoding="utf-8"), indent=2)
    print(f"[adj] saved {out} (analysis only -- official results unchanged)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
