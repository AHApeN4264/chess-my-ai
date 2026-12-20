"""Hard mining v2 for V10 (§17-18): failures with score deltas.

For every V10-to-move position in loss / max-length-draw games:
  position, old_move (what V10 played), teacher_move (reanalysis best),
  old_score, teacher_score, score_delta, reason/category.
Duplicates removed. Weak labels rejected by the curriculum validator.

Usage:
  python -m tools.legacy.tools_mine_v10 --report reports/generation_v10_arena_X.json \
      --data data/v10_10m.jsonl --max-rows 2500
  (defaults: latest arena report)
"""

import argparse
import glob
import json
import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from engine.search import Searcher, SearchLimits
from training.train_v8_3m_strong import _label_board
from tools.legacy.tools_gen_curriculum import validate


def cp_of(board, teacher):
    return float(teacher.evaluate(board))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="")
    ap.add_argument("--data", default=os.path.join("data", "v10_10m.jsonl"))
    ap.add_argument("--teacher", default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    ap.add_argument("--teacher-depth", type=int, default=10)
    ap.add_argument("--teacher-time", type=int, default=150)
    ap.add_argument("--max-rows", type=int, default=2500)
    args = ap.parse_args()

    rep_path = args.report or sorted(glob.glob("reports/generation_v10_arena_*.json"))[-1]
    rep = json.load(open(rep_path, encoding="utf-8"))
    teacher = FastNNUEEvaluator(args.teacher)
    searcher = Searcher(teacher)

    have = set()
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            try:
                have.add(json.loads(line)["fen"])
            except Exception:
                pass

    def v10_color(g):
        return chess.WHITE if g["white"] == "V10" else chess.BLACK

    # hardest first: losses, then slow wins, then maxlength draws
    def priority(g):
        v10_lost = ((g["white"] == "V10" and g["result"] == "0-1")
                    or (g["black"] == "V10" and g["result"] == "1-0"))
        if v10_lost and g["plies"] < 60:
            return 0
        if v10_lost:
            return 1
        if g["plies"] >= 140:
            return 2
        return 3

    games = sorted(rep["games"], key=priority)
    mined, cats, skipped = 0, {}, 0
    with open(args.data, "a", encoding="utf-8") as out:
        for g in games:
            if mined >= args.max_rows:
                break
            v10_lost = ((g["white"] == "V10" and g["result"] == "0-1")
                        or (g["black"] == "V10" and g["result"] == "1-0"))
            interesting = v10_lost or g["plies"] >= 140 or g["result"] == "1/2-1/2-maxlength"
            if not interesting:
                continue
            stride = 1 if v10_lost else 2
            if g["plies"] < 60 and v10_lost:
                cat = "KING_SAFETY/TATICAL_LOSS" if g["plies"] < 60 else "ENDGAME/CONVERSION_FAILURE"
            elif v10_lost:
                cat = "ENDGAME/CONVERSION_FAILURE"
            else:
                cat = "CONVERSION_MAXLENGTH"
            vc = v10_color(g)
            board = chess.Board(g["opening"])
            fens = [board.fen()]
            for u in g["moves"]:
                try:
                    board.push_uci(u)
                except Exception:
                    break
                fens.append(board.fen())
            # positions list aligns: fens[i] is position BEFORE moves[i]
            for i in range(0, len(g["moves"]), stride):
                if mined >= args.max_rows:
                    break
                pos = chess.Board(fens[i])
                if pos.turn != vc:
                    continue  # only V10-to-move: old_move is V10's error
                old_uci = g["moves"][i]
                try:
                    row = _label_board(pos, teacher, args.teacher_depth, args.teacher_time)
                except Exception:
                    continue
                if row is None or row["fen"] in have:
                    skipped += 1
                    continue
                ok, _reason = validate(row)
                if not ok:
                    skipped += 1
                    continue
                # delta: teacher best vs what V10 actually played
                try:
                    old_move = chess.Move.from_uci(old_uci)
                    assert old_move in pos.legal_moves
                    child_old = pos.copy(stack=False)
                    child_old.push(old_move)
                    old_score = -cp_of(child_old, teacher)  # STM-relative
                    t_best = chess.Move.from_uci(row["best_move"])
                    child_best = pos.copy(stack=False)
                    child_best.push(t_best)
                    teacher_score = -cp_of(child_best, teacher)
                    delta = float(np.tanh(teacher_score / 650.0)
                                  - np.tanh(old_score / 650.0))
                except Exception:
                    skipped += 1
                    continue
                # Skip positions where V10 already matched the teacher:
                # they teach nothing and bloat the hard set.
                if old_uci == row["best_move"] and abs(delta) < 0.05:
                    skipped += 1
                    continue
                row["curriculum"] = "hard"
                row["quality"] = "HARD"
                row["hard_category"] = cat
                row["hard_source"] = f"arena:{os.path.basename(rep_path)}:game{g['game']}:ply{i}"
                row["old_move"] = old_uci
                row["teacher_move"] = row["best_move"]
                row["old_score_cp"] = round(old_score, 1)
                row["teacher_score_cp"] = round(teacher_score, 1)
                row["score_delta"] = round(delta, 4)
                row["reason"] = cat
                out.write(json.dumps(row) + "\n")
                have.add(row["fen"])
                mined += 1
                cats[cat] = cats.get(cat, 0) + 1
    print(f"[mine-v10v2] mined={mined} cats={cats} skipped_match_or_bad={skipped}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
