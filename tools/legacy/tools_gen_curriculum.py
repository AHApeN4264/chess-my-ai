"""Curriculum dataset builder for V10 (§12-15): tactics / king-safety /
endgame / conversion / opening / quiet, with label validation (§7).

Chunked + resumable: skips FENs already present in OUT.
Row tags: curriculum=<cat>, quality=TRUSTED (rejects are counted, not stored).

Usage:
  python -m tools.legacy.tools_gen_curriculum --out data/v10_10m.jsonl --count 3000 \
      --teacher-depth 8 --teacher-time 120
"""

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from training.train_v8_3m_strong import (
    _label_board, random_position, classify_tactical,
    TACTICAL_SEEDS, ENDGAME_SEEDS,
)

MATE_SEEDS = [
    "7k/5Q2/7K/8/8/8/8/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "5rk1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
]

KING_SAFETY_SEEDS = [
    "r1bq1rk1/pppp1ppp/2n2n2/8/2B5/3P1N2/PPP2PPP/RNBQK2R w KQ - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/8/1bB5/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/8/8/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1",
]

ENDGAME_EXT = [
    "8/8/8/4k3/8/8/1P6/4K3 w - - 0 1",
    "8/5P1k/8/8/8/8/6K1/8 w - - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
    "8/8/8/8/8/1k6/1P6/1K6 w - - 0 1",
    "3qk3/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "8/1p6/8/8/8/8/1P4K1/k7 w - - 0 1",
]

CONVERSION_SEEDS = [
    "r1bqk2r/pppp1ppp/2n2n2/8/2B5/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "3qk3/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
]

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9}


def piece_count(board):
    return sum(len(board.pieces(pt, c))
               for pt in range(1, 7) for c in (True, False))


def stm_material(board):
    diff = sum(v * (len(board.pieces(pt, True)) - len(board.pieces(pt, False)))
               for pt, v in VALUES.items())
    return diff if board.turn == chess.WHITE else -diff


def king_shield(board, color):
    ksq = board.king(color)
    if ksq is None:
        return 0
    r = chess.square_rank(ksq)
    home = 0 if color == chess.WHITE else 7
    pawns = 0
    for f in range(max(0, chess.square_file(ksq) - 1),
                   min(8, chess.square_file(ksq) + 2)):
        for rr in (list(range(r, home - 1, -1)) if color == chess.WHITE
                   else list(range(r, home + 1))):
            p = board.piece_at(chess.square(f, rr))
            if p and p.piece_type == chess.PAWN and p.color == color:
                pawns += 1
                break
    return pawns


def gen_candidates(cat, n, rng):
    out = []
    if cat == "mate":
        out = [chess.Board(f) for f in MATE_SEEDS]
    elif cat == "tactical":
        out = [chess.Board(f) for f in TACTICAL_SEEDS]
    elif cat == "kingsafety":
        out = [chess.Board(f) for f in KING_SAFETY_SEEDS]
    elif cat == "endgame":
        out = [chess.Board(f) for f in list(ENDGAME_SEEDS) + ENDGAME_EXT]
    elif cat == "conversion":
        out = [chess.Board(f) for f in CONVERSION_SEEDS]
    while len(out) < n:
        if cat == "tactical":
            b = random_position(max_plies=90, tactical_bias=0.9)
        elif cat == "kingsafety":
            b = random_position(max_plies=80, tactical_bias=0.85)
            if not (b.is_check() or classify_tactical(b) >= 0.35
                    or king_shield(b, b.turn) <= 1):
                continue
        elif cat == "endgame":
            b = random_position(max_plies=150, tactical_bias=0.5)
            if piece_count(b) > 10:
                continue
        elif cat == "conversion":
            b = random_position(max_plies=110, tactical_bias=0.6)
            if stm_material(b) < 3:
                continue
        elif cat == "opening":
            b = random_position(max_plies=28, tactical_bias=0.3)
        else:  # quiet
            b = random_position(max_plies=100, tactical_bias=0.25)
            if classify_tactical(b) > 0.45:
                continue
        if b.is_game_over(claim_draw=True) and len(list(b.legal_moves)) == 0:
            pass  # terminal ok only if representable; validated later
        out.append(b)
    return out[:n]


def validate(row):
    """§7 label validation. Returns (ok, reason)."""
    try:
        board = chess.Board(row["fen"])
    except Exception:
        return False, "bad-fen"
    try:
        best = chess.Move.from_uci(row["best_move"])
    except Exception:
        return False, "bad-move"
    if best not in board.legal_moves:
        return False, "illegal-best"
    v = float(row["value"])
    if not (-1.0 <= v <= 1.0):
        return False, "value-range"
    mt = float(row.get("mate_target", 0.5))
    if mt not in (0.0, 0.5, 1.0):
        return False, "mate-convention"
    for uci, _s in row.get("alternatives", [])[:6]:
        try:
            if chess.Move.from_uci(uci) not in board.legal_moves:
                return False, "illegal-alt"
        except Exception:
            return False, "bad-alt"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--mix", default="tactical:20,mate:5,kingsafety:15,endgame:20,conversion:15,opening:15,quiet:10")
    ap.add_argument("--teacher", default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    ap.add_argument("--teacher-depth", type=int, default=8)
    ap.add_argument("--teacher-time", type=int, default=120)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    random.seed(args.seed)

    mix = {}
    for chunk in args.mix.split(","):
        k, w = chunk.split(":")
        mix[k.strip()] = float(w)
    tot = sum(mix.values())
    plan = {k: max(1, int(args.count * w / tot)) for k, w in mix.items()}

    have = set()
    if os.path.isfile(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    have.add(json.loads(line)["fen"])
                except Exception:
                    pass
    print(f"[cur] have={len(have)} plan={plan}", flush=True)
    teacher = FastNNUEEvaluator(args.teacher)

    jobs = []
    for cat, n in plan.items():
        for b in gen_candidates(cat, n, rng):
            if b.fen() not in have:
                jobs.append((cat, b))
    rng.shuffle(jobs)
    print(f"[cur] labeling {len(jobs)} fresh boards ...", flush=True)

    written, rejected, seen = 0, {}, set()

    def _one(job):
        cat, b = job
        try:
            row = _label_board(b, teacher, args.teacher_depth, args.teacher_time)
        except Exception:
            return None
        if row is None:
            return None
        ok, reason = validate(row)
        if not ok:
            return ("reject", reason)
        row["curriculum"] = cat
        row["quality"] = "TRUSTED"
        return ("ok", cat, row)

    with open(args.out, "a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(_one, jobs), 1):
                if res is None:
                    rejected["label-none"] = rejected.get("label-none", 0) + 1
                elif res[0] == "reject":
                    rejected[res[1]] = rejected.get(res[1], 0) + 1
                else:
                    _, cat, row = res
                    if row["fen"] in have or row["fen"] in seen:
                        rejected["duplicate"] = rejected.get("duplicate", 0) + 1
                    else:
                        seen.add(row["fen"])
                        out.write(json.dumps(row) + "\n")
                        written += 1
                if i % 500 == 0:
                    out.flush()
                    print(f"[cur] {i}/{len(jobs)} written={written}", flush=True)
    print(f"[cur] done written={written} rejected={rejected}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
