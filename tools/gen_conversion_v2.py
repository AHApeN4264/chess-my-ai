"""Conversion dataset v2 (§31): winning material/endgame positions.

Categories: +piece, +exchange, +pawns, passed pawn, KQK, KRK, KQKR, KRPKR,
KPK, promotion races, avoid-perpetual/stalemate motifs. Labeled with the
strong-NN teacher (TEACHER_DEGRADED=true, no Stockfish on this machine).
Output: data/conversion_v2.jsonl (V8Dataset-compatible rows).
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
from concurrent.futures import ThreadPoolExecutor
from config import DATA_DIR, MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from training.train_v8_3m_strong import _label_board, save_rows

SEEDS = [
    # KQK / KRK basics
    "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
    "7k/5R2/6K1/8/8/8/8/8 w - - 0 1",
    "7k/8/6K1/5Q2/8/8/8/8 w - - 0 1",
    # queen up vs rook
    "3rk3/8/8/8/8/5Q2/5PPP/6K1 w - - 0 1",
    # rook + pawn vs rook
    "6k1/8/6K1/8/8/8/5PR1/6r1 w - - 0 1",
    # KPK outside passed pawn
    "8/8/8/4k3/8/8/1P6/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/1p6/4K3 b - - 0 1",
    # promotion race
    "8/5P1k/8/8/8/8/6K1/8 w - - 0 1",
    # +exchange middlegame-ish
    "r3k2r/pppq1ppp/2n5/3p4/3P4/2N5/PPPQ1PPP/R3K2R w KQkq - 0 1",
    # avoid stalemate motif (queen vs bare king, wrong corner risk)
    "7k/8/6K1/8/8/8/8/7Q w - - 0 1",
    # avoid perpetual: queen up, exposed king
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
]


def random_material_up(rng):
    """Random legal-ish position where STM is up material (for conversion)."""
    for _ in range(30):
        b = chess.Board(None)
        # kings
        wk = rng.choice(list(chess.SQUARES))
        bk = rng.choice([s for s in chess.SQUARES
                         if chess.square_distance(s, wk) > 2])
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        # white extra: queen or rook + pawns; black minor
        for pt in (chess.QUEEN, chess.ROOK, chess.PAWN, chess.PAWN,
                   chess.KNIGHT):
            sqs = [s for s in chess.SQUARES if b.piece_at(s) is None]
            if not sqs:
                break
            b.set_piece_at(rng.choice(sqs),
                           chess.Piece(pt, chess.WHITE if rng.random() < 0.8
                                       else chess.BLACK))
        b.turn = chess.WHITE if rng.random() < 0.5 else chess.BLACK
        if b.is_valid() and not b.is_game_over():
            return b
    return chess.Board()


def main(count=1500, seed=31, depth=6, time_ms=60, workers=6):
    rng = random.Random(seed)
    teacher = FastNNUEEvaluator(os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    boards = [chess.Board(f) for f in SEEDS]
    while len(boards) < count:
        boards.append(random_material_up(rng))
    boards = boards[:count]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_label_board, b, teacher, depth, time_ms)
                for b in boards]
        for i, f in enumerate(futs, 1):
            try:
                r = f.result()
            except Exception:
                r = None
            if r is not None:
                rows.append(r)
            if i % 250 == 0:
                print("conversion labeled %d/%d kept=%d" % (i, count, len(rows)),
                      flush=True)
    out = os.path.join(DATA_DIR, "conversion_v2.jsonl")
    save_rows(rows, out)
    print("wrote %s rows=%d" % (out, len(rows)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1500)
    args = ap.parse_args()
    main(count=args.count)
