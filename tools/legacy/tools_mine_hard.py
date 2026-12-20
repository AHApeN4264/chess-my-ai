"""Mine hard examples for the V8 value-head iteration (§24-27).

Hard = rows where the teacher value disagrees with raw material (real
tactics/mates the value head must learn, not memorize material), plus
all forced-mate rows, plus current measurement-suite failures relabeled
by the teacher. Output: data/v8_hard_p1.jsonl (deduped by FEN).

Usage: python -m tools.legacy.tools_mine_hard [--teacher PATH] [--cap N]
"""

import argparse
import json
import os
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DATA_DIR, MODELS_DIR

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material_norm(fen: str) -> float:
    # Same scale as the dataset value head target: tanh(score/650),
    # i.e. roughly (-1, 1). A big |value - material| means tactics/mate
    # dominate raw material — exactly what the value head must learn.
    import math
    b = chess.Board(fen)
    mat = sum(PIECE_CP[pt] * (len(b.pieces(pt, chess.WHITE))
                              - len(b.pieces(pt, chess.BLACK)))
              for pt in PIECE_CP if pt != chess.KING)
    if b.turn == chess.BLACK:
        mat = -mat
    return math.tanh(mat / 650.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v4_master_5m.pt"))
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "v8_hard_p1.jsonl"))
    args = ap.parse_args()

    src = os.path.join(DATA_DIR, "v8_3m_strong.jsonl")
    rows = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"source rows: {len(rows)}")

    hard = []
    for r in rows:
        try:
            gap = abs(float(r["value"]) - material_norm(r["fen"]))
        except Exception:
            continue
        # NOTE (§26 audit): mate_target==0.0 in this dataset means
        # "not a forced mate" (old convention; current code writes 0.5).
        # Only ==1.0 rows are true forced mates.
        is_mate = float(r.get("mate_target", 0.5)) == 1.0
        if gap > 0.6 or is_mate:
            hard.append(r)
    print(f"surprise/mate rows: {len(hard)}")

    # Measurement rows relabeled by the teacher (real targets) — FIXED
    # tests ONLY. Hidden tests (§77) must NEVER enter training data.
    try:
        from arena.measurement import fixed_tests, hidden_tests
        from engine.fast_evaluate import FastNNUEEvaluator
        from training.train_v8_3m_strong import _label_board
        teacher_ev = FastNNUEEvaluator(args.teacher)
        hidden_fens = {t["fen"] for t in hidden_tests()}
        hard = [r for r in hard if r.get("fen") not in hidden_fens]
        print(f"hidden fens excluded: {len(hidden_fens)}")
        labeled = 0
        for t in fixed_tests():
            try:
                b = chess.Board(t["fen"])
                if b.is_game_over():
                    continue
                row = _label_board(b, teacher_ev, 12, 250)
                row["fen"] = t["fen"]
                hard.append(row)
                labeled += 1
            except Exception as exc:
                print(f"  label failed {t['id']}: {exc}")
        print(f"measurement rows labeled: {labeled}")
    except Exception as exc:
        print(f"measurement labeling skipped: {exc}")

    seen, out = set(), []
    for r in hard:
        fen = r.get("fen")
        if not fen or fen in seen:
            continue
        seen.add(fen)
        out.append(r)
        if len(out) >= args.cap:
            break
    # Upsample x2: hard examples must shape the gradient, not drown.
    out = out + [dict(r) for r in out]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
