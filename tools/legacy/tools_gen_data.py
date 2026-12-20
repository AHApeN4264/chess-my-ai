"""Chunked teacher-label generation (foreground-safe, resumable).

Appends `count` fresh rows to OUT (skips FENs already present).
Usage: python -m tools.legacy.tools_gen_data --out data/v8_fixed.jsonl --count 2000
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from training.train_v8_3m_strong import (
    generate_rows, save_rows, random_position,
)
from engine.fast_evaluate import FastNNUEEvaluator
from config import MODELS_DIR


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v4_master_5m.pt"))
    ap.add_argument("--teacher-depth", type=int, default=10)
    ap.add_argument("--teacher-time", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    teacher = FastNNUEEvaluator(args.teacher)
    have = set()
    if os.path.isfile(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        have.add(json.loads(line)["fen"])
                    except Exception:
                        pass
    print(f"have={len(have)} want={args.count}", flush=True)
    from training.train_v8_3m_strong import (
        _label_board, classify_tactical, make_material_target,
    )
    import random
    import chess
    import math
    import numpy as np
    from training.train_v8_3m_strong import TACTICAL_SEEDS

    made = 0
    with open(args.out, "a", encoding="utf-8") as f:
        guard = 0
        while made < args.count and guard < args.count * 10:
            guard += 1
            b = random_position()
            if b.fen() in have:
                continue
            try:
                row = _label_board(b, teacher, args.teacher_depth,
                                   args.teacher_time)
            except Exception:
                continue
            if row is None:
                continue
            have.add(b.fen())
            f.write(json.dumps(row) + "\n")
            made += 1
            if made % 250 == 0:
                f.flush()
                print(f"  {made}/{args.count}", flush=True)
    print(f"done made={made} total_have={len(have)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
