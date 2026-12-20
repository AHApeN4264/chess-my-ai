"""Deep labeling for hard/critical positions (§25, §27).

Input: data/a02_hard_fens.json [{fen, kind}]. Labels with the STRONG
teacher (v8_3m_strong) at hard-tier budget. Tags rows with quality=TRUSTED,
tier=hard, teacher=v8_3m_strong. Resumable (skips FENs already in OUT).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from config import MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from training.train_v8_3m_strong import _label_board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp",
                    default="data/a02_hard_fens.json")
    ap.add_argument("--out", default="data/a02_hard_labeled.jsonl")
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v8_3m_strong.pt"))
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--time", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    items = json.load(open(args.inp))
    have = set()
    if os.path.isfile(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    have.add(json.loads(line)["fen"])
                except Exception:
                    pass
    jobs = [(it["fen"], it.get("kind", "hard")) for it in items
            if it["fen"] not in have]
    print(f"[deep] fresh={len(jobs)} have={len(have)}", flush=True)
    teacher = FastNNUEEvaluator(args.teacher)

    def _one(job):
        fen, kind = job
        try:
            b = chess.Board(fen)
        except Exception:
            return None
        try:
            row = _label_board(b, teacher, args.depth, args.time)
        except Exception:
            return None
        if row is None:
            return None
        row["quality"] = "TRUSTED"
        row["tier"] = "hard"
        row["hard_kind"] = kind
        return row

    written = 0
    with open(args.out, "a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, row in enumerate(ex.map(_one, jobs), 1):
                if row is not None:
                    out.write(json.dumps(row) + "\n")
                    written += 1
                if i % 250 == 0:
                    out.flush()
                    print(f"[deep] {i}/{len(jobs)} written={written}",
                          flush=True)
    print(f"[deep] done written={written}", flush=True)


if __name__ == "__main__":
    main()
