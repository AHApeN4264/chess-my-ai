"""Check whether the v8 checkpoint agrees with its own training data.

If training worked, the model value on data/v8_3m_strong.jsonl should track
the stored target. A near-zero correlation means the checkpoint never fit
the dataset (broken training), regardless of what the loss history said.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess
import numpy as np

from engine.fast_evaluate import FastNNUEEvaluator

DATA = os.path.join("data", "v8_3m_strong.jsonl")


def main():
    if not os.path.isfile(DATA):
        print("no dataset at", DATA)
        return
    rows = []
    with open(DATA, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    print("dataset rows:", len(rows))
    if not rows:
        return
    random.seed(0)
    sample = random.sample(rows, min(400, len(rows)))

    ev = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
    preds, targets = [], []
    for r in sample:
        try:
            board = chess.Board(r["fen"])
        except Exception:
            continue
        tgt = float(r["value"])
        pred = ev.evaluate(board) / 600.0   # fast evaluator is cp = value*600
        preds.append(pred)
        targets.append(tgt)

    p = np.array(preds)
    t = np.array(targets)
    print("n =", len(p))
    print(f"target: mean={t.mean():+.3f} std={t.std():.3f} "
          f"min={t.min():+.3f} max={t.max():+.3f}")
    print(f"pred  : mean={p.mean():+.3f} std={p.std():.3f} "
          f"min={p.min():+.3f} max={p.max():+.3f}")
    if p.std() > 1e-9 and t.std() > 1e-9:
        print("corr =", float(np.corrcoef(p, t)[0, 1]))
        print("sign agreement =",
              float(np.mean(np.sign(p) == np.sign(t))))
        print("mean abs err =", float(np.mean(np.abs(p - t))))
    else:
        print("pred has zero variance -> model outputs a constant")


if __name__ == "__main__":
    main()
