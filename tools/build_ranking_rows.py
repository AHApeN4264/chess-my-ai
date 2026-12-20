"""Ranking-focused data for a06 (§3-8, §13, §89): sound white initiative
+ conversion failures + correction hard, all teacher-verified.

- white sound initiative: quiet/opening boards, keep white-to-move rows
  with teacher value in [-0.1, +0.6] (sound, non-lost, non-trivial).
- conversion failures: a06_conv_fail FENs (already deep-labeled? no:
  FEN-only -> label here).
- correction hard: FENs from correction_outcomes corr set (labeled via
  mix lookup; unlabeled ones get labeled here).
Output rows: data/a06_rank.jsonl (full V8Dataset rows).
"""
import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
from config import MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from training.train_v8_3m_strong import (
    _label_board, random_position, classify_tactical)


def gen_white_sound(n, rng, teacher, depth, ttime):
    out = []
    tries = 0
    while len(out) < n and tries < n * 12:
        tries += 1
        b = random_position(max_plies=60, tactical_bias=0.25)
        if b.turn != chess.WHITE or b.is_game_over(claim_draw=True):
            continue
        if classify_tactical(b) > 0.45:
            continue
        try:
            row = _label_board(b, teacher, depth, ttime)
        except Exception:
            continue
        if row is None:
            continue
        if -0.1 <= float(row["value"]) <= 0.6:
            row["curriculum"] = "white_positional"
            row["quality"] = "TRUSTED"
            out.append(row)
    return out


def label_fens(fens, teacher, depth, ttime, workers, kind):
    def _one(fen):
        try:
            b = chess.Board(fen)
        except Exception:
            return None
        try:
            row = _label_board(b, teacher, depth, ttime)
        except Exception:
            return None
        if row is None:
            return None
        row["curriculum"] = kind
        row["quality"] = "TRUSTED"
        return row
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(ex.map(_one, fens), 1):
            if row is not None:
                out.append(row)
            if i % 250 == 0:
                print(f"[rank] {i}/{len(fens)} kept={len(out)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--white-n", type=int, default=4000)
    ap.add_argument("--out", default="data/a06_rank.jsonl")
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v8_3m_strong.pt"))
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--time", type=int, default=120)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=10406)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    random.seed(args.seed)
    teacher = FastNNUEEvaluator(args.teacher)
    rows = gen_white_sound(args.white_n, rng, teacher, args.depth,
                           args.time)
    print(f"[rank] white sound: {len(rows)}", flush=True)
    # conversion failures
    try:
        conv = []
        with open("data/a06_conv_fail.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    conv.append(json.loads(line)["fen"])
                except Exception:
                    pass
        rows.extend(label_fens(conv, teacher, 10, 300, args.workers,
                               "conversion_fail"))
    except Exception as e:
        print("[rank] conv fail list missing:", e, flush=True)
    # correction hard (unverified FENs only; labeled ones join via mix)
    try:
        oc = json.load(open("reports/correction_outcomes.json"))
        fens = [o["fen"] for o in oc.get("corr_outcomes", [])]
        have = set()
        for p in ("data/a02_mix.jsonl", "data/a04_mix.jsonl",
                  "data/a05_mix.jsonl"):
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        try:
                            have.add(json.loads(line)["fen"])
                        except Exception:
                            pass
            except Exception:
                pass
        fresh = [f for f in fens if f not in have]
        rows.extend(label_fens(fresh, teacher, 10, 300, args.workers,
                               "correction_hard"))
    except Exception as e:
        print("[rank] correction list missing:", e, flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[rank] wrote {args.out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
