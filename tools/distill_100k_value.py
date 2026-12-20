"""100K value distillation (§67): the 100K net's value head is superb
(game-truth sign 0.954 vs 0.894 best V10). Copy a corpus, replace the
value target with tanh(100k_cp/650) (same scale convention as
_label_board), keep v8 best_move/alternatives for policy. Provenance:
teacher=value:target_100k-static,policy:v8-search.
"""
import json
import sys
import math
sys.path.insert(0, ".")
import chess
from engine.fast_evaluate import FastNNUEEvaluator

SRC = "data/a04_mix.jsonl"
OUT = "data/a05_distilled.jsonl"


def main():
    ev = FastNNUEEvaluator("models/target_100k.pt", device="cpu")
    n = skipped = 0
    with open(SRC, encoding="utf-8") as f, open(OUT, "w",
                                               encoding="utf-8") as o:
        for line in f:
            try:
                r = json.loads(line)
                b = chess.Board(r["fen"])
                if b.is_game_over():
                    continue
                cp = float(ev.evaluate(b))
                r = dict(r)
                r["value"] = math.tanh(cp / 650.0)
                r["win_probability"] = 1.0 / (1.0 + math.exp(
                    -4.5 * r["value"]))
                r["teacher_value"] = "target_100k-static"
                o.write(json.dumps(r) + "\n")
                n += 1
            except Exception:
                skipped += 1
                continue
    print(f"distilled={n} skipped={skipped}")


if __name__ == "__main__":
    main()
