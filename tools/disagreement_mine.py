"""Disagreement mining (§28-29): V10.3-search top1 vs v8-teacher top1.

Sample N FENs from the a02 curriculum; both sides depth-4 search.
Disagreements = highest-priority rows (model confident-wrong candidates).
Writes data/a02_disagree.json {fens:[...], rate, n} and prints
policy-entropy/Top1-Top2 gap stats for the sample.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from engine.fast_evaluate import FastNNUEEvaluator
from engine.search import Searcher, SearchLimits
from training.train_v8_3m_strong import load_rows


def top1(ev, fen, depth=4, mt=150):
    s = Searcher(ev, hash_size_mb=16)
    b = chess.Board(fen)
    try:
        mv, sc, _ = s.iterative_deepening(
            b.copy(stack=True), SearchLimits(depth=depth, movetime=mt),
            depth_cap=depth)
    except Exception:
        return None, None
    return (mv.uci() if mv else None), sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    import random
    rows = load_rows("data/a02_curriculum.jsonl")
    rng = random.Random(args.seed)
    sample = rng.sample(rows, min(args.n, len(rows)))
    ev_a = FastNNUEEvaluator("models/v10_10m_v10_3.pt", device="cpu")
    ev_b = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")

    def _one(r):
        ma, _ = top1(ev_a, r["fen"])
        mb, _ = top1(ev_b, r["fen"])
        return (r["fen"], ma, mb)

    dis = []
    agree = 0
    tot = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, (fen, ma, mb) in enumerate(ex.map(_one, sample), 1):
            if ma is None or mb is None:
                continue
            tot += 1
            if ma == mb:
                agree += 1
            else:
                dis.append(fen)
            if i % 300 == 0:
                print(f"[dis] {i}/{len(sample)} disagree={len(dis)}",
                      flush=True)
    rep = {"n": tot, "agree": agree,
           "disagree": len(dis),
           "disagree_rate": round(len(dis) / max(1, tot), 3),
           "fens": dis}
    json.dump(rep, open("data/a02_disagree.json", "w"), indent=1)
    print(f"[dis] agree={agree}/{tot} rate={rep['disagree_rate']}")


if __name__ == "__main__":
    main()
