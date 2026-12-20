"""Profile the search leaf-evaluation cost (audit helper).

Compares NPS of the real search with and without the classical correction
term mixed into the NNUE leaf score.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import chess
import torch

import engine.search as S
from engine.uci import UCIEngine
from engine.search import SearchLimits

FEN = 'r1bq1rk1/ppp2ppp/2nppn2/8/2BPP3/2N2N2/PPP2PPP/R1BQ1RK1 w - - 0 1'


def run(label):
    engine = UCIEngine(model_path="models/v8_3m_strong.pt",
                       device="cuda" if torch.cuda.is_available() else "cpu",
                       hash_size_mb=64)
    board = chess.Board(FEN)
    t0 = time.perf_counter()
    engine.searcher.iterative_deepening(board, SearchLimits(movetime=1500),
                                        depth_cap=10)
    ms = (time.perf_counter() - t0) * 1000
    print(f"{label:16s} nodes={engine.searcher.stats.nodes:>9} "
          f"nps={engine.searcher.stats.nps():>9} ms={ms:>7.0f}")


if __name__ == "__main__":
    run("with-correction")
    # disable the classical correction to isolate its cost
    S.Searcher._classical_correction = lambda self, board: 0
    original = S.Searcher.evaluate_leaf

    def fast_leaf(self, board, key=None):
        if board.is_checkmate():
            return -S.MATE_SCORE
        if board.is_stalemate() or self.is_draw(board):
            return S.DRAW_SCORE
        return self._cached_evaluate(board, key=key)

    S.Searcher.evaluate_leaf = fast_leaf
    run("nnue-only")
    S.Searcher.evaluate_leaf = original
