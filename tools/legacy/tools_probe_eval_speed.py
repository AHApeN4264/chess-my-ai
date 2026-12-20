import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess
import numpy as np

from engine.fast_evaluate import FastNNUEEvaluator

ev = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
board = chess.Board()

N = 3000
t0 = time.perf_counter()
for _ in range(N):
    ev.evaluate(board)
dt = time.perf_counter() - t0
print(f"single evaluate: {N / dt:,.0f} evals/sec ({dt / N * 1e6:.1f} us/call)")

active = np.asarray(ev.extract_active_indices(board), dtype=np.int32)
t0 = time.perf_counter()
M = 5000
for _ in range(M):
    ev.extract_active_indices(board)
dt2 = time.perf_counter() - t0
print(f"extract_active_indices: {M / dt2:,.0f} calls/sec "
      f"({dt2 / M * 1e6:.1f} us/call)")
