"""a02 base data generation (background): 12000 positions, STRONG teacher.

WHY THIS ATTEMPT EXISTS (a02 hypothesis):
  game-truth value sign: 100k=0.954 vs v10.3=0.813 vs a01=0.778.
  a01 learned value targets from the WEAK v3 teacher + conv-head gradient
  dominated the trunk 47x over value. a02 fixes both: strong-teacher
  labels (v8_3m_strong) + rebalanced loss + LR 3e-4 (range-tested).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.fast_evaluate import FastNNUEEvaluator
from training.train_v8_3m_strong import generate_rows, save_rows

teacher = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
rows = generate_rows(12000, teacher, 6, 60, 0)
save_rows(rows, "data/a02_base_12k.jsonl")
print(f"a02-base done rows={len(rows)}", flush=True)
