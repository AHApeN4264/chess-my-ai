import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
print("python=", sys.version)
import torch
print("torch=", torch.__version__)
print("cuda=", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu=", torch.cuda.get_device_name(0))
import chess
print("chess=", chess.__version__)
from engine.fast_evaluate import FastNNUEEvaluator
from pathlib import Path
from config import MODELS_DIR
board = chess.Board()
for p in sorted(Path(MODELS_DIR).glob("*.pt")):
    try:
        ev = FastNNUEEvaluator(str(p))
        print("MODEL_OK", p.name, ev.evaluate(board), ev.kind)
    except Exception as e:
        print("MODEL_FAIL", p.name, repr(e))
