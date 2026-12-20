import random
import torch
import chess
from model.network import build_model
from model.features import board_to_tensor
from engine.fast_evaluate import FastNNUEEvaluator


def test_v6_fast_matches_pytorch(tmp_path):
    model=build_model(device="cpu")
    path=tmp_path/"v6.pt"
    torch.save({"model_state_dict":model.state_dict(),"feature_dim":909,"hidden1":1792,"hidden2":544,"policy_dim":64,"params":model.num_parameters()},path)
    fast=FastNNUEEvaluator(str(path))
    model.eval()
    rng=random.Random(123)
    for _ in range(100):
        b=chess.Board()
        for _ in range(rng.randint(0,30)):
            moves=list(b.legal_moves)
            if not moves: break
            b.push(rng.choice(moves))
        with torch.no_grad():
            value=model(board_to_tensor(b).unsqueeze(0)).item()
        expected=int(value*600.0)
        assert abs(expected-fast.evaluate(b)) <= 2
