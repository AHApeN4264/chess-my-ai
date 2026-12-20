"""Conversion / anti-draw suite (§26-27, §74-75): fixed winning positions.

Regression floors measured 2026-09-17 on v10_10m_v10_4_a06 (10M):
free rook 6, free queen 9, extra-queen push 7, passed pawn 6,
poisoned queen rank 14 (avoids top1). Thresholds below are looser than
measured so they guard against regression; the V17 goal is top1/top3.
"""
import unittest

import chess
import numpy as np
import torch

MODEL = "models/v10_10m_v10_4_a06.pt"

# (name, fen, winning_uci or None, poisoned_uci or None)
SUITE = [
    ("free_rook", "r3k3/8/8/8/8/8/5PPP/R3K3 w - - 0 1", "a1a8", None),
    ("free_queen", "4k3/8/8/3q4/4P3/8/5PPP/4K3 w - - 0 1", "e4d5", None),
    ("extra_queen_push", "4k3/8/8/8/8/8/5QPP/4K3 w - - 0 1", "f2f7", None),
    ("passed_pawn", "4k3/8/8/8/3P4/8/5PPP/4K3 w - - 0 1", "d4d5", None),
    ("poisoned_queen", "4k3/8/4b3/3p4/8/8/5PPP/3QK3 w - - 0 1",
     None, "d1d5"),
    ("poisoned_knight",
     "rnbqkbnr/pp2pppp/2p5/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1",
     None, "c3d5"),
]


def _load():
    import os
    if not os.path.isfile(MODEL):
        return None, "cpu"
    from model.network import build_gen_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cp = torch.load(MODEL, map_location="cpu", weights_only=False)
    m = build_gen_model(dict(cp["model_config"]), device="cpu")
    m.load_state_dict(cp["model_state_dict"], strict=False)
    return m.eval().to(device), device


_MODEL, _DEVICE = _load()


def rank_of(board, target_uci):
    from model.features import board_to_features
    with torch.no_grad():
        x = torch.from_numpy(np.stack(
            [board_to_features(board)])).float().to(_DEVICE)
        _v, pf, pt = _MODEL(x, return_policy=True)
        flat = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(4096)
        legal = [mv.from_square * 64 + mv.to_square
                 for mv in board.legal_moves]
        mask = torch.zeros(4096, dtype=torch.bool, device=flat.device)
        mask[torch.tensor(legal, device=flat.device)] = True
        order = flat.masked_fill(~mask, -1e9).cpu().argsort(
            descending=True).tolist()
        mv = chess.Move.from_uci(target_uci)
        t = mv.from_square * 64 + mv.to_square
        return order.index(t) + 1 if t in order else 999


class TestConversionSuite(unittest.TestCase):
    def test_winning_moves_ranked(self):
        if _MODEL is None:
            self.skipTest("10M model absent")
        for name, fen, win, _pois in SUITE:
            if not win:
                continue
            with self.subTest(name=name):
                self.assertLessEqual(
                    rank_of(chess.Board(fen), win), 12, name)

    def test_poisoned_avoided_top1(self):
        if _MODEL is None:
            self.skipTest("10M model absent")
        for name, fen, _win, pois in SUITE:
            if not pois:
                continue
            with self.subTest(name=name):
                self.assertNotEqual(
                    rank_of(chess.Board(fen), pois), 1, name)


if __name__ == "__main__":
    unittest.main()
