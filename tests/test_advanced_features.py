import unittest
import chess
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.opening_book import get_opening_move
from engine.endgame import probe_builtin_endgame, probe_tablebase, _square_of_the_pawn
from gui.web_server import list_available_models


class TestOpeningBook(unittest.TestCase):
    def test_starting_position_has_book_moves(self):
        b = chess.Board()
        move, name = get_opening_move(b)
        self.assertIsNotNone(move)
        self.assertIn(move.uci(), ["e2e4", "d2d4", "c2c4", "g1f3"])
        self.assertIsNotNone(name)

    def test_response_to_e4(self):
        b = chess.Board()
        b.push_san("e4")
        move, name = get_opening_move(b)
        self.assertIsNotNone(move)
        self.assertIn(move.uci(), ["c7c5", "e7e5", "e7e6", "c7c6"])

    def test_non_book_position_returns_none(self):
                                     
        b = chess.Board("rnbqkbnr/5ppp/8/ppppp3/PPPPP3/8/5PPP/RNBQKBNR w KQkq - 0 5")
        move, name = get_opening_move(b)
        self.assertIsNone(move)


class TestEndgameTablebases(unittest.TestCase):
    def test_kq_vs_k_is_winning(self):
                              
        b = chess.Board("8/8/8/8/8/4K3/4Q3/7k w - - 0 1")
        score = probe_tablebase(b, ply=2)
        self.assertIsNotNone(score)
        self.assertGreater(score, 900000)

    def test_kr_vs_k_is_winning(self):
                              
        b = chess.Board("8/8/8/8/8/4K3/4R3/7k w - - 0 1")
        score = probe_tablebase(b, ply=2)
        self.assertIsNotNone(score)
        self.assertGreater(score, 900000)

    def test_insufficient_material_draw(self):
                              
        b = chess.Board("8/8/8/8/8/4K3/4B3/7k w - - 0 1")
        score = probe_tablebase(b, ply=2)
        self.assertEqual(score, 0)

                              
        b2 = chess.Board("8/8/8/8/8/4K3/4N3/7k w - - 0 1")
        score2 = probe_tablebase(b2, ply=2)
        self.assertEqual(score2, 0)

    def test_square_of_the_pawn(self):
                                                               
        b = chess.Board("7k/8/8/P7/8/8/8/4K3 b - - 0 1")
        cannot_catch = not _square_of_the_pawn(b, chess.A5, chess.WHITE)
        self.assertTrue(cannot_catch)


class TestQuantizationRemoved(unittest.TestCase):
    """INT8 quantization has been removed from the project (task list item
    "удали модели INT8"): training/quantize_model.py and both *_int8.pt
    checkpoints are gone. This test just pins that down so the module
    doesn't quietly reappear."""

    def test_quantize_module_does_not_exist(self):
        import importlib
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("training.quantize_model")

    def test_no_int8_checkpoints_on_disk(self):
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        int8_files = [f for f in os.listdir(models_dir) if "int8" in f.lower()]
        self.assertEqual(int8_files, [])


class TestFastNNUEEvaluator(unittest.TestCase):
    def test_fast_evaluator_matches_pytorch(self):
        from engine.fast_evaluate import FastNNUEEvaluator
        from engine.evaluate import NeuralEvaluator
        import torch.nn as nn

        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best.pt")
        if not os.path.exists(model_path):
            self.skipTest("best.pt not found")

        ckpt = torch.load(model_path, map_location="cpu")
        class LegacyPlainNNUE(nn.Module):
            """Architecture stored by the compact legacy ``best.pt`` file."""
            def __init__(self):
                super().__init__()
                self.input_layer = nn.Linear(ckpt["feature_dim"], ckpt["hidden1"])
                self.hidden_layer = nn.Linear(ckpt["hidden1"], ckpt["hidden2"])
                self.output_layer = nn.Linear(ckpt["hidden2"], 1)

            def forward(self, x):
                x = torch.clamp(self.input_layer(x), 0.0, 1.0)
                x = torch.clamp(self.hidden_layer(x), 0.0, 1.0)
                return torch.tanh(self.output_layer(x)).squeeze(-1)

        m = LegacyPlainNNUE()
                                                                          
                                                                      
                                                                          
                                                                      
                                                                        
                                                         
        missing, unexpected = m.load_state_dict(ckpt["model_state_dict"], strict=True)
        assert not missing, missing
        assert not unexpected, unexpected
        m.eval()

        fast_eval = FastNNUEEvaluator(model_path)
        torch_eval = NeuralEvaluator(m, device="cpu")

        test_fens = [
            chess.STARTING_FEN,
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ]
        for fen in test_fens:
            b = chess.Board(fen)
            s_fast = fast_eval.evaluate(b)
            s_torch = torch_eval.evaluate(b)
            self.assertEqual(s_fast, s_torch)

    def test_fast_evaluator_active_indices(self):
        from engine.fast_evaluate import FastNNUEEvaluator
        from model.features import board_to_features
        import numpy as np

        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best.pt")
        if not os.path.exists(model_path):
            self.skipTest("best.pt not found")

        fast_eval = FastNNUEEvaluator(model_path)
        b = chess.Board()
        active = fast_eval.extract_active_indices(b)
        orig_f = board_to_features(b)
        orig_indices = np.where(orig_f > 0)[0]
        self.assertTrue(np.array_equal(np.sort(active), orig_indices))


if __name__ == "__main__":
    unittest.main()
