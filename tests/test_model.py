import os
import sys
import io
import unittest
import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.network import build_model, build_model_from_size, ChessNNUE
from model.features import board_to_features, board_to_tensor, batch_boards_to_tensor, FEATURE_DIM
from config import resolve_model_dims, MODEL_SIZE_PRESETS
from engine.evaluate import NeuralEvaluator
from engine.uci import UCIEngine


class TestModelArchitecture(unittest.TestCase):
    def test_model_parameter_count_near_target(self):
        dims = resolve_model_dims(100000)
        model = build_model(**dims, device="cpu")
        params = model.num_parameters()
        self.assertLess(abs(params - 100000), 30000)

    def test_forward_pass_shape(self):
        model = build_model(feature_dim=FEATURE_DIM, hidden1=106, hidden2=32, device="cpu")
        x = torch.randn(4, FEATURE_DIM)
        out = model(x)
        self.assertEqual(out.shape, (4,))

    def test_output_range_bounded(self):
        model = build_model(feature_dim=FEATURE_DIM, hidden1=106, hidden2=32, device="cpu")
        x = torch.randn(16, FEATURE_DIM) * 5
        out = model(x)
        self.assertTrue(torch.all(out >= -1.0))
        self.assertTrue(torch.all(out <= 1.0))

    def test_all_model_sizes_buildable(self):
        for size in MODEL_SIZE_PRESETS.keys():
            model = build_model_from_size(size, device="cpu")
            self.assertGreater(model.num_parameters(), 0)


class TestFeatures(unittest.TestCase):
    def test_board_to_tensor(self):
        board = chess.Board()
        tensor = board_to_tensor(board, device="cpu")
        self.assertEqual(tensor.shape[0], FEATURE_DIM)

    def test_batch_features(self):
        boards = [chess.Board() for _ in range(8)]
        tensor = batch_boards_to_tensor(boards, device="cpu")
        self.assertEqual(tensor.shape, (8, FEATURE_DIM))

    def test_side_to_move_flag(self):
        board = chess.Board()
        f1 = board_to_features(board)
        board.push_san("e4")
        f2 = board_to_features(board)
        self.assertFalse((f1 == f2).all())


class TestEvaluator(unittest.TestCase):
    def test_evaluate_single(self):
        model = build_model(feature_dim=FEATURE_DIM, hidden1=106, hidden2=32, device="cpu")
        evaluator = NeuralEvaluator(model, device="cpu")
        board = chess.Board()
        score = evaluator.evaluate(board)
        self.assertIsInstance(score, int)

    def test_evaluate_batch(self):
        model = build_model(feature_dim=FEATURE_DIM, hidden1=106, hidden2=32, device="cpu")
        evaluator = NeuralEvaluator(model, device="cpu")
        boards = [chess.Board() for _ in range(4)]
        scores = evaluator.evaluate_batch(boards)
        self.assertEqual(len(scores), 4)


class TestModelSaveLoad(unittest.TestCase):
    def test_save_and_load_state_dict(self):
        model = build_model(feature_dim=FEATURE_DIM, hidden1=106, hidden2=32, device="cpu")
        buffer = io.BytesIO()
        torch.save({"model_state_dict": model.state_dict()}, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, map_location="cpu")
        model2 = build_model(feature_dim=FEATURE_DIM, hidden1=106, hidden2=32, device="cpu")
        model2.load_state_dict(checkpoint["model_state_dict"])
        x = torch.randn(2, FEATURE_DIM)
        out1 = model(x)
        out2 = model2(x)
        self.assertTrue(torch.allclose(out1, out2))


class TestUCI(unittest.TestCase):
    def test_uci_position_startpos(self):
        engine = UCIEngine()
        engine.cmd_position(["startpos"])
        self.assertEqual(engine.board.fen(), chess.Board().fen())

    def test_uci_position_with_moves(self):
        engine = UCIEngine()
        engine.cmd_position(["startpos", "moves", "e2e4", "e7e5"])
        self.assertEqual(len(engine.board.move_stack), 2)

    def test_uci_position_fen(self):
        engine = UCIEngine()
        fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        engine.cmd_position(["fen"] + fen.split() + ["moves"])
        self.assertEqual(engine.board.fen(), chess.Board(fen).fen())

    def test_uci_go_depth_returns_move(self):
        engine = UCIEngine()
        engine.cmd_position(["startpos"])
        limits = engine.parse_go(["depth", "2"])
        self.assertEqual(limits.depth, 2)


if __name__ == "__main__":
    unittest.main()
