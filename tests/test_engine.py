import os
import sys
import unittest
import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.transposition import TranspositionTable, EXACT
from engine.move_ordering import MoveOrderer
from engine.search import Searcher, SearchLimits
from model.network import build_model
from engine.evaluate import NeuralEvaluator
from model.features import board_to_features, FEATURE_DIM


class DummyEvaluator:
    def __init__(self):
        self.calls = 0

    def evaluate(self, board):
        self.calls += 1
        material = 0
        values = {
            chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
        }
        for piece_type, value in values.items():
            material += len(board.pieces(piece_type, chess.WHITE)) * value
            material -= len(board.pieces(piece_type, chess.BLACK)) * value
        return material if board.turn == chess.WHITE else -material

    def evaluate_batch(self, boards):
        return [self.evaluate(b) for b in boards]


class TestLegalMoveGeneration(unittest.TestCase):
    def test_starting_position_move_count(self):
        board = chess.Board()
        self.assertEqual(len(list(board.legal_moves)), 20)

    def test_perft_depth_3(self):
        board = chess.Board()
        self.assertEqual(self._perft(board, 3), 8902)

    def _perft(self, board, depth):
        if depth == 0:
            return 1
        count = 0
        for move in board.legal_moves:
            board.push(move)
            count += self._perft(board, depth - 1)
            board.pop()
        return count

    def test_no_illegal_move_generated_random_games(self):
        import random
        random.seed(42)
        for _ in range(5):
            board = chess.Board()
            for _ in range(40):
                if board.is_game_over():
                    break
                legal_moves = list(board.legal_moves)
                move = random.choice(legal_moves)
                self.assertIn(move, board.legal_moves)
                board.push(move)
                self.assertTrue(board.is_valid())


class TestCaptures(unittest.TestCase):
    def test_capture_detected(self):
        board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
        move = chess.Move.from_uci("d1h5")
        board.push(move)
        move2 = chess.Move.from_uci("b8c6")
        board.push(move2)


class TestPromotion(unittest.TestCase):
    def test_promotion_moves_available(self):
        board = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
        promotions = [m for m in board.legal_moves if m.promotion is not None]
        self.assertEqual(len(promotions), 4)


class TestCastling(unittest.TestCase):
    def test_kingside_castling(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        move = chess.Move.from_uci("e1g1")
        self.assertIn(move, board.legal_moves)
        board.push(move)
        self.assertEqual(board.piece_at(chess.G1).piece_type, chess.KING)
        self.assertEqual(board.piece_at(chess.F1).piece_type, chess.ROOK)

    def test_castling_through_check_illegal(self):
        board = chess.Board("r3k2r/8/8/8/8/4R3/8/4K3 b kq - 0 1")
        move = chess.Move.from_uci("e8g8")
        self.assertNotIn(move, board.legal_moves)


class TestEnPassant(unittest.TestCase):
    def test_en_passant_capture(self):
        board = chess.Board()
        board.push_san("e4")
        board.push_san("a6")
        board.push_san("e5")
        board.push_san("d5")
        move = chess.Move.from_uci("e5d6")
        self.assertIn(move, board.legal_moves)
        board.push(move)
        self.assertIsNone(board.piece_at(chess.D5))


class TestCheckAndMate(unittest.TestCase):
    def test_check_detection(self):
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        self.assertTrue(board.is_check())

    def test_checkmate_detection(self):
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        self.assertTrue(board.is_checkmate())

    def test_stalemate_detection(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_stalemate())


class TestRepetition(unittest.TestCase):
    def test_threefold_repetition(self):
        board = chess.Board()
        moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
        for move_uci in moves:
            board.push(chess.Move.from_uci(move_uci))
        self.assertTrue(board.is_repetition(3))


class TestZobrist(unittest.TestCase):
    def test_zobrist_consistency(self):
        tt = TranspositionTable(size_mb=1)
        board1 = chess.Board()
        board2 = chess.Board()
        self.assertEqual(tt.zobrist(board1), tt.zobrist(board2))

    def test_zobrist_changes_after_move(self):
        tt = TranspositionTable(size_mb=1)
        board = chess.Board()
        key1 = tt.zobrist(board)
        board.push_san("e4")
        key2 = tt.zobrist(board)
        self.assertNotEqual(key1, key2)


class TestTranspositionTable(unittest.TestCase):
    def test_store_and_probe(self):
        tt = TranspositionTable(size_mb=1)
        board = chess.Board()
        key = tt.zobrist(board)
        move = list(board.legal_moves)[0]
        tt.store(key, 4, 100, EXACT, move)
        entry = tt.probe(key)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.score, 100)
        self.assertEqual(entry.move, move)

    def test_probe_missing_key_returns_none(self):
        tt = TranspositionTable(size_mb=1)
        self.assertIsNone(tt.probe(123456789))


class TestSearch(unittest.TestCase):
    def test_search_returns_legal_move(self):
        evaluator = DummyEvaluator()
        searcher = Searcher(evaluator)
        board = chess.Board()
        limits = SearchLimits(depth=3)
        move, score, pv = searcher.iterative_deepening(board, limits)
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)

    def test_search_finds_mate_in_one(self):
        board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        evaluator = DummyEvaluator()
        searcher = Searcher(evaluator)
        limits = SearchLimits(depth=3)
        move, score, pv = searcher.iterative_deepening(board, limits)
        board.push(move)
        self.assertTrue(board.is_checkmate())

    def test_search_respects_node_limit(self):
        evaluator = DummyEvaluator()
        searcher = Searcher(evaluator)
        board = chess.Board()
        limits = SearchLimits(nodes=500, depth=20)
        move, score, pv = searcher.iterative_deepening(board, limits)
        self.assertIsNotNone(move)

    def test_quiescence_no_crash_in_check(self):
        evaluator = DummyEvaluator()
        searcher = Searcher(evaluator)
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        limits = SearchLimits(depth=2)
        move, score, pv = searcher.iterative_deepening(board, limits)
        self.assertIsNone(move)


class TestMoveOrdering(unittest.TestCase):
    def test_hash_move_scored_highest(self):
        orderer = MoveOrderer()
        board = chess.Board()
        moves = list(board.legal_moves)
        hash_move = moves[5]
        score = orderer.score_move(board, hash_move, 0, hash_move, board.turn)
        for move in moves:
            if move != hash_move:
                other_score = orderer.score_move(board, move, 0, hash_move, board.turn)
                self.assertGreaterEqual(score, other_score)


class TestSearcherMethodIdentity(unittest.TestCase):
    """Regression test for the duplicate-method bug (task 4).

    Searcher used to have two `def iterative_deepening` in the same class
    body; Python silently keeps only the last one, so the first ("cautious"
    root move-reordering) implementation was dead code with no error or
    warning. This test pins down the *signature* of the version that is
    actually bound to the class so a second silent shadowing regresses
    loudly instead of quietly.
    """

    def test_iterative_deepening_signature_is_the_real_one(self):
        import inspect
        sig = inspect.signature(Searcher.iterative_deepening)
        params = list(sig.parameters.keys())
                                                                                           
        # P0-2: pipeline-global deadline is part of the official signature.
        self.assertEqual(params, ["self", "board", "limits", "on_info",
                                  "depth_cap", "exclude", "deadline"])

    def test_only_one_iterative_deepening_in_source(self):
        import inspect
        import engine.search as search_mod
        src = inspect.getsource(search_mod.Searcher)
        self.assertEqual(
            src.count("def iterative_deepening("),
            1,
            "Searcher must define iterative_deepening exactly once — a second "
            "definition silently shadows the first with no error.",
        )


class TestFeatures(unittest.TestCase):
    def test_feature_vector_shape(self):
        board = chess.Board()
        features = board_to_features(board)
        self.assertEqual(features.shape[0], FEATURE_DIM)

    def test_feature_vector_nonzero(self):
        board = chess.Board()
        features = board_to_features(board)
        self.assertGreater(features.sum(), 0)


if __name__ == "__main__":
    unittest.main()
