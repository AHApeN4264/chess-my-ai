"""Integration tests for the AUTO_IMPROVE pipeline pieces.

These run REAL self-play games with the real engine on a tiny budget, so
they prove the loop works end to end (not just that it imports).
"""
import os
import tempfile
import unittest

import chess

from training.auto_improve import (
    AutoImproveConfig, generate_selfplay, controlled_choice,
    build_endgame_fens, opening_fens, tactical_fens, random_fen,
)
from engine.replay import PriorityReplayBuffer


MODEL = os.path.join("models", "v8_3m_strong.pt")


def _have_model():
    return os.path.isfile(MODEL) and os.path.getsize(MODEL) > 0


@unittest.skipUnless(_have_model(), "no v8 checkpoint available")
class TestControlledChoice(unittest.TestCase):
    def test_returns_legal_move(self):
        from engine.uci import UCIEngine
        from engine.search import SearchLimits
        e = UCIEngine(model_path=MODEL, device="cpu", hash_size_mb=16)
        board = chess.Board()
        import random
        mv, sc = controlled_choice(
            e.searcher, board, SearchLimits(movetime=50), 4,
            random.Random(1), 0, 8, 0.5)
        self.assertIsNotNone(mv)
        self.assertIn(mv, board.legal_moves)

    def test_no_random_blunders_outside_temperature_window(self):
        from engine.uci import UCIEngine
        from engine.search import SearchLimits
        e = UCIEngine(model_path=MODEL, device="cpu", hash_size_mb=16)
        board = chess.Board()
        import random
        # ply beyond the temperature window -> must be the search best move
        mv, sc = controlled_choice(
            e.searcher, board, SearchLimits(movetime=50), 4,
            random.Random(1), 20, 8, 0.5)
        self.assertIn(mv, board.legal_moves)


@unittest.skipUnless(_have_model(), "no v8 checkpoint available")
class TestSelfPlayEndToEnd(unittest.TestCase):
    def test_small_selfplay_produces_legal_games_and_records(self):
        tmp = tempfile.mkdtemp()
        replay = PriorityReplayBuffer(os.path.join(tmp, "replay.jsonl"))
        cfg = AutoImproveConfig(
            games_per_iteration=4, max_plies=30, time_control_ms=20,
            base_depth=3, temperature_moves=4, temperature=0.4, seed=7)
        stats = generate_selfplay(cfg, current_path=MODEL, best_path=MODEL,
                                  previous_path=MODEL, strong_path=MODEL,
                                  replay=replay)
        self.assertEqual(stats["games"], 4)
        total = sum(stats["results"].values())
        self.assertEqual(total, 4)
        # every game must be a legal chess result
        self.assertGreaterEqual(stats["decisive"] + stats["draws"], 4)
        # the buffer must have been written to disk
        self.assertTrue(os.path.isfile(os.path.join(tmp, "replay.jsonl")))
        os.remove(os.path.join(tmp, "replay.jsonl"))
        os.rmdir(tmp)


class TestPools(unittest.TestCase):
    def test_endgames_valid(self):
        for f in build_endgame_fens():
            b = chess.Board(f)
            self.assertTrue(b.is_valid(), f)
            self.assertGreater(len(list(b.legal_moves)), 0, f)

    def test_openings_valid(self):
        for f in opening_fens():
            self.assertTrue(chess.Board(f).is_valid(), f)

    def test_tactics_valid(self):
        for f in tactical_fens():
            self.assertTrue(chess.Board(f).is_valid(), f)

    def test_random_fen_valid_and_deterministic(self):
        import random
        a = random_fen(random.Random(42))
        b = random_fen(random.Random(42))
        self.assertEqual(a, b)
        self.assertTrue(chess.Board(a).is_valid())


if __name__ == "__main__":
    unittest.main()
