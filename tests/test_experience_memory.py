import unittest
import os
import sys
import tempfile
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.experience_memory import ExperienceMemory


class TestExperienceMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.tmp.close()
        self.mem = ExperienceMemory(memory_file=self.tmp.name)

    def tearDown(self):
        try:
            os.unlink(self.tmp.name)
        except OSError:
            pass
        tmp_file = self.tmp.name + ".tmp"
        if os.path.exists(tmp_file):
            try:
                os.unlink(tmp_file)
            except OSError:
                pass

    def _make_game(self, result="1-0", moves=None):
        if moves is None:
            moves = [
                {"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                 "move": "e2e4", "time_ms": 10.0, "eval": 20},
                {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                 "move": "e7e5", "time_ms": 12.0, "eval": -10},
                {"fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                 "move": "g1f3", "time_ms": 8.0, "eval": 30},
            ]
        return {"result": result, "moves": moves}

    def test_learn_from_game_returns_count(self):
        game = self._make_game(result="1-0")
        learned = self.mem.learn_from_game(game)
        self.assertEqual(learned, 3)

    def test_memory_persistence(self):
        game = self._make_game(result="1-0")
        self.mem.learn_from_game(game)
                                            
        mem2 = ExperienceMemory(memory_file=self.tmp.name)
        summary = mem2.get_memory_summary()
        self.assertGreater(summary["total_positions"], 0)

    def test_probe_best_move_found(self):
        import chess
        game = self._make_game(result="1-0")
        self.mem.learn_from_game(game)
        board = chess.Board()                     
        move = self.mem.probe_best_move(board, min_wins=1, min_winrate=0.5)
        self.assertIsNotNone(move)
        self.assertEqual(move.uci(), "e2e4")

    def test_probe_best_move_not_found_empty(self):
        import chess
        board = chess.Board()
        move = self.mem.probe_best_move(board)
        self.assertIsNone(move)

    def test_get_move_bonus_positive(self):
        import chess
        game = self._make_game(result="1-0")
        self.mem.learn_from_game(game)
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        bonus = self.mem.get_move_bonus(board, move)
        self.assertGreater(bonus, 0)

    def test_get_move_bonus_zero_unknown(self):
        import chess
        board = chess.Board()
        move = chess.Move.from_uci("a2a3")
        bonus = self.mem.get_move_bonus(board, move)
        self.assertEqual(bonus, 0)

    def test_get_memory_summary(self):
        game = self._make_game(result="1-0")
        self.mem.learn_from_game(game)
        summary = self.mem.get_memory_summary()
        self.assertIn("total_positions", summary)
        self.assertIn("proven_moves", summary)
        self.assertIn("total_recorded_moves", summary)
        self.assertEqual(summary["total_positions"], 3)

    def test_clear_memory(self):
        game = self._make_game(result="1-0")
        self.mem.learn_from_game(game)
        self.mem.clear()
        summary = self.mem.get_memory_summary()
        self.assertEqual(summary["total_positions"], 0)

    def test_learn_draw_game(self):
        game = self._make_game(result="1/2-1/2")
        learned = self.mem.learn_from_game(game)
        self.assertEqual(learned, 3)

    def test_learn_empty_moves(self):
        game = {"result": "1-0", "moves": []}
        learned = self.mem.learn_from_game(game)
        self.assertEqual(learned, 0)

    def test_multiple_games_accumulate(self):
        g1 = self._make_game(result="1-0")
        g2 = self._make_game(result="1-0")
        self.mem.learn_from_game(g1)
        self.mem.learn_from_game(g2)
        summary = self.mem.get_memory_summary()
                                                              
        self.assertEqual(summary["total_recorded_moves"], 6)


if __name__ == "__main__":
    unittest.main()
