import chess
import unittest

from engine.llm_evaluate import _move_purpose_bonus
from engine.move_guard import guarded_iterative_deepening


class TestMoveGuard(unittest.TestCase):
    def test_central_opening_pawns_have_a_purpose(self):
        board = chess.Board()
        for uci in ("e2e4", "d2d4", "c2c4"):
            self.assertGreater(_move_purpose_bonus(board, chess.Move.from_uci(uci)), 0)

    def test_guard_keeps_a_legal_opening_book_move(self):
        class BookSearcher:
            def iterative_deepening(self, board, limits, on_info=None,
                                    depth_cap=None, exclude=None,
                                    deadline=None):
                move = chess.Move.from_uci("e2e4")
                assert not exclude or move not in exclude
                return move, 20, [move]

        board = chess.Board()
        move, _, _, vetoes = guarded_iterative_deepening(BookSearcher(), board, object(), log=lambda _: None)
        self.assertEqual(move, chess.Move.from_uci("e2e4"))
        self.assertEqual(vetoes, [])
