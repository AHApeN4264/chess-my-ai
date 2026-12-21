import unittest
from types import SimpleNamespace

import chess

from gui.hint_overlay import ReviewOverlay


class ReviewOverlayTests(unittest.TestCase):
    def setUp(self):
        class Canvas:
            def delete(self, _tag):
                return None

            def create_rectangle(self, *_args, **_kwargs):
                return None

            def create_text(self, *_args, **_kwargs):
                return None

            def winfo_width(self):
                return 800

            def winfo_height(self):
                return 800

        self.overlay = ReviewOverlay.__new__(ReviewOverlay)
        self.overlay.canvas = Canvas()
        self.overlay.root = SimpleNamespace(
            winfo_screenwidth=lambda: 800,
            winfo_screenheight=lambda: 800)
        self.arrows = []
        self.overlay._arrow = lambda *_args: self.arrows.append(_args[-2])
        self.payload = {
            "fen": chess.STARTING_FEN,
            "played_uci": "e2e4",
            "best_uci": "d2d4",
            "board": [0, 0, 800, 800],
            "flipped": False,
            "screen": [800, 800],
            "rating": 6,
            "category": "Good",
        }

    def test_recommendation_draws_only_red_better_move(self):
        self.overlay._draw(self.payload)
        self.assertEqual(self.arrows, ["#ff5555"])

    def test_no_recommendation_draws_no_move_arrow(self):
        self.payload["best_uci"] = self.payload["played_uci"]
        self.overlay._draw(self.payload)
        self.assertEqual(self.arrows, [])


if __name__ == "__main__":
    unittest.main()
