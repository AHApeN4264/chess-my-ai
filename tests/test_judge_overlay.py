import unittest
from types import SimpleNamespace

import chess

from gui.hint_overlay import ReviewOverlay


class ReviewOverlayTests(unittest.TestCase):
    def setUp(self):
        class Canvas:
            def __init__(self):
                self.texts = []
                self.clears = 0

            def delete(self, _tag):
                self.clears += 1

            def create_rectangle(self, *_args, **_kwargs):
                return None

            def create_text(self, *_args, **_kwargs):
                self.texts.append(_kwargs.get("text", ""))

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

    def test_review_panel_stays_until_board_window_is_hidden(self):
        self.payload.update(kind="review", visible=True, status="Ход оценён")
        self.overlay._last_key = None
        self.overlay._read_hint = lambda: self.payload
        self.overlay.root.after = lambda *_args: None
        self.overlay._tick()
        self.assertIn("Судья: 6/10 · Good", self.overlay.canvas.texts)
        self.assertIn("Ход оценён", self.overlay.canvas.texts)
        self.payload["visible"] = False
        self.overlay._tick()
        self.assertIsNone(self.overlay._last_key)
        self.assertEqual(self.overlay.canvas.clears, 2)

    def test_review_visibility_rejects_explicit_hidden_state(self):
        self.assertFalse(ReviewOverlay._review_board_visible({"visible": False}))


if __name__ == "__main__":
    unittest.main()
