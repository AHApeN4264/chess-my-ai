"""Click-mode end-to-end tests with a FakeMouse backend.

pyautogui is module-swapped (attribute lookup happens at call time, so
no production refactor is needed for testability): every physical
mouse call is recorded, nothing moves.

Covers §21-26: drag == exactly 1 press-drag-release, clicks == exactly
2 clicks, performance preservation, capture/castling/promotion, retry
stays in-mode (never silently falls back to click-click), GUI values
map to runtime modes, and the startup log label.
"""

import threading
import unittest

import chess

import pyautogui
from screen_autoplay import ScreenAutoPlayer


class FakeMouseBackend:
    """Records moveTo/click/mouseDown/mouseUp/position/size."""

    def __init__(self, fail_down_once=False):
        self.events = []
        self.fail_down_once = bool(fail_down_once)
        self._down_failed = False

    def moveTo(self, x, y, duration=0.0):
        self.events.append(("moveTo", round(float(x)), round(float(y))))

    def click(self, x=None, y=None):
        self.events.append(("click", x, y))

    def mouseDown(self, *a, **k):
        if self.fail_down_once and not self._down_failed:
            self._down_failed = True
            raise RuntimeError("injected mouseDown failure")
        self.events.append(("mouseDown",))

    def mouseUp(self, *a, **k):
        self.events.append(("mouseUp",))

    def position(self):
        class _P:
            x = 100
            y = 100
        return _P()

    def size(self):
        class _S:
            width = 2560
            height = 1600
        return _S()

    def kinds(self):
        return [e[0] for e in self.events]


class ClickModeCase(unittest.TestCase):
    def _player(self,Fen=None, click_mode="auto", performance=False):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = chess.Board(Fen) if Fen else chess.Board()
        p.click_mode = ScreenAutoPlayer._normalize_click_mode(click_mode)
        p.performance = bool(performance)
        p.human_clicks = False
        p.stealth = False
        p.turbo = False
        p.dry_click = False
        p.stop_event = threading.Event()
        p._clicks = 0
        p._ai_move_count = 1
        p._session_moves = 0
        p.log = lambda *a, **k: None
        p._move_coords = lambda mv: (100, 100, 200, 200)
        p._input_window_ready = lambda points=None: True
        p._input_board_box = lambda: (0, 0, 2560, 1600)
        p._mouse_quiet = lambda max_wait=0.5: True
        p._cursor_near = lambda x, y: True
        p._select_promotion_queen_mouse = lambda m, x, y: True
        p._last_input = {}
        return p

    def _swap(self, fake):
        self._saved = {}
        for name in ("moveTo", "click", "mouseDown", "mouseUp",
                     "position", "size"):
            self._saved[name] = getattr(pyautogui, name)
            setattr(pyautogui, name, getattr(fake, name))
        self.addCleanup(self._restore)

    def _restore(self):
        for name, fn in self._saved.items():
            setattr(pyautogui, name, fn)

    def test_click_1_drag_exact_sequence(self):
        # CLICK-1: drag == moveTo, mouseDown x1, moveTo, mouseUp x1,
        # and zero click() calls.
        p = self._player(click_mode="drag")
        fake = FakeMouseBackend()
        self._swap(fake)
        ok = p._click_move(chess.Move.from_uci("e2e4"))
        self.assertTrue(ok)
        kinds = fake.kinds()
        self.assertEqual(kinds.count("mouseDown"), 1)
        self.assertEqual(kinds.count("mouseUp"), 1)
        self.assertEqual(kinds.count("click"), 0)
        self.assertEqual(kinds[0], "moveTo")
        self.assertEqual(kinds[1], "mouseDown")
        self.assertEqual(kinds[2], "moveTo")
        self.assertEqual(kinds[3], "mouseUp")

    def test_click_2_two_clicks_exact(self):
        # CLICK-2: clicks == click x2, zero drag presses.
        p = self._player(click_mode="clicks")
        fake = FakeMouseBackend()
        self._swap(fake)
        ok = p._click_move(chess.Move.from_uci("e2e4"))
        self.assertTrue(ok)
        kinds = fake.kinds()
        self.assertEqual(kinds.count("click"), 2)
        self.assertEqual(kinds.count("mouseDown"), 0)
        self.assertEqual(kinds.count("mouseUp"), 0)

    def test_click_3_performance_drag_stays_drag(self):
        p = self._player(click_mode="drag", performance=True)
        fake = FakeMouseBackend()
        self._swap(fake)
        self.assertTrue(p._click_move(chess.Move.from_uci("e2e4")))
        kinds = fake.kinds()
        self.assertEqual(kinds.count("mouseDown"), 1)
        self.assertEqual(kinds.count("click"), 0)

    def test_click_4_performance_clicks_stay_clicks(self):
        p = self._player(click_mode="clicks", performance=True)
        fake = FakeMouseBackend()
        self._swap(fake)
        self.assertTrue(p._click_move(chess.Move.from_uci("e2e4")))
        kinds = fake.kinds()
        self.assertEqual(kinds.count("click"), 2)
        self.assertEqual(kinds.count("mouseDown"), 0)

    def _run_mode(self, Fen, mode, uci):
        p = self._player(Fen=Fen, click_mode=mode)
        fake = FakeMouseBackend()
        self._swap(fake)
        ok = p._click_move(chess.Move.from_uci(uci))
        return ok, fake.kinds()

    def test_click_5_capture_both_modes(self):
        fen = ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR "
               "w KQkq - 0 2")
        ok, kinds = self._run_mode(fen, "drag", "e4d5")
        self.assertTrue(ok)
        self.assertEqual(kinds.count("mouseDown"), 1)
        self.assertEqual(kinds.count("click"), 0)

    def test_click_5b_capture_clicks(self):
        fen = ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR "
               "w KQkq - 0 2")
        ok, kinds = self._run_mode(fen, "clicks", "e4d5")
        self.assertTrue(ok)
        self.assertEqual(kinds.count("click"), 2)
        self.assertEqual(kinds.count("mouseDown"), 0)

    def test_click_6_castling_drag(self):
        fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
        ok, kinds = self._run_mode(fen, "drag", "e1g1")
        self.assertTrue(ok)
        self.assertEqual(kinds.count("mouseDown"), 1)
        self.assertEqual(kinds.count("click"), 0)

    def test_click_6b_castling_clicks(self):
        fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
        ok, kinds = self._run_mode(fen, "clicks", "e1g1")
        self.assertTrue(ok)
        self.assertEqual(kinds.count("click"), 2)
        self.assertEqual(kinds.count("mouseDown"), 0)

    def _run_promo(self, mode):
        fen = "8/P7/8/8/8/1k6/8/4K3 w - - 0 1"
        p = self._player(Fen=fen, click_mode=mode)
        called = []
        p._select_promotion_queen_mouse = (
            lambda m, x, y: called.append(m.uci()) or True)
        fake = FakeMouseBackend()
        self._swap(fake)
        ok = p._click_move(chess.Move.from_uci("a7a8q"))
        return ok, fake.kinds(), called

    def test_click_7_promotion_drag(self):
        ok, kinds, called = self._run_promo("drag")
        self.assertTrue(ok)
        self.assertEqual(called, ["a7a8q"])
        self.assertEqual(kinds.count("mouseDown"), 1)
        self.assertEqual(kinds.count("click"), 0)

    def test_click_7b_promotion_clicks(self):
        ok, kinds, called = self._run_promo("clicks")
        self.assertTrue(ok)
        self.assertEqual(called, ["a7a8q"])
        self.assertEqual(kinds.count("click"), 2)
        self.assertEqual(kinds.count("mouseDown"), 0)

    def test_click_8_retry_stays_in_mode(self):
        # CLICK-8: failed drag retries with drag, never click-click.
        # (The injected failure raises before recording; the except
        # path still releases the button, so mouseUp x2. Proof of the
        # retry is 3x moveTo with zero clicks.)
        p = self._player(click_mode="drag")
        fake = FakeMouseBackend(fail_down_once=True)
        self._swap(fake)
        ok = p._click_move(chess.Move.from_uci("e2e4"))
        self.assertTrue(ok)
        kinds = fake.kinds()
        self.assertEqual(kinds.count("moveTo"), 3)
        self.assertEqual(kinds.count("mouseDown"), 1)
        self.assertEqual(kinds.count("mouseUp"), 2)
        self.assertEqual(kinds.count("click"), 0)

    def test_click_9_gui_drag_value(self):
        # CLICK-9: launcher "1 нажатие" value maps to drag runtime.
        p = ScreenAutoPlayer(model_path=None, side="white", depth=5,
                             movetime=300, click_mode="drag",
                             log=lambda *a, **k: None)
        try:
            self.assertEqual(p.click_mode, "drag")
        finally:
            try:
                p.request_stop("test")
            except Exception:
                pass

    def test_click_10_gui_clicks_value(self):
        # CLICK-10: launcher "2 клика" value maps to clicks runtime.
        p = ScreenAutoPlayer(model_path=None, side="white", depth=5,
                             movetime=300, click_mode="clicks",
                             log=lambda *a, **k: None)
        try:
            self.assertEqual(p.click_mode, "clicks")
        finally:
            try:
                p.request_stop("test")
            except Exception:
                pass

    def test_click_11_labels(self):
        # CLICK-11: explicit modes never log AUTO.
        self.assertEqual(ScreenAutoPlayer._click_mode_label("drag"),
                         "1 НАЖАТИЕ (drag)")
        self.assertEqual(ScreenAutoPlayer._click_mode_label("clicks"),
                         "2 КЛИКА (click-click)")
        self.assertEqual(ScreenAutoPlayer._click_mode_label("auto"), "AUTO")
        for alias in ("1", "one", "single", "press", "dragonly"):
            self.assertEqual(
                ScreenAutoPlayer._normalize_click_mode(alias), "drag")
        for alias in ("2", "two", "double", "click", "click-click"):
            self.assertEqual(
                ScreenAutoPlayer._normalize_click_mode(alias), "clicks")
        self.assertEqual(ScreenAutoPlayer._normalize_click_mode("???"),
                         "auto")

    def test_dry_click_no_physical(self):
        # Section 27: dry_click logs only, zero physical events either mode.
        for mode in ("drag", "clicks"):
            p = self._player(click_mode=mode)
            p.dry_click = True
            fake = FakeMouseBackend()
            self._swap(fake)
            try:
                self.assertTrue(p._click_move(chess.Move.from_uci("e2e4")))
            finally:
                self._restore()
            self.assertEqual(fake.events, [])

    def test_hint_mode_refuses_mouse_input(self):
        p = self._player(click_mode="drag")
        p.hint_mode = True
        fake = FakeMouseBackend()
        self._swap(fake)
        self.assertFalse(p._click_move(chess.Move.from_uci("e2e4")))
        self.assertEqual(fake.events, [])


if __name__ == "__main__":
    unittest.main()
