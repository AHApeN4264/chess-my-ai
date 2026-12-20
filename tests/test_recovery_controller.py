import os
import threading
import time
import unittest
from types import SimpleNamespace

import chess

from screen_autoplay import extract_roi
from tests.test_realtime_recovery_regressions import (
    GEOMETRY,
    make_controller,
    make_tracker,
    mock_player,
    render,
)


def fresh_roi(board):
    roi = render(board)

    def one_frame(timeout=0.2):
        return SimpleNamespace(roi=roi, capture_seq=1,
                               capture_started_ns=time.perf_counter_ns(),
                               content_rev=1,
                               geometry_version=(0, 0, 384),
                               age=lambda: 0.001)

    return one_frame


class TestCommitLineageGuard(unittest.TestCase):
    def test_mismatch_preserves_last_confirmed_board(self):
        board = chess.Board()
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        after_wrong = board.copy(stack=False)
        after_wrong.push_uci("d2d4")
        transition = SimpleNamespace(move=chess.Move.from_uci("e2e4"),
                                     fen=after_wrong.fen())
        features = extract_roi(render(board))
        before_fen = player.board.fen()
        before_stack = len(player.board.move_stack)
        self.assertFalse(controller.commit(transition, features, own=True))
        self.assertEqual(player.board.fen(), before_fen)
        self.assertEqual(len(player.board.move_stack), before_stack)

    def test_matching_lineage_still_commits(self):
        board = chess.Board()
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        transition = SimpleNamespace(move=chess.Move.from_uci("e2e4"),
                                     fen=after.fen())
        features = extract_roi(render(after))
        self.assertTrue(controller.commit(transition, features, own=True))
        self.assertEqual(player.board.fen(), after.fen())


class TestLineageHoldTerminal(unittest.TestCase):
    def test_repeated_mismatch_holds_with_explicit_error(self):
        board = chess.Board()
        diverged = board.copy(stack=False)
        diverged.push_uci("e2e4")
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(diverged))
        for _ in range(8):
            self.assertFalse(controller.execute())
            self.assertEqual(controller._last_execute_block, "lineage-mismatch")
        self.assertIsNotNone(getattr(controller, "_lineage_hold", None))
        self.assertTrue(any("RECOVERY HOLD" in m for m in events))
        holds = sum(1 for m in events if "RECOVERY HOLD" in m)
        self.assertEqual(holds, 1)
        self.assertIsNone(controller.pending)

    def test_hold_clears_on_position_change(self):
        board = chess.Board()
        diverged = board.copy(stack=False)
        diverged.push_uci("e2e4")
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(diverged))
        for _ in range(8):
            controller.execute()
        self.assertIsNotNone(controller._lineage_hold)
        player.board.push_uci("e2e4")
        controller.tracker = make_tracker(player.board.copy(stack=False))
        controller.turn_detected_ns = time.perf_counter_ns()
        controller._last_execute_block = None
        controller.execute()
        self.assertIsNone(getattr(controller, "_lineage_hold", None))


@unittest.skipUnless(os.name == "nt", "requires Win32 HWND visibility path")
class TestOverlayIdentity(unittest.TestCase):
    def setUp(self):
        import screen_autoplay as rt
        self.rt = rt
        self.saved = (rt.hwnd_at_point, rt.hwnd_title, rt.hwnd_process_name)

    def tearDown(self):
        self.rt.hwnd_at_point, self.rt.hwnd_title, self.rt.hwnd_process_name = self.saved

    def _controller(self):
        board = chess.Board()
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        controller.board_hwnd = 100
        controller.board_process = "chrome.exe"
        controller.board_title = "Game - Google Chrome"
        return controller

    def test_recreated_window_is_not_adopted_by_matching_process_and_title(self):
        controller = self._controller()
        self.rt.hwnd_at_point = lambda x, y: 200
        self.rt.hwnd_title = lambda hwnd, limit=80: "Game - Google Chrome"
        self.rt.hwnd_process_name = lambda hwnd: "chrome.exe"
        state, detail = controller.board_visibility()
        self.assertEqual(state, "COVERED")
        self.assertTrue(str(detail).startswith("board-covered:"))
        self.assertEqual(controller.board_hwnd, 100)

    def test_foreign_overlay_still_blocked(self):
        controller = self._controller()
        self.rt.hwnd_at_point = lambda x, y: 300
        self.rt.hwnd_title = lambda hwnd, limit=80: "Snipping Tool Overlay"
        self.rt.hwnd_process_name = lambda hwnd: "snippingtool.exe"
        state, detail = controller.board_visibility()
        self.assertEqual(state, "COVERED")
        self.assertTrue(str(detail).startswith("board-covered:"))
        self.assertIn("Snipping Tool Overlay", str(detail))
        self.assertEqual(controller.board_hwnd, 100)

    def test_transient_window_never_latched(self):
        controller = self._controller()
        controller.board_hwnd = None
        seen = {"n": 0}

        def flip(x, y):
            seen["n"] += 1
            return 100 if seen["n"] == 1 else 200

        self.rt.hwnd_at_point = flip
        self.rt.hwnd_title = lambda hwnd, limit=80: "x"
        self.rt.hwnd_process_name = lambda hwnd: "chrome.exe"
        state, detail = controller.board_visibility()
        self.assertEqual(state, "COVERED")
        self.assertEqual(detail, "board-unknown")
        self.assertIsNone(controller.board_hwnd)


class TestWatchOnlyPending(unittest.TestCase):
    def test_resend_becomes_watch_only_without_reclick_or_research(self):
        import screen_autoplay as rt
        board = chess.Board()
        player, events = mock_player(board.copy(stack=True))
        tracker = make_tracker(board)
        controller = make_controller(player, tracker)
        controller.fresh = fresh_roi(board)
        clicks = []
        controller.input = SimpleNamespace(window_identity=lambda: ("w1",),
                                           click=lambda x, y: clicks.append((x, y)),
                                           drag=lambda s, d: None)
        controller.search = SimpleNamespace(
            engine=object(),
            choose=lambda *a: (_ for _ in ()).throw(AssertionError("research")))
        controller._inputs_issued = {(tracker.revision, "e2e4"): 2}
        controller._last_search_diag = {"move_uci": "e2e4",
                                        "diag": {"depth": 8},
                                        "think_ms": 10.0,
                                        "revision": tracker.revision}
        controller.turn_detected_ns = time.perf_counter_ns()
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        try:
            self.assertFalse(controller.execute())
            self.assertEqual(controller._last_execute_block, "own_transition_not_seen")
            self.assertEqual(clicks, [])
            self.assertFalse(any("pending created" in m for m in events))
        finally:
            rt.hwnd_at_point, rt.hwnd_title = saved


class TestTrackerReinitialization(unittest.TestCase):
    def test_reused_revision_drops_issued_moves_from_previous_tracker(self):
        import screen_autoplay as rt
        board = chess.Board()
        for uci in ("e2e4", "c7c5", "d2d4", "d7d6"):
            board.push_uci(uci)
        player, _ = mock_player(board.copy(stack=True))
        player._screen_state_verified = True
        player._detected_board_hwnd = 424242
        player.geom.center = lambda square, flipped: (
            chess.square_file(square) * 48 + 24,
            (7 - chess.square_rank(square)) * 48 + 24)
        controller = make_controller(player, make_tracker(board))
        controller.geometry = lambda: GEOMETRY
        controller._inputs_issued = {(2, "e2e4"): 1}
        controller.pending = {"revision": 2, "move": chess.Move.from_uci("e2e4")}
        frames = {"seq": 0}
        roi = render(board)

        def fresh(timeout=0.2):
            frames["seq"] += 1
            return SimpleNamespace(
                roi=roi,
                capture_seq=frames["seq"],
                capture_started_ns=time.perf_counter_ns(),
                geometry_version=GEOMETRY[:3],
                age=lambda: 0.001)

        controller.fresh = fresh
        saved = rt.hwnd_at_point
        rt.hwnd_at_point = lambda x, y: 424242
        try:
            self.assertTrue(controller.initialize())
        finally:
            rt.hwnd_at_point = saved

        self.assertEqual(controller._inputs_issued, {})
        self.assertIsNone(controller.pending)
        controller.tracker.revision = 2
        move = chess.Move.from_uci("g1f3")
        _, _, _, block = controller._resolve_issued_input_hold(
            move, {}, 2, board, time.perf_counter_ns(), player, None, 0.0)
        self.assertIsNone(block)


if __name__ == "__main__":
    unittest.main()
