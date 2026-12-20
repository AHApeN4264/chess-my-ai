










import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import chess
import chess.engine
import cv2
import numpy as np

from screen_autoplay import (
    DEFAULT_PROFILE, PROFILES, LegalRoiTracker, RealtimeController,
    TimingLedger, extract_roi,
)


def render(board, flipped=False):
    image = np.zeros((384, 384, 3), np.uint8)
    for sq in chess.SQUARES:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        row, column = (rank, 7 - file) if flipped else (7 - rank, file)
        x, y = column * 48, row * 48
        image[y:y + 48, x:x + 48] = 190 if (file + rank) % 2 else 145
        piece = board.piece_at(sq)
        if piece:
            color = (245,) * 3 if piece.color else (25,) * 3
            radius = 6 + piece.piece_type
            cv2.circle(image, (x + 24, y + 24), radius, color, 3)
            cv2.line(image, (x + 10, y + 12 + piece.piece_type * 3), (x + 36, y + 12 + piece.piece_type * 3), color, 3)
    return image


GEOMETRY = (0, 0, 384, False)
BOARD_HWND = 424242


class SyntheticScreen:
    def __init__(self, board=None):
        self.board = board.copy(stack=True) if board is not None else chess.Board()
        self.seq = 0
        self.rev = 1
        self.geometry_version = (0, 0, 384)

    def push(self, move):
        self.board.push(move)
        self.rev += 1

    def snap(self):
        self.seq += 1
        frame = render(self.board)
        return SimpleNamespace(
            roi=frame, frame=frame, capture_seq=self.seq, content_rev=self.rev,
            geometry_version=self.geometry_version,
            capture_started_ns=time.perf_counter_ns(),
            age=lambda: 0.001)


class FakeScreenInput:


    def __init__(self, screen, controller_box):
        self.screen = screen
        self.controller_box = controller_box
        self.clicks = []
        self.wrong_inputs = 0
        self.duplicate_inputs = 0

    def window_identity(self):
        return ("w1",)

    def click(self, x, y):
        controller = self.controller_box.get("controller")
        pending = getattr(controller, "pending", None) if controller else None
        self.clicks.append((x, y))

        if pending is not None and len(self.clicks) % 2 == 0:
            try:
                if pending["move"] in self.screen.board.legal_moves:
                    self.screen.push(pending["move"])
                else:
                    self.wrong_inputs += 1
            except Exception:
                self.wrong_inputs += 1

    def drag(self, source, destination):
        controller = self.controller_box.get("controller")
        pending = getattr(controller, "pending", None) if controller else None
        self.clicks.append((source, destination))
        if pending is not None:
            try:
                if pending["move"] in self.screen.board.legal_moves:
                    self.screen.push(pending["move"])
                else:
                    self.wrong_inputs += 1
            except Exception:
                self.wrong_inputs += 1


def _stockfish():
    root = Path(__file__).resolve().parent.parent
    candidates = sorted((root / "stockfish").rglob("stockfish*.exe"))
    if not candidates:
        return None
    try:
        return chess.engine.SimpleEngine.popen_uci(str(candidates[0]))
    except Exception:
        return None


def _build_controller(side, screen, input_backend, hwnd_fn, profile_name=DEFAULT_PROFILE):
    import screen_autoplay as rt
    player_board = screen.board.copy(stack=True)
    states = []
    player = SimpleNamespace(
        side=side, board=player_board, flipped=False,
        geom=SimpleNamespace(left=0, top=0, size=384),
        stop_event=threading.Event(), dry_click=False, hint_mode=False,
        click_mode="clicks", log=lambda message: None,
        move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
        _sync_searches_started=0, _sync_moves_ready=0,
        _clicks=0, _tracker=None, _trusted_legal_lineage=False,
        _screen_state_verified=True, _screen_state_proof="e2e",
        _last_move_uci=None, engine_mode="stockfish",
        latency=SimpleNamespace(update=lambda **kwargs: None))
    player._normalize_click_mode = lambda mode: "clicks"
    player._set_state = lambda state: states.append(state)
    player._capture_to_input_xy = lambda x, y: (int(x), int(y))
    player._board_push = lambda move: (player.board.push(move), True)[1]
    player._mark_progress = lambda label: None
    player._match_ply = lambda move, info: None
    player._publish_status = lambda: None
    player._match_ply_async = lambda move, info: True
    player._control_snapshot = lambda: {}
    player._control_note_input_done = lambda before, uci: None
    import contextlib as _contextlib_mock
    player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
    player._select_promotion_queen_mouse = lambda move, x, y: True
    player._sf_lock = threading.Lock()
    engine = _stockfish()
    if engine is None:
        raise unittest.SkipTest("stockfish binary unavailable")
    player.stockfish = engine
    from screen_autoplay import DeadlineSearch
    tracker = LegalRoiTracker(player_board, extract_roi(render(screen.board)), GEOMETRY)
    controller = RealtimeController.__new__(RealtimeController)
    controller.player = player
    controller.profile = PROFILES[profile_name]
    def wait_full_after(previous_seq, timeout=0.25):
        snap = screen.snap()
        while snap.capture_seq <= previous_seq:
            snap = screen.snap()
        return snap

    controller.broker = SimpleNamespace(
        grab_stats=lambda: {"fps": 165.0},
        request_full_frame=lambda: None,
        latest=lambda: None,
        wait_full_after=wait_full_after)
    controller.input = input_backend
    controller.window = ("w1",)
    controller.ledger = TimingLedger()
    controller.tracker = tracker
    controller.seq = 0
    controller.skipped_frames = 0
    controller.recoveries = 0
    controller.recovery_durations_ms = []
    controller.overlay_recoveries = []
    controller.profile_changes = []
    controller.frames_processed = 0
    controller.frames_skipped_identical = 0
    controller._feat_cache = None
    controller._start_ns = time.perf_counter_ns()
    controller._start_monotonic = time.monotonic()
    controller._last_execute_block = None
    controller._last_window_block = None
    controller._last_block_reason = None
    controller._last_block_log_ns = 0
    controller._block_started_ns = None
    controller._block_reason_started = None
    controller.board_hwnd = BOARD_HWND
    controller.coordinates = {sq: (10 + sq, 20) for sq in chess.SQUARES}
    controller.pending = None
    controller._source_selected = None
    from screen_autoplay import FailureCooldown
    controller.cooldown = FailureCooldown()
    controller._cooldown_log_ns = 0
    controller._recover_fails = 0
    controller._last_settle_ms = None
    controller.turn_detected_ns = None
    controller.opponent_detection_ms = None
    controller.position_update_ms = None
    controller.pending_sanity = None
    controller._last_verify_info = {}
    controller._vision_lock = threading.Lock()
    controller.search = DeadlineSearch(engine)

    def fake_fresh(timeout=0.2):
        snap = screen.snap()
        controller.skipped_frames += 0
        controller.seq = snap.capture_seq
        return snap

    controller.fresh = fake_fresh
    saved = (rt.hwnd_at_point, rt.hwnd_title)
    rt.hwnd_at_point = hwnd_fn
    rt.hwnd_title = lambda hwnd, limit=80: (
        "Overlay" if hwnd != BOARD_HWND else "Board")
    for _ in range(controller._GEOMETRY_SAMPLE_COUNT):
        controller._geometry_follow()
    if controller._geom_follow_status != "stable":
        _restore_hwnd(saved)
        engine.quit()
        raise AssertionError(
            f"synthetic-geometry-not-stable:{controller._geometry_proof_reason}")
    screen.geometry_version = tuple(controller.geometry()[:3])
    return controller, player, states, engine, saved


def _restore_hwnd(saved):
    import screen_autoplay as rt
    rt.hwnd_at_point, rt.hwnd_title = saved


def _opponent_commit(controller, screen, move):

    for _ in range(12):
        snap = controller.fresh(0.05)
        features, _ = controller._roi_features(snap)
        if features is None:
            continue
        transition = controller.tracker.observe(
            features, snap.capture_seq, snap.capture_started_ns, GEOMETRY)
        if transition is not None and transition.move == move:
            detected = controller.tracker.first_change_ns or snap.capture_started_ns
            controller.opponent_detection_ms = (time.perf_counter_ns() - detected) / 1e6
            controller.turn_detected_ns = detected
            assert controller.commit(transition, features), "opponent commit failed"
            return True

    snap = controller.fresh(0.05)
    features, _ = controller._roi_features(snap)
    if features is not None and controller._legal_readopt(features):
        return True
    return False


def _run_short_game(side, max_plies, overlay_at=None, profile_name=DEFAULT_PROFILE):
    screen = SyntheticScreen()
    box = {}
    fake_input = FakeScreenInput(screen, box)
    hwnd_state = {"overlay": False}

    def hwnd_fn(x, y):
        return 777 if hwnd_state["overlay"] else BOARD_HWND

    controller, player, states, engine, saved = _build_controller(
        side, screen, fake_input, hwnd_fn, profile_name)
    box["controller"] = controller
    try:

        plies = 0
        if side == "black":
            opp = engine.play(screen.board, chess.engine.Limit(time=0.03)).move
            screen.push(opp)
            assert _opponent_commit(controller, screen, opp), "initial opponent commit failed"
            plies += 1
        clicks_before_overlay = 0
        while plies < max_plies and not player.board.is_game_over():
            if overlay_at is not None and plies == overlay_at:
                hwnd_state["overlay"] = True

                clicks_before_overlay = len(fake_input.clicks)
                ok = controller.execute()
                assert not ok, "execute must block while overlay covers the board"
                assert str(controller._last_execute_block).startswith("click-blocked:")
                assert controller.pending is not None, "pending move must survive overlay"
                assert len(fake_input.clicks) == clicks_before_overlay, "no clicks under overlay"
                assert controller.can_analyze(), "analysis must stay allowed under overlay"
                hwnd_state["overlay"] = False

                searches = player._sync_searches_started
                ok = controller.execute()
                assert ok, f"execute must resume after overlay healed: {controller._last_execute_block}"
                assert player._sync_searches_started == searches, "pending must be reused, not researched"
                plies += 1
                if player.board.is_game_over():
                    break
            else:
                if player.board.turn != (side == "white"):
                    opp = engine.play(screen.board, chess.engine.Limit(time=0.03)).move
                    screen.push(opp)
                    assert _opponent_commit(controller, screen, opp), f"opponent commit failed ply={plies}"
                    plies += 1
                    continue
                ok = controller.execute()
                assert ok, f"AI execute failed ply={plies}: {controller._last_execute_block}"
                plies += 1
        return {"plies": plies, "fen": player.board.fen(),
                "clicks": len(fake_input.clicks),
                "wrong_inputs": fake_input.wrong_inputs,
                "states": states,
                "game_over": player.board.is_game_over(),
                "result": player.board.result() if player.board.is_game_over() else "*"}
    finally:
        _restore_hwnd(saved)
        try:
            engine.quit()
        except Exception:
            pass


class TestSyntheticE2E(unittest.TestCase):
    def test_white_short_game_plays_through_pipeline(self):
        summary = _run_short_game("white", max_plies=6)
        self.assertGreaterEqual(summary["plies"], 6)
        self.assertGreater(summary["clicks"], 0)
        self.assertEqual(summary["wrong_inputs"], 0)

    def test_black_short_game_plays_through_pipeline(self):
        summary = _run_short_game("black", max_plies=6)
        self.assertGreaterEqual(summary["plies"], 6)
        self.assertGreater(summary["clicks"], 0)
        self.assertEqual(summary["wrong_inputs"], 0)

    def test_overlay_pause_resume_keeps_pending(self):
        summary = _run_short_game("white", max_plies=4, overlay_at=2)
        self.assertGreaterEqual(summary["plies"], 4)
        self.assertEqual(summary["wrong_inputs"], 0)

    def test_stable_profile_short_game(self):
        summary = _run_short_game("white", max_plies=4, profile_name="60 Hz Stable")
        self.assertGreaterEqual(summary["plies"], 4)
        self.assertEqual(summary["wrong_inputs"], 0)


if __name__ == "__main__":
    unittest.main()
