"""LIVE replay test (§39): recorded-game scenario without a screen.

Replays startpos -> our e2e4 -> opponent d7d5 on SYNTHETIC board
frames (real geometry, real sampler, real occupancy/highlight
detectors; Stockfish/mouse/network never touched):

1. hint e2e4 publishes;
2. user e2e4 detected exactly once (no fake e2e3 commit, including
   on a mid-animation frame);
3. WAIT_USER_MOVE wait path used (no resync, no search);
4. opponent d7d5 detected;
5. internal FEN lineage exact end to end;
6. no RecursionError anywhere (no engine in this path by design).

Plus a short stress + concurrency smoke (§41).
"""

import threading
import time
import unittest

import chess
import numpy as np

from screen_autoplay import (
    BoardGeometry,
    BoardStateTracker,
    LegalTransitionCache,
    ScreenAutoPlayer,
    ScreenSampler,
)
from screen_vision import BoardReconstructor

SQ = 150
OX, OY = 100, 100
W = H = 1400
CREAM = (210, 235, 240)
GREEN = (110, 150, 100)
DARK = (45, 45, 45)
YELLOW = (0, 255, 255)


def paint(board, highlights=()):
    """Synthetic BGR board image for a chess.Board + yellow squares."""
    fr = np.full((H, W, 4), 200, np.uint8)
    for r in range(8):
        for c in range(8):
            x0, y0 = OX + c * SQ, OY + r * SQ
            fr[y0:y0 + SQ, x0:x0 + SQ, :3] = (
                GREEN if (r + c) % 2 == 0 else CREAM)
    hl = set()
    for sq in highlights or ():
        f = chess.square_file(sq)
        rk = chess.square_rank(sq)
        row, col = 7 - rk, f
        x0, y0 = OX + col * SQ, OY + row * SQ
        fr[y0:y0 + SQ, x0:x0 + SQ, :3] = YELLOW
        hl.add((row, col))
    for sq, pc in board.piece_map().items():
        f = chess.square_file(sq)
        rk = chess.square_rank(sq)
        row, col = 7 - rk, f
        cx, cy = OX + col * SQ + SQ // 2, OY + row * SQ + SQ // 2
        s = 34 if pc.piece_type == chess.PAWN else 44
        fr[cy - s:cy + s, cx - s:cx + s, :3] = DARK
    return fr


def _sq(visual_row, visual_col, flipped=False):
    return ScreenSampler.visual_to_square(visual_row, visual_col, flipped)


class ReplayPlayer:
    """Minimal live player stub: real vision, stubbed I/O."""

    def __init__(self):
        self.p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p = self.p
        p.side = "white"
        p.side_mode = "white"
        p.flipped = False
        p._auto_side_locked = True
        p.board = chess.Board()
        p.geom = BoardGeometry(OX, OY, 8 * SQ)
        p.sampler = ScreenSampler(p.geom, False)
        p.reconstructor = BoardReconstructor()
        p.stop_event = threading.Event()
        p._board_lock = threading.RLock()
        p._hint_pending = None
        p._screen_capture_seq = 0
        p._capture_seq = 0
        p._diag_error_last = {}
        p._bank_version = 0
        p._templates_untrusted = False
        p.baseline = None
        p.last_frame_bgr = None
        p.move_count = 0
        p._desync_streak = 0
        p._verify_attempts = 0
        p._last_move_uci = None
        p._screen_state_verified = True
        p._screen_state_proof = "replay"
        p._state_entered = time.monotonic()
        p._opponent_handoff = None
        p._resync_calls = []
        p.logs = []
        p.log = lambda *a, **k: p.logs.append(" ".join(
            str(x) for x in a))
        p._publish_status = lambda *a, **k: True
        p._resync_or_halt = lambda *a, **k: p._resync_calls.append(
            a) or False
        p.capture_left = 0
        p.capture_top = 0
        p._input_scale_x = 1.0
        p._input_scale_y = 1.0
        p._input_origin_x = 0.0
        p._input_origin_y = 0.0
        p._input_calibrated = True
        p._hint_path = lambda: None
        p.dry_click = False
        p.hint_mode = True
        p._last_analysis = {}
        # hint.json payload coordinates need no file here.
        p._hint_capture = None


class TestLiveReplay(unittest.TestCase):
    def _wait(self, p, frame, again_inside=True):
        r1 = p._hint_pending_wait(frame)
        if r1 == "moved" or not again_inside:
            return r1
        # Fresh physical frame: jitter INSIDE the board so the content
        # key changes (a jitter outside the ROI is the same frame).
        fr2 = frame.copy()
        fr2[OY + 5, OX + 5, 0] ^= 1
        return p._hint_pending_wait(fr2)

    def test_full_replay_e2e4_d7d5(self):
        rp = ReplayPlayer()
        p = rp.p
        # 1. hint e2e4 publishes on the startpos frame.
        f0 = paint(chess.Board())
        p._capture = lambda: f0
        mv = chess.Move.from_uci("e2e4")
        # arm pending exactly like _hint_publish does (coords real).
        p1 = p._hint_square_xy(mv.from_square)
        p2 = p._hint_square_xy(mv.to_square)
        self.assertIsNotNone(p1)
        self.assertIsNotNone(p2)
        p._hint_pending = {
            "fen": p.board.fen(),
            "board": p.board.copy(stack=True),
            "uci": "e2e4",
            "sig": p._midgame_occ_signature(f0),
            "pre_occ": set(p.board.piece_map().keys()),
            "pre_thr": 9.0,
            "flipped": False,
            "proof": "replay",
            "revision": 0,
            "cand": None, "hits": 0, "cand_key": None,
            "ranked_sig": None, "armed_at": time.monotonic(),
            "wait_logged_at": 0.0, "searched": True,
        }
        # 2. mid-animation frame (piece on BOTH e2 and e4, no
        # highlight): must NOT commit anything, esp. not e2e3.
        f_anim = paint(chess.Board())
        for sqname in ("e2", "e4"):
            sq = chess.parse_square(sqname)
            f = chess.square_file(sq)
            rk = chess.square_rank(sq)
            row, col = 7 - rk, f
            cx, cy = OX + col * SQ + SQ // 2, OY + row * SQ + SQ // 2
            f_anim[cy - 34:cy + 34, cx - 34:cx + 34, :3] = DARK
        self.assertEqual(self._wait(p, f_anim), "waiting")
        self.assertEqual(p.board.fen(), chess.Board().fen())
        # 3. settled post-move frame with highlights -> adopted once.
        b1 = chess.Board()
        b1.push(chess.Move.from_uci("e2e4"))
        f1 = paint(b1, highlights=(
            chess.parse_square("e2"), chess.parse_square("e4")))
        self.assertEqual(self._wait(p, f1), "moved")
        self.assertEqual(p.board.fen(), b1.fen())
        self.assertEqual(p._last_move_uci, "e2e4")
        self.assertEqual(p.board.move_stack[-1].uci(), "e2e4")
        self.assertIsNone(p._hint_pending)
        self.assertEqual(p._resync_calls, [])
        # 4. opponent d7d5 the same way (re-arm like a new hint).
        p._hint_pending = {
            "fen": p.board.fen(),
            "board": p.board.copy(stack=True),
            "uci": "g1f3",
            "sig": p._midgame_occ_signature(f1),
            "pre_occ": set(p.board.piece_map().keys()),
            "pre_thr": 9.0,
            "flipped": False,
            "proof": "replay",
            "revision": 1,
            "cand": None, "hits": 0, "cand_key": None,
            "ranked_sig": None, "armed_at": time.monotonic(),
            "wait_logged_at": 0.0, "searched": True,
        }
        b2 = b1.copy(stack=False)
        b2.push(chess.Move.from_uci("d7d5"))
        f2 = paint(b2, highlights=(
            chess.parse_square("d7"), chess.parse_square("d5")))
        self.assertEqual(self._wait(p, f2), "moved")
        # 5. exact FEN lineage end to end.
        self.assertEqual(p.board.fen(), b2.fen())
        self.assertEqual(
            [m.uci() for m in p.board.move_stack], ["e2e4", "d7d5"])
        self.assertEqual(p._resync_calls, [])
        # 6. tracker mirrors confirmed lineage.
        try:
            p._tracker_confirm_board(
                p.board, {"confidence": 0.9, "source": "replay"})
            self.assertEqual(p._tracker.confirmed_fen, b2.fen())
        except AttributeError:
            pass

    def test_identical_frames_confirm(self):
        # Section 1: two BYTE-IDENTICAL post-move frames from two
        # DIFFERENT physical captures must CONFIRM the move.
        # Identical pixels on a stabilized board are stability proof,
        # not a veto. (Old code waited forever here.)
        import time as _t
        rp = ReplayPlayer()
        p = rp.p
        f0 = paint(chess.Board())
        b1 = chess.Board()
        b1.push(chess.Move.from_uci("e2e4"))
        # Part A: highlighted post-move frame confirms immediately
        # via the exact_pair fast path.
        f1 = paint(b1, highlights=(
            chess.parse_square("e2"), chess.parse_square("e4")))
        p._hint_pending = {
            "fen": p.board.fen(),
            "board": p.board.copy(stack=True),
            "uci": "e2e4",
            "sig": p._midgame_occ_signature(f0),
            "pre_occ": set(p.board.piece_map().keys()),
            "pre_thr": 9.0,
            "flipped": False,
            "proof": "replay",
            "revision": 0,
            "cand": None, "hits": 0, "cand_key": None,
            "ranked_sig": None, "armed_at": _t.monotonic(),
            "wait_logged_at": 0.0, "searched": True,
        }
        self.assertEqual(
            p._hint_pending_wait(f1, cap_seq=100), "moved")
        self.assertEqual(p.board.fen(), b1.fen())
        # Part B (the Section 1 core): NO highlight involved, two
        # byte-identical frames from captures 100 and 101.
        f1b = paint(b1)
        rp2 = ReplayPlayer()
        p2 = rp2.p
        p2._hint_pending = {
            "fen": p2.board.fen(),
            "board": p2.board.copy(stack=True),
            "uci": "e2e4",
            "sig": p2._midgame_occ_signature(f0),
            "pre_occ": set(p2.board.piece_map().keys()),
            "pre_thr": 9.0,
            "flipped": False,
            "proof": "replay",
            "revision": 0,
            "cand": None, "hits": 0, "cand_key": None,
            "ranked_sig": None, "armed_at": _t.monotonic(),
            "wait_logged_at": 0.0, "searched": True,
        }
        self.assertEqual(
            p2._hint_pending_wait(f1b, cap_seq=100), "waiting")
        self.assertEqual(
            p2._hint_pending_wait(f1b, cap_seq=101), "moved")
        self.assertEqual(p2.board.fen(), b1.fen())
        # And the same physical capture twice must NOT double count
        # (delta path, no highlight involved): preset 1 hit at cap 100,
        # re-poll the identical capture -> still waiting; a new capture
        # with identical pixels -> confirmed.
        f1b = paint(b1)
        rp2 = ReplayPlayer()
        p2 = rp2.p
        p2._hint_pending = {
            "fen": p2.board.fen(),
            "board": p2.board.copy(stack=True),
            "uci": "e2e4",
            "sig": p2._midgame_occ_signature(f0),
            "pre_occ": set(p2.board.piece_map().keys()),
            "pre_thr": 9.0,
            "flipped": False,
            "proof": "replay",
            "revision": 0,
            "cand": "e2e4",
            "hits": 1,
            "cand_key": "k0",
            "cand_cap": 100,
            "ranked_sig": None,
            "armed_at": _t.monotonic(),
            "wait_logged_at": 0.0,
            "searched": True,
        }
        self.assertEqual(
            p2._hint_pending_wait(f1b, cap_seq=100), "waiting")
        self.assertEqual(p2.board.fen(), chess.Board().fen())
        self.assertEqual(
            p2._hint_pending_wait(f1b, cap_seq=101), "moved")
        self.assertEqual(p2.board.fen(), b1.fen())


class TestConcurrencySmoke(unittest.TestCase):
    def test_broker_threads_no_crash(self):
        # §41 smoke: concurrent publish + memo reads stay consistent.
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.geom = BoardGeometry(OX, OY, 8 * SQ)
        p.sampler = ScreenSampler(p.geom, False)
        p.flipped = False
        p._occ_memo = None
        p.log = lambda *a, **k: None
        f0 = paint(chess.Board())
        errs = []

        def _work(n):
            try:
                for _ in range(30):
                    m = p._screen_occupancy_sets(f0)
                    assert isinstance(m, dict)
                    p._frame_memo_key(f0)
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        ts = [threading.Thread(target=_work, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30.0)
        self.assertFalse([t for t in ts if t.is_alive()])
        self.assertEqual(errs, [])

    def test_waiter_stress_no_crash(self):
        # Short stress: 200 alternating waiter polls, stable board.
        rp = ReplayPlayer()
        p = rp.p
        f0 = paint(chess.Board())
        p._hint_pending = {
            "fen": p.board.fen(),
            "board": p.board.copy(stack=True),
            "uci": "e2e4",
            "sig": p._midgame_occ_signature(f0),
            "pre_occ": set(p.board.piece_map().keys()),
            "pre_thr": 9.0,
            "flipped": False,
            "proof": "replay",
            "revision": 0,
            "cand": None, "hits": 0, "cand_key": None,
            "ranked_sig": None, "armed_at": time.monotonic(),
            "wait_logged_at": 0.0, "searched": True,
        }
        for i in range(200):
            fr = f0 if i % 2 == 0 else f0.copy()
            if i % 2:
                fr[0, 0, 0] ^= 1
            self.assertEqual(p._hint_pending_wait(fr), "waiting")
        self.assertEqual(p.board.fen(), chess.Board().fen())


if __name__ == "__main__":
    unittest.main()
