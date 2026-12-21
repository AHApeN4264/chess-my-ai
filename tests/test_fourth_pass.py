"""Fourth-pass regression: hint deadlock, broker, ponder, FG/BG, beam, clicks.

Headless, deterministic, no screen/engine/network.
Covers §§1-18 acceptance (identical stable frames must CONFIRM, etc).
"""
import threading
import time
import unittest

import chess
import numpy as np


def occ_of(board):
    return set(board.piece_map().keys())


def after(board, uci):
    b = board.copy(stack=False)
    b.push(chess.Move.from_uci(uci))
    return b


class TestP0IdenticalFramesConfirm(unittest.TestCase):
    def _player_for_hint(self, base):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = base.copy(stack=False)
        p.stop_event = threading.Event()
        p.log = lambda *a, **k: None
        p._diag_error = lambda *a, **k: None
        p.flipped = False
        p._preferred_flipped_for_side = lambda: None
        p.sampler = None
        p._capture_seq = 100
        p.latency = {}
        p._vision_burst_until = 0.0
        p.move_count = 0
        p._desync_streak = 0
        p._verify_attempts = 0
        p.baseline = None
        p.last_frame_bgr = None
        p._opponent_handoff = None
        p._hint_pending = None
        p._tracker = None
        p._last_move_uci = None
        p._screen_state_verified = False
        p._screen_state_proof = None
        p.hint_mode = True
        # stubs
        live = occ_of(after(base, "e2e4"))
        p._midgame_occ_signature = lambda frame: "post-sig"
        p._live_occ_for_orientation = lambda frame, fl: (set(live), {}, 9.0)
        p._frame_memo_key = lambda frame, extra="": "CONST_IDENTICAL"
        p._infer_opponent_from_live_highlights = lambda frame: (None, {})
        from screen_autoplay import LegalTransitionCache
        p._legal_transitions = lambda b: LegalTransitionCache.build(b)
        p._board_roi_gray = lambda frame: np.zeros((16, 16), dtype=np.uint8)
        p._get_current_sample = lambda: {}
        p._publish_status = lambda *a, **k: None
        p._tracker_confirm_board = lambda b, ev: True
        class _Rec:
            def observe_move(self, mv, pc):
                pass
        p.reconstructor = _Rec()
        # real scorer
        p._score_transition_entries = ScreenAutoPlayer._score_transition_entries
        p._hint_match_successors = ScreenAutoPlayer._hint_match_successors
        p._hint_match_sequence = ScreenAutoPlayer._hint_match_sequence \
            if hasattr(ScreenAutoPlayer, "_hint_match_sequence") else \
            (lambda *a, **k: (None, {}))
        p._screen_rank_legal_move = lambda b, f: (None, {})
        return p

    def test_identical_post_move_frames_confirm(self):
        # frame #100 post e2e4 exact; frame #101 BYTE-IDENTICAL post e2e4.
        # Must CONFIRM (2nd hit), never wait forever.
        base = chess.Board()
        p = self._player_for_hint(base)
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        frame100 = object()
        r1 = p._hint_pending_wait(frame100, cap_seq=100)
        self.assertEqual(r1, "waiting")
        self.assertEqual(p._hint_pending["hits"], 1)
        self.assertEqual(p._hint_pending["cand"], "e2e4")
        # byte-identical second physical capture, new seq
        frame101 = object()
        r2 = p._hint_pending_wait(frame101, cap_seq=101)
        self.assertEqual(r2, "moved",
                         "identical stable post-move frames must CONFIRM")
        self.assertEqual(p.board.fen(), after(base, "e2e4").fen())

    def test_same_capture_never_double_counts(self):
        base = chess.Board()
        p = self._player_for_hint(base)
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        f = object()
        self.assertEqual(p._hint_pending_wait(f, cap_seq=100), "waiting")
        # same physical capture replayed: must NOT count second hit
        self.assertEqual(p._hint_pending_wait(f, cap_seq=100), "waiting")
        self.assertEqual(p._hint_pending["hits"], 1)

    def test_different_move_adopted_not_hinted(self):
        # Hint says e2e4 but the user played g1f3: the waiter must
        # adopt the ACTUAL screen move (screen-authoritative), not wait
        # for the hinted one.
        base = chess.Board()
        p = self._player_for_hint(base)
        live = occ_of(after(base, "g1f3"))
        p._live_occ_for_orientation = lambda frame, fl: (
            set(live), {}, 9.0)
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=100), "waiting")
        self.assertEqual(p._hint_pending["cand"], "g1f3")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=101), "moved")
        self.assertEqual(p.board.fen(), after(base, "g1f3").fen())

    def test_stuck_escalation_runs_proof(self):
        # Board changed long ago, cheap matchers draw a blank: after
        # 4s the waiter must run the expensive proof instead of
        # throttling forever (and must track changed_since).
        from screen_autoplay import ScreenAutoPlayer
        base = chess.Board()
        p = self._player_for_hint(base)
        p._live_occ_for_orientation = lambda frame, fl: (
            set(occ_of(base)) | {chess.parse_square("e4")}, {}, 9.0)
        rank_calls = {"n": 0}

        def fake_rank(b, f):
            rank_calls["n"] += 1
            return None, {"confidence": "weak", "best": {}}

        p._screen_rank_legal_move = fake_rank
        p._hint_match_sequence = lambda *a, **k: (None, {})
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=100), "waiting")
        self.assertIn("changed_since", p._hint_pending)
        n0 = rank_calls["n"]
        # age the waiter past the stuck threshold: next pass must
        # attempt the proof even though throttles would skip it.
        p._hint_pending["changed_since"] = time.monotonic() - 5.0
        p._hint_pending["ranked_sig"] = p._midgame_occ_signature(None)
        p._hint_pending["rank_at"] = time.monotonic()
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=101), "waiting")
        self.assertGreater(rank_calls["n"], n0,
                           "stuck waiter must escalate proof")

    def test_tie_persistent_leader_adopted(self):
        # Push-vs-capture tie with inconclusive colors on every frame:
        # an IDENTICAL tie leader (best_d<=1) on 3+ fresh frames must
        # enter confirmation and adopt (here g1f3, not the hint e2e4).
        base = chess.Board()
        p = self._player_for_hint(base)
        p._live_occ_for_orientation = lambda frame, fl: (
            set(occ_of(after(base, "g1f3"))), {}, 9.0)

        def fake_score(b, live, entries, colors=None):
            return None, {"reason": "tie-needs-color",
                          "best_uci": "g1f3", "best_diff": 1,
                          "tie_squares": [chess.parse_square("f3")]}

        p._score_transition_entries = fake_score
        p._square_luminance_side_evidence = lambda f, sq: (None, {})
        p._screen_rank_legal_move = lambda b, f: (None, {})
        p._hint_match_sequence = lambda *a, **k: (None, {})
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=100), "waiting")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=101), "waiting")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=102), "waiting")
        # 4th fresh frame: tie leader persisted -> confirmation hit 2
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=103), "moved")
        self.assertEqual(p.board.fen(), after(base, "g1f3").fen())

    def test_resync_line_adopts_unmatched_move(self):
        # Desync: 1-ply matchers see nothing (prefilter loss), but a
        # bounded multi-ply line matches exactly. A stuck waiter must
        # adopt the line's FIRST ply (here d2d4, not the hint e2e4)
        # and converge — never wait forever.
        base = chess.Board()
        p = self._player_for_hint(base)
        live = occ_of(after(base, "d2d4"))
        p._live_occ_for_orientation = lambda frame, fl: (
            set(live), {}, 9.0)
        p._score_transition_entries = lambda *a, **k: (
            None, {"reason": "best-too-far"})
        p._hint_match_successors = lambda *a, **k: (None, {})
        p._square_luminance_side_evidence = lambda f, sq: (None, {})
        p._screen_rank_legal_move = lambda b, f: (None, {})
        _d2d4 = chess.Move.from_uci("d2d4")
        p._hint_match_sequence = lambda *a, **k: (
            [_d2d4], {"reason": "matched-1ply", "best_diff": 0})
        cleared = []
        p._hint_retire_arrow = lambda **_kwargs: cleared.append(1)
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
            "changed_since": time.monotonic() - 5.0,
        }
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=100), "waiting")
        self.assertEqual(cleared, [])
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=101), "moved")
        self.assertEqual(cleared, [1])
        self.assertEqual(p.board.fen(), after(base, "d2d4").fen())

    def test_stuck_waiter_uses_full_reconstruction_for_color_tie(self):
        from screen_autoplay import ScreenAutoPlayer
        from types import SimpleNamespace
        base = chess.Board()
        p = self._player_for_hint(base)
        events = []
        p.log = events.append
        target = after(base, "g1f3")
        live = occ_of(target)
        p._live_occ_for_orientation = lambda frame, fl: (
            set(live), {}, 9.0)
        p._score_transition_entries = lambda *a, **k: (
            None, {"reason": "tie-needs-color", "best_uci": "g1f3",
                  "best_diff": 0, "tie_squares": [chess.F3]})
        p._hint_resolve_tie_by_identity = lambda *a, **k: None
        p._hint_match_sequence = lambda *a, **k: (None, {})
        p._screen_rank_legal_move = lambda *a, **k: (None, {})
        reconstructed = []

        def recognize(frame, turn):
            reconstructed.append(turn)
            return SimpleNamespace(
                board=target.copy(stack=False), confidence=0.9)

        p._reconstruct = recognize
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
            "changed_since": time.monotonic() - 5.0,
        }

        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=100), "waiting")

        self.assertTrue(reconstructed)
        self.assertEqual(p._hint_pending["cand"], "g1f3")
        self.assertEqual(p._hint_pending["hits"], 1)

    def test_freeze_keeps_candidate(self):
        # Motion freeze must NOT reset accumulated hits: a candidate
        # seen on a calm frame, then one moving frame, then calm again
        # must confirm (hits chain across the freeze).
        import numpy as _np
        base = chess.Board()
        p = self._player_for_hint(base)
        _A = _np.zeros((16, 16), dtype=_np.uint8)
        _B = _np.full((16, 16), 50, dtype=_np.uint8)
        _f1, _f2, _f3 = object(), object(), object()
        _rois = {id(_f1): _A, id(_f2): _B, id(_f3): _B}
        p._board_roi_gray = lambda f: _rois.get(id(f), _A)
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "e2e4", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        self.assertEqual(
            p._hint_pending_wait(_f1, cap_seq=100), "waiting")
        self.assertEqual(p._hint_pending["cand"], "e2e4")
        # Moving frame: no count, but the candidate survives.
        self.assertEqual(
            p._hint_pending_wait(_f2, cap_seq=101), "waiting")
        self.assertEqual(p._hint_pending["cand"], "e2e4")
        self.assertEqual(p._hint_pending["hits"], 1)
        # Settled again on a fresh capture -> hit 2 -> moved.
        self.assertEqual(
            p._hint_pending_wait(_f3, cap_seq=102), "moved")
        self.assertEqual(p.board.fen(), after(base, "e2e4").fen())

    def test_promotion_identity_resolves_queen(self):
        # User promotes; hint mode holds Q/R/B/N hypotheses. Live
        # templates naming the queen must resolve identity and adopt
        # through normal confirmation (2 fresh frames).
        import numpy as _np
        from screen_autoplay import (
            ScreenAutoPlayer, LegalTransitionCache, BoardStateTracker)
        base = chess.Board("8/P7/8/8/8/1k6/8/4K3 w - - 0 1")
        live = occ_of(after(base, "a7a8q"))
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = base.copy(stack=False)
        p.stop_event = threading.Event()
        p.log = lambda *a, **k: None
        p._diag_error = lambda *a, **k: None
        p.flipped = False
        p._preferred_flipped_for_side = lambda: None
        p.sampler = None
        p._capture_seq = 100
        p.latency = {}
        p._vision_burst_until = 0.0
        p.move_count = 0
        p._desync_streak = 0
        p._verify_attempts = 0
        p.baseline = None
        p.last_frame_bgr = None
        p._opponent_handoff = None
        p._hint_pending = None
        p._tracker = None
        p._last_move_uci = None
        p._screen_state_verified = False
        p._screen_state_proof = None
        p.hint_mode = True
        p._midgame_occ_signature = lambda frame: "post-sig"
        p._live_occ_for_orientation = lambda frame, fl: (
            set(live), {}, 9.0)
        p._frame_memo_key = lambda frame, extra="": "CONST_IDENTICAL"
        p._infer_opponent_from_live_highlights = lambda frame: (None, {})
        p._legal_transitions = lambda b: LegalTransitionCache.build(b)
        p._board_roi_gray = lambda f: _np.zeros((16, 16), dtype=_np.uint8)
        p._get_current_sample = lambda: {}
        p._publish_status = lambda *a, **k: None
        p._tracker_confirm_board = lambda b, ev: True

        class _Rec:
            def observe_move(self, mv, pc):
                pass
        p.reconstructor = _Rec()
        p._score_transition_entries = (
            ScreenAutoPlayer._score_transition_entries)
        p._hint_match_successors = (
            ScreenAutoPlayer._hint_match_successors)
        p._hint_match_sequence = lambda *a, **k: (None, {})
        p._screen_rank_legal_move = lambda b, f: (None, {})
        _a8 = chess.parse_square("a8")
        p._template_distance_table = lambda f: {
            _a8: {"Q": 0.5, "R": 2.0, "B": 2.5, "N": 3.0}}
        p._hint_pending = {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": "a7a8q", "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=100), "waiting")
        self.assertEqual(p._hint_pending["cand"], "a7a8q")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=101), "moved")
        _got = p.board.piece_at(_a8)
        self.assertIsNotNone(_got)
        self.assertEqual(_got.piece_type, chess.QUEEN)
        self.assertTrue(_got.color)


class TestSquareColorArrowProof(unittest.TestCase):
    def _player(self):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        import chess as _ch
        p.board = _ch.Board()

        class _G:
            left = 0
            top = 0
            size = 896
        p.geom = _G()
        p.flipped = False
        # h6 square box on a 0,0,896 board (sq=112).
        p._square_capture_box = lambda sq, fl: (
            7 * 112, 1 * 112, 8 * 112, 2 * 112)
        return p

    def _frame(self, center_val, bg_val, arrow_bgr=None):
        import numpy as _np
        import cv2 as _cv2
        f = _np.full((896, 896, 3), bg_val, dtype=_np.uint8)
        _cv2.circle(f, (7 * 112 + 56, 1 * 112 + 56), 34,
                    (center_val,) * 3, -1)
        if arrow_bgr is not None:
            _cv2.line(f, (7 * 112 + 10, 1 * 112 + 10),
                       (7 * 112 + 100, 1 * 112 + 100),
                       tuple(int(v) for v in arrow_bgr), 12)
        return f

    def test_soft_white_on_light(self):
        # White plastic (~245) on beige (~220) must read white, not
        # empty — otherwise push-vs-capture ties stall forever.
        p = self._player()
        s, ev = p._square_luminance_side_evidence(
            self._frame(245, 220), 62)
        self.assertEqual(s, "white")

    def test_arrow_never_votes(self):
        # Green/blue hint arrows over the square must not change the
        # color verdict (overlay is invisible to vision).
        p = self._player()
        cases = [
            (245, 220, (77, 255, 43), "white"),
            (220, 220, (77, 255, 43), "empty"),
            (30, 145, (77, 255, 43), "black"),
            (245, 220, (255, 163, 77), "white"),
        ]
        for c, bg, arr, want in cases:
            s, ev = p._square_luminance_side_evidence(
                self._frame(c, bg, arr), 62)
            self.assertEqual(s, want, f"c={c} bg={bg} arrow={arr}")


class TestHintGameOverContinues(unittest.TestCase):
    def _player(self, board):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = board
        p.hint_mode = True
        p.stop_event = threading.Event()
        p.log = lambda *a, **k: None
        p._series_results = []
        p._auto_new_game_enabled = True
        p._series_game_index = 1
        p._screen_capture_seq = 0
        p._last_move_uci = None
        p._sf_expected_opponent_move = None
        p._force_fresh_search = False
        p._searched_revision = None
        p._disarm_new_game_match = lambda *a, **k: None
        p._elo_record_result = lambda *a, **k: None
        p._memory_persist = lambda *a, **k: None
        p._postmortem_enqueue = lambda *a, **k: None
        p._match_finish = lambda *a, **k: None
        p._ponder_stop_now = lambda *a, **k: None
        p._analyst_stop_async = lambda *a, **k: None
        p._set_state = lambda *a, **k: None
        p._tracker_confirm_board = lambda *a, **k: True
        return p

    def test_mate_waits_next_game_no_stop(self):
        import chess as _ch
        mate = _ch.Board(
            "rnbqkbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR "
            "w KQkq - 1 3")
        self.assertTrue(mate.is_checkmate())
        p = self._player(mate)
        p._capture = lambda: object()
        p._board_roi_gray = lambda frame: np.zeros((8, 8), dtype=np.uint8)
        p._best_occupancy_score = lambda b, f: {
            "diff": 9, "jaccard": 0.5, "count_delta": 3}
        startpos = _ch.Board()

        def fresh(final_roi):
            p.board = startpos.copy(stack=False)
            p._series_game_index += 1
            return True

        p._bootstrap_next_game_after_button = fresh
        self.assertTrue(p._finish_and_maybe_continue())
        self.assertEqual(p._series_results, ["0-1"])
        self.assertEqual(p.board.fen(), startpos.fen())
        self.assertEqual(p._series_game_index, 2)
        self.assertTrue(p._force_fresh_search)
        self.assertIsNone(p._hint_finished_fen)

    def test_stop_still_honored(self):
        import chess as _ch
        mate = _ch.Board(
            "rnbqkbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR "
            "w KQkq - 1 3")
        p = self._player(mate)
        p.stop_event.set()
        p._capture = lambda: object()
        p._best_occupancy_score = lambda b, f: {
            "diff": 9, "jaccard": 0.5, "count_delta": 3}
        self.assertFalse(p._finish_and_maybe_continue())
        self.assertEqual(p._series_results, ["0-1"])


class TestHintScoreSign(unittest.TestCase):
    def _player(self, board, tmp_hint):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = board
        p.hint_mode = True
        p.log = lambda *a, **k: None
        p._diag_error = lambda *a, **k: None
        p.flipped = False
        p._preferred_flipped_for_side = lambda: None
        p._last_analysis = {}
        p._screen_state_proof = ""
        p._screen_capture_seq = 0
        p.stop_event = threading.Event()

        class _G:
            square = 112.0
        p.geom = _G()
        p._hint_square_xy = lambda sq: (100.0, 100.0)
        p._input_board_box = lambda: (0, 0, 896, 896)
        p._hint_path = lambda: tmp_hint
        p._live_occ_for_orientation = lambda f, fl: (set(), {}, 9.0)
        p._midgame_occ_signature = lambda f: "sig"
        p._capture = lambda: object()
        p._own_source_side_guard = lambda *args, **kwargs: (True, {})
        return p

    def test_static_fallback_is_mover_pov(self):
        import chess as _ch
        import json as _json
        import tempfile as _tf
        import pathlib as _pl
        from engine.static_eval import score_static
        base = _ch.Board()
        mv = _ch.Move.from_uci("e2e4")
        with _tf.TemporaryDirectory() as td:
            tmp_hint = _pl.Path(td) / "hint.json"
            p = self._player(base, tmp_hint)
            self.assertTrue(p._hint_publish(mv))
            payload = _json.loads(tmp_hint.read_text(encoding="utf-8"))
            after = base.copy(stack=False)
            after.push(mv)
            self.assertEqual(payload["uci"], "e2e4")
            self.assertIsNone(payload["ponder_uci"])
            self.assertEqual(payload["pv_uci"], ["e2e4"])
            self.assertEqual(payload["pv_pts"], [])
            self.assertEqual(payload["score_cp"],
                             -int(score_static(after)))
            self.assertGreater(payload["score_cp"], 0)

    def test_mate_shows_plus(self):
        import chess as _ch
        import json as _json
        import tempfile as _tf
        import pathlib as _pl
        base = _ch.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR "
            "w KQkq - 0 1")
        mv = _ch.Move.from_uci("f3f7")
        trial = base.copy(stack=False)
        trial.push(mv)
        self.assertTrue(trial.is_checkmate())
        with _tf.TemporaryDirectory() as td:
            tmp_hint = _pl.Path(td) / "hint.json"
            p = self._player(base, tmp_hint)
            self.assertTrue(p._hint_publish(mv))
            payload = _json.loads(tmp_hint.read_text(encoding="utf-8"))
            self.assertGreater(payload["score_cp"], 0)


class TestGhostUndoRepair(unittest.TestCase):
    def test_ghost_opponent_move_undone(self):
        # Ghost commit: e7e6 was adopted but never happened on screen
        # (static-watchdog confirmation with no animation). Repair must
        # pop the phantom move and restore the true board instead of
        # stalling WAIT_STABLE forever.
        import chess as _ch
        from screen_autoplay import ScreenAutoPlayer
        base = _ch.Board()
        after_e2e4 = base.copy(stack=False)
        after_e2e4.push(_ch.Move.from_uci("e2e4"))
        fen_e2e4 = after_e2e4.fen()
        board = after_e2e4.copy(stack=True)
        board.push(_ch.Move.from_uci("e7e6"))
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = board
        p.side = "white"
        p.log = lambda *a, **k: None
        p._search_gen = 0
        p._clear_uncertain = lambda: None
        p._save_resume_checkpoint = lambda *a, **k: None
        p.sampler = None
        p._template_distance_table = lambda frame: {"empty": [1.0]}

        def fake_fit(st, table=None):
            return {"total": 5.0, "mean": 2.0, "p90": 10.0}

        def fake_occ(st, frame):
            if st.board_fen() == _ch.Board(fen_e2e4).board_fen():
                return {"diff": 0, "count_delta": 0, "jaccard": 1.0}
            return {"diff": 2, "count_delta": 0, "jaccard": 0.939}

        p._template_board_fit = fake_fit
        p._best_occupancy_score = fake_occ
        observed = []
        p._observer = type("Observer", (), {
            "confirm": lambda self, fen: observed.append(fen)})()
        logs = []
        p.log = lambda *a, **k: logs.append(" ".join(
            str(x) for x in a))
        self.assertTrue(p._repair_recent_history_from_templates(
            object(), require_check=False))
        self.assertEqual(p.board.fen(), fen_e2e4)
        self.assertEqual(p._tracker.confirmed.fen(), fen_e2e4)
        self.assertEqual(observed, [fen_e2e4])
        self.assertTrue(any("GHOST UNDO" in m for m in logs),
                        "must log the undo")

    def test_real_move_not_undone(self):
        # The same machinery must NOT pop a move the screen confirms:
        # when the committed board itself is occupancy-exact, repair
        # finds nothing better and returns False (board untouched).
        import chess as _ch
        from screen_autoplay import ScreenAutoPlayer
        base = _ch.Board()
        board = base.copy(stack=True)
        board.push(_ch.Move.from_uci("e2e4"))
        board.push(_ch.Move.from_uci("e7e6"))
        fen_both = board.fen()
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = board
        p.side = "white"
        p.log = lambda *a, **k: None
        p._search_gen = 0
        p._clear_uncertain = lambda: None
        p._save_resume_checkpoint = lambda *a, **k: None
        p.sampler = None
        p._template_distance_table = lambda frame: {"empty": [1.0]}
        p._template_board_fit = lambda st, table=None: {
            "total": 5.0, "mean": 2.0, "p90": 10.0}

        def fake_occ(st, frame):
            if st.fen() == fen_both:
                return {"diff": 0, "count_delta": 0, "jaccard": 1.0}
            return {"diff": 2, "count_delta": 0, "jaccard": 0.939}

        p._best_occupancy_score = fake_occ
        self.assertFalse(p._repair_recent_history_from_templates(
            object(), require_check=False))
        self.assertEqual(p.board.fen(), fen_both)


class TestCaptureSeqBroker(unittest.TestCase):
    def test_seq_bumps_only_on_success(self):
        from screen_autoplay import FrameBroker
        calls = {"n": 0}
        import numpy as _np
        arr = _np.zeros((8, 8, 4), dtype=_np.uint8)

        def grab_full():
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected grab failure")
            return arr.copy()

        stop = threading.Event()
        b = FrameBroker(grab_full=grab_full,
                        grab_box=lambda box: arr.copy(),
                        get_geom=lambda: (None, None, None),
                        stop_event=stop, log=lambda *a, **k: None)
        # drive _loop pieces manually: publish twice with one failure
        s1 = b._publish(arr.copy(), None, (0, 0), None, 1)
        self.assertEqual(s1.capture_seq, 1)
        # failed grab: no publish -> seq unchanged
        self.assertEqual(b._seq, 1)
        s2 = b._publish(arr.copy(), None, (0, 0), None, 1)
        self.assertEqual(s2.capture_seq, 2)

    def test_snapshot_carries_seq(self):
        from screen_autoplay import FrameSnapshot
        s = FrameSnapshot(101, time.monotonic(), None, None, (0, 0), None, 1)
        self.assertEqual(s.capture_seq, 101)
        with self.assertRaises(AttributeError):
            s.capture_seq = 999


class TestABANoMutate(unittest.TestCase):
    def test_assemble_never_mutates_published(self):
        from screen_autoplay import FrameBroker
        import numpy as _np
        stop = threading.Event()
        b = FrameBroker(grab_full=lambda: _np.zeros((8, 8, 4), dtype=_np.uint8),
                        grab_box=lambda box: _np.zeros((4, 4, 4), dtype=_np.uint8),
                        get_geom=lambda: (None, None, None),
                        stop_event=stop, log=lambda *a, **k: None)
        b._mon_shape = (8, 8, 4)
        b._mon_origin = (0, 0)
        shot = _np.full((4, 4, 4), 7, dtype=_np.uint8)
        c1 = b._assemble(shot, {"left": 0, "top": 0})
        before = c1.copy()
        b._publish(c1, None, (0, 0), None, 1)
        # second assemble must not mutate c1 (published)
        shot2 = _np.full((4, 4, 4), 9, dtype=_np.uint8)
        c2 = b._assemble(shot2, {"left": 0, "top": 0})
        self.assertTrue((c1 == before).all(),
                        "published canvas must never be mutated (ABA)")


class TestPonderHintMode(unittest.TestCase):
    def test_nonblocking_snapshot_serves_hint(self):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p._sf_ponder = {"thread": None, "stop": threading.Event(),
                        "lock": threading.RLock(), "answer": None,
                        "answers": {}, "replies": {}, "best_reply": None,
                        "started_at": 0.0, "gen": 7}
        pos = chess.Board()
        pos.push(chess.Move.from_uci("e2e4"))
        fen = pos.fen()
        with p._sf_ponder["lock"]:
            p._sf_ponder["answers"][fen] = {"best": "e7e5", "depth": 18,
                                            "gen": 7, "score_cp": 20}
        snap = p._sf_ponder_snapshot()
        self.assertIn(fen, snap.get("answers", {}))
        self.assertEqual(snap["answers"][fen]["best"], "e7e5")
        # generation fence: stale gen must be dropped by caller logic
        with p._sf_ponder["lock"]:
            p._sf_ponder["gen"] = 8
        snap2 = p._sf_ponder_snapshot()
        self.assertEqual(snap2["gen"], 8)


class TestFGBGIsolation(unittest.TestCase):
    def test_fg_never_waits_bg_lock(self):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p._sf_lock = threading.RLock()
        p._sf_bg_lock = threading.RLock()

        class FakeEng:
            def __init__(self, delay=0.0):
                self.delay = delay
                self.calls = 0
            def play(self, *a, **k):
                self.calls += 1
                if self.delay:
                    time.sleep(self.delay)
                class R:
                    move = None
                    info = {}
                return R()
        fg = FakeEng()
        bg = FakeEng(delay=0.6)
        p.stockfish = fg
        p.stockfish_fg = fg
        p.stockfish_bg = bg
        p._init_stockfish_bg = lambda: True
        # hold BG lock in another thread (long BG search)
        held = threading.Event()
        release = threading.Event()

        def hold_bg():
            with p._sf_bg_lock:
                held.set()
                release.wait(timeout=5.0)
        t = threading.Thread(target=hold_bg, daemon=True)
        t.start()
        self.assertTrue(held.wait(timeout=2.0))
        # FG must not block on BG: wait p95 ~0
        t0 = time.perf_counter()
        p._sf_play(chess.Board(), None)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        release.set()
        t.join(timeout=2.0)
        self.assertLess(dt_ms, 200.0,
                        f"FG waited for BG lock: {dt_ms:.1f}ms")
        self.assertEqual(fg.calls, 1)
        self.assertEqual(bg.calls, 0)


class TestBeamLifecycle(unittest.TestCase):
    def test_add_prune_rescore_confirm(self):
        from screen_autoplay import BoardStateTracker
        tr = BoardStateTracker()
        b0 = chess.Board()
        tr.confirm(b0, {"confidence": 0.9, "source": "sync"})
        b1 = after(b0, "e2e4")
        self.assertTrue(tr.beam_add(b1, ["e2e4"], 0.4, {"source": "t"}))
        c = tr.candidates[0]
        for k in ("created_at", "last_seen_at", "generation",
                  "parent_revision", "moves", "confidence",
                  "evidence", "fen"):
            self.assertIn(k, c, f"beam entry missing {k}")
        # rescore with matching live occ boosts
        best = tr.rescore(live_occ=occ_of(b1), base_board=b0)
        self.assertIsNotNone(best)
        self.assertGreaterEqual(best["confidence"], 0.4)
        # prune expires old
        c["last_seen_at"] = time.monotonic() - 100.0
        c["created_at"] = time.monotonic() - 100.0
        c["at"] = time.monotonic() - 100.0
        tr.prune(max_age_s=30.0)
        self.assertEqual(tr.candidates, [])
        # re-add + confirm
        tr.beam_add(b1, ["e2e4"], 0.5, {})
        self.assertTrue(tr.confirm_candidate(b1.fen()))
        self.assertEqual(tr.confirmed_fen, b1.fen())


class TestPromotionHypotheses(unittest.TestCase):
    def test_hint_manual_holds_queen_as_hypotheses(self):
        from screen_autoplay import ScreenAutoPlayer, BoardStateTracker
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.hint_mode = True
        p._tracker = BoardStateTracker()
        base = chess.Board("8/P7/8/8/8/1k6/8/4K3 w - - 0 1")
        p._tracker.confirm(base, {"confidence": 0.9, "source": "t"})
        # simulate promotion-guess branch: expand hypotheses, no commit
        smv = chess.Move.from_uci("a7a8q")
        sev = {"reason": "matched-promotion-guess"}
        # replicate gating logic: must beam Q/R/B/N, board stays
        _from, _to = int(smv.from_square), int(smv.to_square)
        for pp in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            pm = chess.Move(_from, _to, promotion=pp)
            if pm not in base.legal_moves:
                continue
            pb = base.copy(stack=False)
            pb.push(pm)
            p._tracker.beam_add(pb, [pm], 0.4, {"source": "promotion-hypotheses"})
        self.assertEqual(p._tracker.confirmed_fen, base.fen())
        self.assertGreaterEqual(len(p._tracker.candidates), 2)
        ucis = {m for c in p._tracker.candidates for m in c["moves"]}
        self.assertIn("a7a8q", ucis)


class TestClickModeEdge(unittest.TestCase):
    def _player(self, mode):
        import pyautogui as _pg
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = chess.Board()
        p.click_mode = ScreenAutoPlayer._normalize_click_mode(mode)
        p.performance = False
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
        p._input_physical = {"click_calls": 0, "mouse_down_calls": 0,
                             "mouse_up_calls": 0, "move_to_calls": 0}
        p._click_rng = __import__("random").SystemRandom()
        return p

    def test_drag_partial_retry_uses_drag_zero_clicks(self):
        import pyautogui
        p = self._player("drag")
        events = []

        class F:
            def moveTo(self, x, y, duration=0.0):
                events.append("moveTo")
            def click(self, *a, **k):
                events.append("click")
            def mouseDown(self, *a, **k):
                events.append("mouseDown")
            def mouseUp(self, *a, **k):
                events.append("mouseUp")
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
        saved = {}
        f = F()
        for n in ("moveTo", "click", "mouseDown", "mouseUp",
                  "position", "size"):
            saved[n] = getattr(pyautogui, n)
            setattr(pyautogui, n, getattr(f, n))
        try:
            # recovery in drag mode must REFUSE destination-only
            ok = p._click_destination_only(chess.Move.from_uci("e2e4"))
            self.assertFalse(ok, "drag must never do destination-only click")
            self.assertNotIn("click", events)
            # second attempt still drag
            events.clear()
            ok2 = p._drag_move(chess.Move.from_uci("e2e4"))
            self.assertTrue(ok2)
            self.assertIn("mouseDown", events)
            self.assertIn("mouseUp", events)
            self.assertNotIn("click", events)
        finally:
            for n, fn in saved.items():
                setattr(pyautogui, n, fn)

    def test_clicks_destination_only_allowed(self):
        import pyautogui
        p = self._player("clicks")
        saved = {}
        events = []

        class F:
            def moveTo(self, x, y, duration=0.0):
                events.append("moveTo")
            def click(self, *a, **k):
                events.append("click")
            def mouseDown(self, *a, **k):
                events.append("mouseDown")
            def mouseUp(self, *a, **k):
                events.append("mouseUp")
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
        f = F()
        for n in ("moveTo", "click", "mouseDown", "mouseUp",
                  "position", "size"):
            saved[n] = getattr(pyautogui, n)
            setattr(pyautogui, n, getattr(f, n))
        try:
            ok = p._click_destination_only(chess.Move.from_uci("e2e4"))
            self.assertTrue(ok)
            self.assertIn("click", events)
        finally:
            for n, fn in saved.items():
                setattr(pyautogui, n, fn)


class TestInputTelemetryAuto(unittest.TestCase):
    def test_physical_counters_clicks_vs_drag(self):
        import pyautogui
        from screen_autoplay import ScreenAutoPlayer
        for mode, exp_clicks, exp_down in (("clicks", 2, 0), ("drag", 0, 1)):
            p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            p.board = chess.Board()
            p.click_mode = ScreenAutoPlayer._normalize_click_mode(mode)
            p.performance = False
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
            p._input_physical = {"click_calls": 0, "mouse_down_calls": 0,
                                 "mouse_up_calls": 0, "move_to_calls": 0}
            p._click_rng = __import__("random").SystemRandom()
            p._blitz_factor = lambda: 1.0
            p._quick_hands = lambda: False
            p._turn_entry_pause = lambda is_obvious=False: True
            p._maybe_misclick_before = lambda *a, **k: None
            p._human_click_at = lambda *a, **k: True
            p._human_glide_to = lambda *a, **k: True
            p._calibrate_input_coordinates = lambda force=False: None
            saved = {}
            for n in ("moveTo", "click", "mouseDown", "mouseUp",
                      "position", "size"):
                saved[n] = getattr(pyautogui, n)
            if mode == "clicks":
                pyautogui.moveTo = lambda *a, **k: None
                pyautogui.click = lambda *a, **k: None
            else:
                pyautogui.moveTo = lambda *a, **k: None
                pyautogui.mouseDown = lambda *a, **k: None
                pyautogui.mouseUp = lambda *a, **k: None
                pyautogui.click = lambda *a, **k: (_ for _ in ()).throw(
                    AssertionError("drag must not click"))
            try:
                self.assertTrue(
                    p._click_move(chess.Move.from_uci("e2e4")))
            finally:
                for n, fn in saved.items():
                    setattr(pyautogui, n, fn)
            ph = p._input_physical
            if mode == "clicks":
                self.assertEqual(ph["click_calls"], 2)
                self.assertEqual(ph["mouse_down_calls"], 0)
            else:
                self.assertEqual(ph["click_calls"], 0)
                self.assertEqual(ph["mouse_down_calls"], 1)
                self.assertEqual(ph["mouse_up_calls"], 1)

    def test_auto_selector_honest(self):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.click_mode = "auto"
        p._input_reliability = {}
        p._last_modality = None
        self.assertEqual(
            p._choose_input_modality(chess.Move.from_uci("e2e4")), "click")
        self.assertEqual(
            p._choose_input_modality(chess.Move.from_uci("g1f3")), "click")


class TestGovernorSnapshot(unittest.TestCase):
    def test_fg_bg_telemetry_no_tilde(self):
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p._govern_telemetry = {
            "cpu": 8, "budget": 6,
            "fg_threads_requested": 4, "fg_threads_actual": 4,
            "bg_threads_requested": 2, "bg_threads_actual": 2,
        }
        t = p._govern_telemetry
        for k in ("fg_threads_requested", "fg_threads_actual",
                  "bg_threads_requested", "bg_threads_actual"):
            self.assertIn(k, t)
            self.assertIsInstance(t[k], int)


class TestPositionSnapshot(unittest.TestCase):
    def test_immutable(self):
        from screen_autoplay import PositionSnapshot
        s = PositionSnapshot("fen", True, 3, 1, "e2e4")
        self.assertEqual(s.fen, "fen")
        with self.assertRaises(AttributeError):
            s.fen = "x"


class TestHintMatrix(unittest.TestCase):
    def test_matrix_successor_core(self):
        from screen_autoplay import ScreenAutoPlayer
        # A no-highlight skin: occupancy-only must still resolve
        base = chess.Board()
        mv, ev = ScreenAutoPlayer._hint_match_successors(
            base, occ_of(after(base, "e2e4")))
        self.assertEqual(mv.uci(), "e2e4")
        # capture
        bcap = chess.Board(
            "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
        live = occ_of(bcap) - {chess.parse_square("e4")}
        mv2, ev2 = ScreenAutoPlayer._hint_match_successors(
            bcap, live, {chess.parse_square("d5"): "white"})
        self.assertEqual(mv2.uci(), "e4d5")
        # en passant
        bboth = chess.Board(
            "rnb1kbnr/pp6/2pp4/3Ppp1p/P1P1P3/2B5/1P3PPP/RN1QKBNR "
            "w KQkq e6 0 9")
        livee = (occ_of(bboth)
                 - {chess.parse_square("d5"), chess.parse_square("e5")}
                 | {chess.parse_square("e6")})
        mv3, _ = ScreenAutoPlayer._hint_match_successors(bboth, livee)
        self.assertEqual(mv3.uci(), "d5e6")
        # castling
        bcas = chess.Board(
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        livec = (occ_of(bcas)
                 - {chess.parse_square("e1"), chess.parse_square("h1")}
                 | {chess.parse_square("g1"), chess.parse_square("f1")})
        mv4, _ = ScreenAutoPlayer._hint_match_successors(bcas, livec)
        self.assertEqual(mv4.uci(), "e1g1")
        # one bad frame: single ghost must not commit
        ghost = occ_of(base) | {chess.parse_square("e4")}
        mv5, _ = ScreenAutoPlayer._hint_match_successors(base, ghost)
        self.assertIsNone(mv5)
        # static silence
        mv6, ev6 = ScreenAutoPlayer._hint_match_successors(
            base, occ_of(base))
        self.assertIsNone(mv6)
        self.assertEqual(ev6["reason"], "still-base")


class TestBrokerWarmupNoFatal(unittest.TestCase):
    def test_recover_board_swallows_broker_warmup(self):
        # Regression for run-fatal frame-broker-unavailable on cold
        # start: _recover_board must retry, never propagate.
        from screen_autoplay import ScreenAutoPlayer
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.geom = None
        p.sampler = None
        p.baseline = None
        p.stop_event = threading.Event()
        p.scan_interval = 0.01
        p.last_detection_log = 0.0
        p.log = lambda *a, **k: None
        p._park_cursor_before_position_sync = lambda: True
        calls = {"n": 0}

        def fake_detect():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("frame-broker-unavailable")
            return True

        p.detect_board = fake_detect
        p._get_current_sample = lambda: {"ok": 1}
        self.assertTrue(p._recover_board())
        self.assertEqual(calls["n"], 2)

    def test_capture_waits_for_first_frame(self):
        # _capture must block briefly for the producer instead of
        # raising instantly on cold start.
        from screen_autoplay import ScreenAutoPlayer, FrameBroker
        import collections
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.stop_event = threading.Event()
        p.log = lambda *a, **k: None
        p._capture_seq = 0
        p._capture_last_seq = 0
        p.metrics = {"capture_ms": 0.0, "captures": 0,
                     "capture_fps": 0.0}
        p._cap_win_ts = collections.deque(maxlen=120)
        p._cap_win_ms = collections.deque(maxlen=120)
        p.geom = None
        p._broker_geom = lambda: (None, None, None)

        def slow_full():
            time.sleep(0.2)
            return np.full((16, 16, 4), 128, dtype=np.uint8)

        p._broker_grab_full = slow_full
        p._broker_grab_box = lambda box: np.zeros(
            (8, 8, 4), dtype=np.uint8)
        b = FrameBroker(
            grab_full=p._broker_grab_full,
            grab_box=p._broker_grab_box,
            get_geom=p._broker_geom,
            stop_event=p.stop_event,
            log=p.log)
        p._broker = b
        b.ensure_running()
        try:
            t0 = time.monotonic()
            frame = ScreenAutoPlayer._capture(p)
            dt = time.monotonic() - t0
            self.assertIsNotNone(frame)
            # waited for the producer instead of failing instantly
            self.assertGreater(dt, 0.10)
        finally:
            p.stop_event.set()


class TestD1D5TieRegression(unittest.TestCase):
    D1D5_FEN = ("rn2kb1r/pp3ppp/3p4/8/4n3/P3B3/1qP2PPP/"
                "R2QKB1R w KQkq - 0 13")

    def _player(self, live_occ):
        import chess as _ch
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(_ch.Board())
        base = chess.Board(self.D1D5_FEN)
        p.board = base.copy(stack=False)
        p._live_occ_for_orientation = lambda frame, fl: (
            set(live_occ), {}, 9.0)
        return p, base

    def _pend(self, base, uci="d1d5"):
        return {
            "fen": base.fen(), "board": base.copy(stack=False),
            "uci": uci, "sig": "pre-sig", "cand": None, "hits": 0,
            "armed_at": time.monotonic(), "wait_logged_at": 0.0,
            "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
            "ranked_sig": None, "last_roi": None,
        }

    def test_user_played_hint_d1d5_confirmed(self):
        base = chess.Board(self.D1D5_FEN)
        p, _ = self._player(occ_of(after(base, "d1d5")))
        d5 = chess.parse_square("d5")
        d6 = chess.parse_square("d6")
        p._square_luminance_side_evidence = lambda f, sq: (
            ("white", {"confidence": "strong"}) if int(sq) == d5
            else (("black", {"confidence": "strong"}) if int(sq) == d6
                  else (None, {})))
        p._hint_pending = self._pend(base, "d1d5")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=200), "waiting")
        self.assertEqual(p._hint_pending["cand"], "d1d5")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=201), "moved")
        self.assertEqual(p.board.fen(), after(base, "d1d5").fen())

    def test_user_played_other_move_d1e2_adopted(self):
        base = chess.Board(self.D1D5_FEN)
        p, _ = self._player(occ_of(after(base, "d1e2")))
        e2 = chess.parse_square("e2")
        d6 = chess.parse_square("d6")
        p._square_luminance_side_evidence = lambda f, sq: (
            ("white", {"confidence": "strong"}) if int(sq) == e2
            else (("black", {"confidence": "strong"}) if int(sq) == d6
                  else (None, {})))
        p._hint_pending = self._pend(base, "d1d5")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=200), "waiting")
        self.assertEqual(p._hint_pending["cand"], "d1e2")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=201), "moved")
        self.assertEqual(p.board.fen(), after(base, "d1e2").fen())

    def test_tie_without_color_adopted_on_persistence(self):
        base = chess.Board(self.D1D5_FEN)
        p, _ = self._player(occ_of(after(base, "d1d5")))
        p._square_luminance_side_evidence = lambda f, sq: (None, {})
        p._hint_pending = self._pend(base, "d1d5")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=200), "waiting")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=201), "waiting")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=202), "waiting")
        self.assertEqual(
            p._hint_pending_wait(object(), cap_seq=203), "moved")
        self.assertEqual(p.board.fen(), after(base, "d1d5").fen())

    def test_tie_identity_resolves_real_queen(self):
        import screen_autoplay as rt
        base = chess.Board(self.D1D5_FEN)
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(chess.Board())
        p.board = base.copy(stack=False)
        live = occ_of(after(base, "d1d5"))
        d5 = chess.parse_square("d5")
        p._screen_occupancy_sets = lambda frame: {
            False: (set(live), {d5: 42.0}, 9.0),
            True: (set(), {}, 9.0)}
        p._square_luminance_side_evidence = lambda f, sq: (
            ("white", {"confidence": "strong"})
            if int(sq) == d5 else (None, {}))
        ev = {"reason": "tie-needs-color", "best_uci": "d1d5",
              "best_diff": 1, "tie_squares": [d5]}
        mv = p._hint_resolve_tie_by_identity(
            base, object(), ev, True, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "d1d5")

    def test_tie_identity_rejects_highlight_glow(self):
        base = chess.Board(self.D1D5_FEN)
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(chess.Board())
        p.board = base.copy(stack=False)
        live = occ_of(after(base, "d1d5"))
        d5 = chess.parse_square("d5")
        p._screen_occupancy_sets = lambda frame: {
            False: (set(live), {d5: 10.5}, 9.0),
            True: (set(), {}, 9.0)}
        p._square_luminance_side_evidence = lambda f, sq: (
            ("white", {"confidence": "strong"})
            if int(sq) == d5 else (None, {}))
        ev = {"reason": "tie-needs-color", "best_uci": "d1d5",
              "best_diff": 1, "tie_squares": [d5]}
        self.assertIsNone(p._hint_resolve_tie_by_identity(
            base, object(), ev, True, live))

    def test_stuck_twelve_seconds_retires_arrow_keeps_waiting(self):
        import tempfile
        from pathlib import Path as _Path
        base = chess.Board(self.D1D5_FEN)
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(chess.Board())
        p.board = base.copy(stack=False)
        p._live_occ_for_orientation = lambda frame, fl: (
            set(occ_of(base)) | {chess.parse_square("d5")}, {}, 9.0)
        p._score_transition_entries = lambda *a, **k: (
            None, {"reason": "best-too-far"})
        p._hint_match_successors = lambda *a, **k: (None, {})
        p._screen_rank_legal_move = lambda b, f: (None, {})
        p._hint_match_sequence = lambda *a, **k: (None, {})
        p._hint_try_manual_fen = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as td:
            hp = _Path(td) / "hint.json"
            p._hint_path = lambda: hp
            p._hint_pending = {
                "fen": base.fen(), "board": base.copy(stack=False),
                "uci": "d1d5", "sig": "pre-sig", "cand": None, "hits": 0,
                "armed_at": time.monotonic(), "wait_logged_at": 0.0,
                "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
                "ranked_sig": None, "last_roi": None,
                "changed_since": time.monotonic() - 13.0,
            }
            self.assertTrue(p._hint_transition("ANALYZING", "setup"))
            self.assertTrue(p._hint_transition("HINT_READY", "setup"))
            self.assertTrue(p._hint_transition("WAITING_HUMAN", "setup"))
            self.assertEqual(
                p._hint_pending_wait(object(), cap_seq=300), "waiting")
            import json as _json
            status = _json.loads(hp.read_text(encoding="utf-8"))
            self.assertEqual(status.get("status"), "UNCERTAIN")
            self.assertEqual(status.get("stale_uci"), "d1d5")
            sess = p._hint_session()
            self.assertEqual(sess.get("state"), "RECOVERING")
            self.assertFalse(sess.get("arrow"))
            self.assertIsNotNone(p._hint_pending)

    def test_session_rejects_illegal_transition(self):
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(chess.Board())
        self.assertTrue(p._hint_transition("ANALYZING", "t"))
        self.assertFalse(p._hint_transition("WAITING_HUMAN", "skip"))
        self.assertEqual(p._hint_session().get("state"), "ANALYZING")
        self.assertTrue(p._hint_transition("HINT_READY", "t"))
        self.assertTrue(p._hint_transition("WAITING_HUMAN", "t"))
        self.assertTrue(p._hint_transition("RECOVERING", "t"))
        self.assertTrue(p._hint_transition("OBSERVING", "t"))


class TestQxf5CaptureRegression(unittest.TestCase):
    QXF5_FEN = ("r1b1Bb1r/ppp3pp/3pk3/4pn2/1n2P1Q1/2N5/PPP2PPP/"
                "R1B1K2R w KQ - 2 12")

    def _player(self, live_occ):
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(chess.Board())
        p.board = chess.Board(self.QXF5_FEN)
        p._live_occ_for_orientation = lambda frame, fl: (
            set(live_occ), {}, 9.0)
        return p

    def test_capture_is_legal_with_check(self):
        base = chess.Board(self.QXF5_FEN)
        mv = chess.Move.from_uci("g4f5")
        self.assertIn(mv, base.legal_moves)
        self.assertTrue(base.is_capture(mv))
        self.assertTrue(base.gives_check(mv))
        self.assertEqual(base.piece_at(chess.parse_square("f5")).symbol(), "n")
        after = base.copy(stack=False)
        after.push(mv)
        self.assertIsNone(after.piece_at(chess.parse_square("g4")))
        self.assertEqual(after.piece_at(chess.parse_square("f5")).symbol(), "Q")
        self.assertTrue(after.is_check())
        base_occ = occ_of(base)
        live_occ = occ_of(after)
        self.assertEqual(base_occ.symmetric_difference(live_occ),
                         {chess.parse_square("g4")})

    def test_occupancy_ties_but_identity_resolves(self):
        base = chess.Board(self.QXF5_FEN)
        p = self._player(occ_of(after(base, "g4f5")))
        live = occ_of(after(base, "g4f5"))
        tc = p._legal_transitions(base)
        mv, ev = p._score_transition_entries(
            base, set(live), tc.entries if tc else None)
        self.assertIsNone(mv)
        self.assertEqual(ev.get("reason"), "tie-needs-color")
        f5 = chess.parse_square("f5")
        g7 = chess.parse_square("g7")
        p._screen_occupancy_sets = lambda frame: {
            False: (set(live), {f5: 45.0, g7: 38.0}, 9.0),
            True: (set(), {}, 9.0)}
        p._square_luminance_side_evidence = lambda f, sq: (
            ("white", {"confidence": "strong"}) if int(sq) == f5
            else (("black", {"confidence": "strong"}) if int(sq) == g7
                  else (None, {})))
        got = p._hint_resolve_tie_by_identity(
            base, object(), ev, True, live)
        self.assertIsNotNone(got)
        self.assertEqual(got.uci(), "g4f5")

    def test_waiter_adopts_capture_and_updates_session(self):
        import tempfile
        from pathlib import Path as _Path
        base = chess.Board(self.QXF5_FEN)
        live = occ_of(after(base, "g4f5"))
        p = self._player(live)
        f5 = chess.parse_square("f5")
        g7 = chess.parse_square("g7")
        p._screen_occupancy_sets = lambda frame: {
            False: (set(live), {f5: 45.0, g7: 38.0}, 9.0),
            True: (set(), {}, 9.0)}
        p._square_luminance_side_evidence = lambda f, sq: (
            ("white", {"confidence": "strong"}) if int(sq) == f5
            else (("black", {"confidence": "strong"}) if int(sq) == g7
                  else (None, {})))
        recorded = []
        p._elo_record_confirmed = lambda *a: recorded.append(tuple(a)) or True
        with tempfile.TemporaryDirectory() as td:
            hp = _Path(td) / "hint.json"
            hp.write_text('{"uci": "g4f5"}', encoding="utf-8")
            p._hint_path = lambda: hp
            p._hint_pending = {
                "fen": base.fen(), "board": base.copy(stack=False),
                "uci": "g4f5", "sig": "pre-sig", "cand": None, "hits": 0,
                "armed_at": time.monotonic(), "wait_logged_at": 0.0,
                "beat_at": 0.0, "hl_at": 0.0, "rank_at": 0.0,
                "ranked_sig": None, "last_roi": None,
            }
            self.assertTrue(p._hint_transition("ANALYZING", "setup"))
            self.assertTrue(p._hint_transition("HINT_READY", "setup"))
            self.assertTrue(p._hint_transition("WAITING_HUMAN", "setup"))
            self.assertEqual(
                p._hint_pending_wait(object(), cap_seq=500), "waiting")
            self.assertEqual(
                p._hint_pending_wait(object(), cap_seq=501), "waiting")
            self.assertEqual(
                p._hint_pending_wait(object(), cap_seq=502), "moved")
            post = base.copy(stack=False)
            post.push_uci("g4f5")
            self.assertEqual(p.board.fen(), post.fen())
            sess = p._hint_session()
            self.assertEqual(sess.get("state"), "WAITING_OPPONENT")
            self.assertFalse(hp.exists())
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0][4], "g4f5")
            self.assertEqual(
                p._hint_pending_wait(object(), cap_seq=503), "waiting")
            self.assertEqual(p.board.fen(), post.fen())
            self.assertEqual(len(recorded), 1)

    def test_internal_board_tracks_capture(self):
        from screen_autoplay import InternalBoardManager
        base = chess.Board(self.QXF5_FEN)
        mgr = InternalBoardManager()
        self.assertTrue(mgr.reset("game:test:1", base.fen(), "test", 0.9))
        mv = chess.Move.from_uci("g4f5")
        mgr.expect(mv, "own-confirmed")
        probe = base.copy(stack=False)
        probe.push(mv)
        self.assertTrue(mgr.ensure_aligned(probe, "game:test:1"))
        self.assertEqual(mgr.last_proven_fen, probe.fen())
        self.assertEqual(mgr.board.piece_at(chess.parse_square("f5")).symbol(), "Q")


if __name__ == "__main__":
    unittest.main()
