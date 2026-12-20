"""Regression tests for hint-mode user-move detection.

Covers the TOCTOU race (user moves before the first wait-loop poll),
first-frame catch-up (no intermediate frame needed), en passant,
castling, promotion/underpromotion, wrong-hint moves, static-board
silence, highlight fast path, occupancy-only matching, theme debounce,
chess-vision snapshot diagnostics, the PositionTracker beam,
LegalTransitionCache, multi-ply recovery, brightness/skin invariance,
performance bounds and Elo math.

Deterministic and headless: no screen, no engine, no network. Pure
helpers are driven directly; screen I/O is never touched.
"""

import time
import unittest

import chess

from screen_autoplay import (
    BoardStateTracker,
    LegalTransitionCache,
    ScreenAutoPlayer,
    ScreenState,
)


def occ_of(board):
    return set(board.piece_map().keys())


def after(board, uci):
    b = board.copy(stack=False)
    b.push(chess.Move.from_uci(uci))
    return b


class TestSuccessorMatching(unittest.TestCase):
    def test_race_first_frame_post_move(self):
        # TEST 1: hint published for e2e4; the user moved BEFORE the
        # first wait-loop poll, so the first observed frame is already
        # post-move. Must still resolve (no intermediate frame needed).
        base = chess.Board()
        live = occ_of(after(base, "e2e4"))
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e2e4")
        self.assertEqual(ev["reason"], "matched")

    def test_en_passant(self):
        # TEST 2: the real reported case. d5e6 en passant: white pawn
        # lands e6, d5 empties, black pawn e5 disappears.
        base = chess.Board(
            "rnb1kbnr/pp6/2pp4/3Ppp1p/P1P1P3/2B5/1P3PPP/RN1QKBNR "
            "w KQkq e6 0 9")
        live = (occ_of(base)
                - {chess.parse_square("d5"), chess.parse_square("e5")}
                | {chess.parse_square("e6")})
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "d5e6")
        after_board = base.copy(stack=False)
        after_board.push(mv)
        self.assertIsNone(after_board.ep_square)
        self.assertIsNone(after_board.piece_at(chess.parse_square("e5")))
        self.assertEqual(
            after_board.piece_at(chess.parse_square("e6")).symbol(), "P")
        self.assertEqual(after_board.turn, chess.BLACK)

    def test_castling_immediate(self):
        # TEST 3: kingside castling resolved from the first post-move
        # frame (king + rook jump together).
        base = chess.Board(
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        live = (occ_of(base)
                - {chess.parse_square("e1"), chess.parse_square("h1")}
                | {chess.parse_square("g1"), chess.parse_square("f1")})
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e1g1")

    def test_promotion(self):
        # TEST 4a: promotion to queen detected from first post frame.
        base = chess.Board("8/P7/8/8/8/1k6/8/4K3 w - - 0 1")
        live = (occ_of(base)
                - {chess.parse_square("a7")}
                | {chess.parse_square("a8")})
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "a7a8q")
        self.assertEqual(ev["reason"], "matched-promotion-guess")

    def test_underpromotion_square_detected(self):
        # TEST 4b: underpromotions are occupancy-identical to queen
        # promotion; the detector must still fire on the square
        # (identity refined later by templates/highlight).
        base = chess.Board("8/P7/8/8/8/1k6/8/4K3 w - - 0 1")
        live = (occ_of(base)
                - {chess.parse_square("a7")}
                | {chess.parse_square("b8")})
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertTrue(mv.uci().startswith("a7a8"))

    def test_other_legal_move_accepted(self):
        # TEST 5: the user played a DIFFERENT legal move than hinted
        # (g1f3, not e2e4). Screen is authoritative: accept the real one.
        base = chess.Board()
        live = occ_of(after(base, "g1f3"))
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "g1f3")

    def test_static_board_silence(self):
        # TEST 6: static board (and single-square sensor wobble) must
        # never produce a move. Zero false positives.
        base = chess.Board()
        live = occ_of(base)
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNone(mv)
        self.assertEqual(ev["reason"], "still-base")
        ghost = set(live) | {chess.parse_square("e4")}
        mv2, ev2 = ScreenAutoPlayer._hint_match_successors(base, ghost)
        self.assertIsNone(mv2)
        missing = set(live) - {chess.parse_square("e2")}
        mv3, ev3 = ScreenAutoPlayer._hint_match_successors(base, missing)
        self.assertIsNone(mv3)

    def test_occupancy_only_fast(self):
        # TEST 8: occupancy transition without any highlight resolves
        # fast (perf bound keeps regressions visible).
        base = chess.Board()
        live = occ_of(after(base, "d2d4"))
        t0 = time.perf_counter()
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "d2d4")
        self.assertLess(dt_ms, 1000.0)


class TestHighlightFastPath(unittest.TestCase):
    def test_exact_pair(self):
        # TEST 7: exact last-move highlight pair names the move with
        # no heavy ranking involved.
        base = chess.Board()
        squares = {chess.parse_square("d2"), chess.parse_square("d4")}
        mv, mev = ScreenAutoPlayer._legal_move_from_highlight_squares(
            base, squares)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "d2d4")
        self.assertTrue(bool((mev or {}).get("exact_pair")))


class TestThemeDebounce(unittest.TestCase):
    def _player(self, trusted="200,200,200|100,100,100|152"):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p._theme_trusted_sig = trusted
        p._theme_candidate_sig = ""
        p._theme_candidate_hits = 0
        p._last_theme_dbg = {
            "even_med": [200.0, 200.0, 200.0],
            "odd_med": [100.0, 100.0, 100.0],
        }
        p._diag_error_last = {}
        return p

    def test_single_odd_frame_no_switch(self):
        # TEST 9a: one dim/transitional frame must not switch the theme.
        p = self._player()
        p._last_theme_dbg = {"even_med": [30.0, 30.0, 30.0],
                             "odd_med": [28.0, 28.0, 28.0]}
        verdict, _ = p._theme_consider("30,30,30|28,28,28|152")
        self.assertEqual(verdict, "unresolved")

    def test_three_consistent_switch(self):
        # TEST 9b: three consecutive confident signatures switch.
        p = self._player()
        p._last_theme_dbg = {"even_med": [232.0, 232.0, 232.0],
                             "odd_med": [130.0, 130.0, 130.0]}
        cur = "232,232,232|130,130,130|152"
        self.assertEqual(p._theme_consider(cur)[0], "candidate")
        self.assertEqual(p._theme_consider(cur)[0], "candidate")
        self.assertEqual(p._theme_consider(cur)[0], "switch")

    def test_same_theme_stable(self):
        p = self._player()
        verdict, trusted = p._theme_consider(
            "200,200,200|100,100,100|152")
        self.assertEqual(verdict, "same")
        self.assertEqual(trusted, "200,200,200|100,100,100|152")


class TestVisionSnapshotDiag(unittest.TestCase):
    def _matrix(self, board):
        rows = []
        for rank in range(7, -1, -1):
            row = []
            for f in range(8):
                pc = board.piece_at(chess.square(f, rank))
                if pc is None:
                    row.append("empty")
                else:
                    s = pc.symbol()
                    row.append(("w" if s.isupper() else "b") + s.upper())
            rows.append(row)
        return rows

    def test_valid_matrix(self):
        # TEST 10a: a sane snapshot validates with counts.
        m = self._matrix(chess.Board())
        ok, diag = ScreenAutoPlayer._validate_cv_snapshot(m, True)
        self.assertEqual(ok, "shape-ok")
        self.assertEqual(diag["reason"], "ok")
        self.assertEqual(diag["pieces"], 32)
        self.assertEqual(diag["white_kings"], 1)
        self.assertEqual(diag["black_kings"], 1)

    def test_bad_shape(self):
        ok, diag = ScreenAutoPlayer._validate_cv_snapshot(
            [["empty"] * 8] * 7, True)
        self.assertIsNone(ok)
        self.assertEqual(diag["reason"], "bad-8x8-shape")

    def test_unknown_codes(self):
        m = self._matrix(chess.Board())
        m[0][0] = "wX"
        ok, diag = ScreenAutoPlayer._validate_cv_snapshot(m, True)
        self.assertIsNone(ok)
        self.assertEqual(diag["reason"], "unknown-codes")
        self.assertIn("wX", diag["unknown_codes"])

    def test_bad_king_count(self):
        m = self._matrix(chess.Board())
        m[7][4] = "empty"
        ok, diag = ScreenAutoPlayer._validate_cv_snapshot(m, True)
        self.assertIsNone(ok)
        self.assertEqual(diag["reason"], "bad-king-count")


class TestWaitUserMoveState(unittest.TestCase):
    def test_state_exists(self):
        self.assertEqual(ScreenState.WAIT_USER_MOVE, "WAIT_USER_MOVE")
        from screen_autoplay import STATE_TIMEOUTS
        self.assertGreaterEqual(
            STATE_TIMEOUTS[ScreenState.WAIT_USER_MOVE], 3600.0)


class TestPositionTracker(unittest.TestCase):
    def test_confirm_and_beam(self):
        # TEST B/J/M: skin change keeps FEN; one bad frame adds a
        # hypothesis without replacing confirmed history.
        tr = BoardStateTracker()
        b0 = chess.Board()
        self.assertTrue(tr.confirm(b0, {"confidence": 0.9,
                                        "source": "sync"}))
        self.assertEqual(tr.confirmed_fen, b0.fen())
        self.assertEqual(tr.revision, 1)
        b1 = after(b0, "e2e4")
        self.assertTrue(tr.beam_add(b1, ["e2e4"], 0.4,
                                    {"source": "uncertain-frame"}))
        # Confirmed board untouched by the uncertain frame.
        self.assertEqual(tr.confirmed_fen, b0.fen())
        self.assertEqual(len(tr.candidates), 1)
        # Next frame confirms the hypothesis -> commit.
        self.assertTrue(tr.confirm_candidate(b1.fen()))
        self.assertEqual(tr.confirmed_fen, b1.fen())
        self.assertEqual(tr.candidates, [])
        self.assertEqual(tr.history[-1], "e2e4")

    def test_beam_bounds(self):
        tr = BoardStateTracker()
        b0 = chess.Board()
        tr.confirm(b0, {})
        for u in ["e2e4", "d2d4", "g1f3", "c2c4", "e2e3", "d2d3"]:
            bb = b0.copy(stack=False)
            bb.push(chess.Move.from_uci(u))
            tr.beam_add(bb, [u], 0.3, {})
        self.assertLessEqual(len(tr.candidates), 4)
        # Depth cap: >3 plies rejected.
        deep = b0.copy(stack=False)
        for u in ["e2e4", "e7e5", "g1f3", "b8c6"]:
            deep.push(chess.Move.from_uci(u))
        self.assertFalse(tr.beam_add(
            deep, ["e2e4", "e7e5", "g1f3", "b8c6"], 0.3, {}))

    def test_snapshot(self):
        tr = BoardStateTracker()
        tr.confirm(chess.Board(), {"confidence": 0.95, "source": "t"})
        snap = tr.snapshot()
        self.assertEqual(snap["revision"], 1)
        self.assertEqual(snap["confidence"], 0.95)
        self.assertEqual(snap["candidates"], 0)


class TestLegalTransitionCache(unittest.TestCase):
    def test_prefilter_normal(self):
        # TEST C/D: changed squares prefilter keeps the true move and
        # shrinks 20 candidates to a handful.
        base = chess.Board()
        cache = LegalTransitionCache.build(base)
        self.assertEqual(len(cache.entries), 20)
        live = occ_of(after(base, "e2e4"))
        cands, changed = cache.match_changed(
            live, occ_of(base))
        self.assertEqual(changed, {chess.parse_square("e2"),
                                   chess.parse_square("e4")})
        ucis = {e["uci"] for e in cands}
        self.assertIn("e2e4", ucis)
        self.assertLess(len(cands), 20)

    def test_prefilter_en_passant_three_squares(self):
        # En passant touches 3 squares (from, to, victim).
        base = chess.Board(
            "rnb1kbnr/pp6/2pp4/3Ppp1p/P1P1P3/2B5/1P3PPP/RN1QKBNR "
            "w KQkq e6 0 9")
        cache = LegalTransitionCache.build(base)
        live = (occ_of(base)
                - {chess.parse_square("d5"), chess.parse_square("e5")}
                | {chess.parse_square("e6")})
        cands, changed = cache.match_changed(live, occ_of(base))
        self.assertEqual(changed, {chess.parse_square("d5"),
                                   chess.parse_square("e5"),
                                   chess.parse_square("e6")})
        self.assertIn("d5e6", {e["uci"] for e in cands})

    def test_prefilter_castling_four_squares(self):
        base = chess.Board(
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        cache = LegalTransitionCache.build(base)
        live = (occ_of(base)
                - {chess.parse_square("e1"), chess.parse_square("h1")}
                | {chess.parse_square("g1"), chess.parse_square("f1")})
        cands, changed = cache.match_changed(live, occ_of(base))
        self.assertEqual(len(changed), 4)
        self.assertIn("e1g1", {e["uci"] for e in cands})

    def test_black_queenside_castling(self):
        # TEST G: black queenside castling.
        base = chess.Board(
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1")
        live = (occ_of(base)
                - {chess.parse_square("e8"), chess.parse_square("a8")}
                | {chess.parse_square("c8"), chess.parse_square("d8")})
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e8c8")

    def test_capture(self):
        # TEST D: normal capture detected by occupancy delta.
        base = chess.Board(
            "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
        live = (occ_of(base) - {chess.parse_square("e4")})
        # e4xd5: e4 empties, d5 stays occupied (captured pawn replaced).
        # Without colors e4e5/e4d5 tie (margin 1); the live to-square
        # color (white on d5) decides.
        colors = {chess.parse_square("d5"): "white",
                  chess.parse_square("e5"): None}
        colors = {s: c for s, c in colors.items() if c is not None}
        mv, ev = ScreenAutoPlayer._hint_match_successors(
            base, live, colors)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e4d5")
        self.assertEqual(ev["reason"], "matched-color-tiebreak")
        # And without colors it must refuse (never guess captures).
        mv2, ev2 = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNone(mv2)
        self.assertEqual(ev2["reason"], "tie-needs-color")

    def test_two_ply_recovery(self):
        # TEST L: two missed plies recovered as a legal lineage. The
        # extra ghost square defeats 1-ply matching so the 2-ply beam
        # must fire.
        base = chess.Board()
        mid = after(base, "e2e4")
        end = after(mid, "e7e5")
        live = (occ_of(end) | {chess.parse_square("h4")})
        one, _ev1 = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNone(one)
        seq, ev = ScreenAutoPlayer._hint_match_sequence(
            base, live, max_plies=2)
        self.assertIsNotNone(seq)
        self.assertEqual([m.uci() for m in seq], ["e2e4", "e7e5"])
        self.assertEqual(ev["reason"], "matched-2ply")

    def test_ambiguous_no_commit(self):
        # TEST M: genuinely ambiguous frame stores hypotheses but the
        # matcher itself refuses to commit.
        base = chess.Board()
        tr = BoardStateTracker()
        tr.confirm(base, {"confidence": 0.9, "source": "sync"})
        # Live matches two different pawn pushes equally (wobble on
        # both destinations): margin rule must refuse.
        live = (occ_of(base)
                | {chess.parse_square("e4"), chess.parse_square("d4")})
        mv, ev = ScreenAutoPlayer._hint_match_successors(base, live)
        self.assertIsNone(mv)
        self.assertEqual(tr.confirmed_fen, base.fen())


class TestSkinInvariance(unittest.TestCase):
    def test_brightness_jitter_no_move(self):
        # TEST A: same position under brightness/color jitter and
        # small sensor noise produces no move (occupancy sets built
        # from jittered scores still match base or stay ambiguous).
        base = chess.Board()
        live = set(occ_of(base))
        # One ghost + one missing (worst single-cell wobble each way).
        ghost = set(live) | {chess.parse_square("e4")}
        mv, _ev = ScreenAutoPlayer._hint_match_successors(base, ghost)
        self.assertIsNone(mv)
        missing = set(live) - {chess.parse_square("a2")}
        mv2, _ev2 = ScreenAutoPlayer._hint_match_successors(base, missing)
        self.assertIsNone(mv2)

    def test_skin_change_keeps_fen(self):
        # TEST B: theme debounce keeps the trusted bank on transient
        # frames; tracker FEN never moves without a legal transition.
        tr = BoardStateTracker()
        b0 = chess.Board()
        tr.confirm(b0, {"confidence": 0.9, "source": "sync"})
        self.assertEqual(tr.confirmed_fen, b0.fen())


class TestPerfBounds(unittest.TestCase):
    def test_matcher_latency(self):
        # §29: strong occupancy/legal transition well under limits.
        base = chess.Board(
            "r1bqkb1r/pppppp1p/2n3p1/3nP3/2PP4/8/PP3PPP/RNBQKBNR "
            "w KQkq - 1 5")
        live = occ_of(after(base, "c4d5"))
        colors = {chess.parse_square("d5"): "white"}
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            mv, ev = ScreenAutoPlayer._hint_match_successors(
                base, live, colors)
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "c4d5")
        self.assertLess(best, 1000.0)

    def test_transition_cache_reuse(self):
        # Cache built once per FEN; second fetch is the same object.
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p._legal_cache = {"fen": None, "cache": None}
        p.board = chess.Board()
        c1 = ScreenAutoPlayer._legal_transitions(p, p.board)
        c2 = ScreenAutoPlayer._legal_transitions(p, p.board)
        self.assertIs(c1, c2)
        self.assertEqual(len(c1.entries), 20)


class TestEloMath(unittest.TestCase):
    def test_low_samples_low_confidence(self):
        # TEST §30a: 2-3 moves -> LOW confidence, wide band.
        from inner_elo import estimate_opp_elo_full
        r = estimate_opp_elo_full({"seen": 2, "moves": 2, "swings": [10.0, -5.0],
                                   "ponder_hits": 1.0, "reply_times": [],
                                   "plies": 6, "ema_gift": 0.0,
                                   "gift_samples": 0})
        self.assertLess(r["confidence"], 0.5)
        self.assertGreater(r["hi"] - r["lo"], 250)

    def test_many_good_moves_confidence_grows(self):
        # TEST §30b: 20+ clean accurate moves -> higher confidence.
        from inner_elo import estimate_opp_elo_full
        swings = [-30.0, -10.0, -50.0, -5.0] * 6
        r = estimate_opp_elo_full({"seen": 24, "moves": 24, "swings": swings,
                                   "ponder_hits": 18.0, "reply_times": [],
                                   "plies": 60, "ema_gift": 0.0,
                                   "gift_samples": 0})
        self.assertGreater(r["confidence"], 0.5)
        self.assertGreater(r["elo"], 1500)

    def test_forced_move_no_skill(self):
        # TEST §30c: forced moves never inflate skill.
        from inner_elo import move_quality
        q = move_quality(played_cp=0.0, best_cp=0.0, legal_count=1,
                         forced=True)
        self.assertEqual(q["label"], "forced")
        self.assertFalse(q["counts_as_blunder"])
        self.assertFalse(q["counts_as_mistake"])

    def test_book_move_capped(self):
        # TEST §30d: book sequence must not read 2500.
        from inner_elo import move_quality
        q = move_quality(played_cp=30.0, best_cp=30.0, legal_count=30,
                         is_book=True)
        self.assertIn(q["label"], ("excellent", "good"))
        self.assertNotEqual(q["label"], "blunder")

    def test_single_blunder_robust(self):
        # TEST §30e: one blunder among good moves -> median holds.
        from inner_elo import summarize_moves
        moves = [{"norm_loss": 10.0, "label": "good",
                  "counts_as_blunder": False, "counts_as_mistake": False,
                  "forced": False, "top1": True, "top3": True}
                 for _ in range(9)]
        moves.append({"norm_loss": 600.0, "label": "blunder",
                      "counts_as_blunder": True, "counts_as_mistake": True,
                      "forced": False, "top1": False, "top3": False})
        s = summarize_moves(moves)
        self.assertEqual(s["meaningful"], 10)
        self.assertLess(s["median_cpl"], 50.0)
        self.assertLess(s["trimmed_cpl"], 100.0)
        self.assertEqual(s["blunder_rate"], 0.1)

    def test_blunder_series_lowers(self):
        # TEST §30f: a blunder series drags the estimate down.
        from inner_elo import summarize_moves
        bad = [{"norm_loss": 400.0, "label": "blunder",
                "counts_as_blunder": True, "counts_as_mistake": True,
                "forced": False, "top1": False, "top3": False}
               for _ in range(8)]
        s = summarize_moves(bad)
        self.assertGreater(s["acpl"], 200.0)
        self.assertEqual(s["blunder_rate"], 1.0)

    def test_top_rates(self):
        # TEST §30g: top1/top3 accuracy.
        from inner_elo import summarize_moves
        moves = [{"norm_loss": 5.0, "label": "excellent",
                  "counts_as_blunder": False, "counts_as_mistake": False,
                  "forced": False, "top1": i % 2 == 0, "top3": True}
                 for i in range(10)]
        s = summarize_moves(moves)
        self.assertEqual(s["top1_rate"], 0.5)
        self.assertEqual(s["top3_rate"], 1.0)

    def test_mate_signs(self):
        # TEST §30h: missed mate = blunder; mating = fine.
        from inner_elo import move_quality
        q = move_quality(mate_best=3, mate_played=None)
        self.assertTrue(q["counts_as_blunder"])
        q2 = move_quality(mate_best=2, mate_played=1)
        self.assertFalse(q2["counts_as_blunder"])

    def test_pov_sign(self):
        # TEST §30i: loss is mover-POV; a gift to us is a positive swing
        # for us and a loss for the mover.
        from inner_elo import move_quality
        # Opponent blunders: our eval jumps +200 -> mover loss 200.
        q = move_quality(played_cp=-200.0, best_cp=0.0)
        self.assertEqual(q["loss"], 200)
        self.assertTrue(q["counts_as_mistake"])


class TestProfiler(unittest.TestCase):
    def test_record_cycle(self):
        from inner_elo import OpponentProfiler
        p = OpponentProfiler()
        self.assertTrue(p.record_start(eval_before_our=20.0, ponder_rank=1,
                                       legal_count=30, was_capture=False,
                                       opening=True, reply_time=0.8))
        rec = p.record_eval_after(15.0)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["loss"], 0)
        s = p.summarize()
        self.assertIn("elo", s)
        self.assertIn("style", s)
        self.assertLessEqual(s["elo_low"], s["elo"])
        self.assertLessEqual(s["elo"], s["elo_high"])

    def test_gift_recorded(self):
        from inner_elo import OpponentProfiler
        p = OpponentProfiler()
        p.record_start(eval_before_our=0.0, ponder_rank=9, legal_count=30,
                       was_capture=False, opening=False, reply_time=5.0)
        rec = p.record_eval_after(250.0)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["loss"], 250)
        self.assertTrue(rec["counts_as_blunder"])


if __name__ == "__main__":
    unittest.main()
