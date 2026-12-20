"""Regression tests for the search core.

These lock in the two bugs found during the audit:
  * a genuine mate-in-N (score above beta = MATE_SCORE + 1) used to make
    the aspiration window loop spin forever and return move=None;
  * iterative_deepening must never return a missing/illegal move when the
    position has legal moves.
"""
import os
import threading
import unittest
from unittest.mock import patch

import chess
import chess.polyglot

from config import MAX_QUIESCENCE_DEPTH
from engine.search import (
    SearchLimits,
    SearchAborted,
    Searcher,
    TimeManager,
    MATE_SCORE,
    score_from_tt,
    score_to_tt,
)
from engine.transposition import EXACT, LOWERBOUND, UPPERBOUND, TranspositionTable
from engine.endgame import probe_builtin_endgame
from engine.uci import UCIEngine
from config import resolve_device

MODEL = os.path.join("models", "v8_3m_strong.pt")


def _have_model():
    return os.path.isfile(MODEL) and os.path.getsize(MODEL) > 0


def kqk():
    b = chess.Board(chess.STARTING_FEN)
    b.clear()
    b.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    b.set_piece_at(chess.D1, chess.Piece(chess.QUEEN, chess.WHITE))
    b.turn = chess.WHITE
    b.clear_stack()
    return b


class _StaticEvaluator:
    def __init__(self, score=0):
        self.score = score
        self.positions = []
        self.calls = 0

    def evaluate(self, board):
        self.calls += 1
        self.positions.append(board.fen(en_passant="fen"))
        if callable(self.score):
            return self.score(board)
        return self.score


class _MaterialEvaluator(_StaticEvaluator):
    def evaluate(self, board):
        self.calls += 1
        values = {chess.PAWN: 100, chess.KNIGHT: 320,
                  chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}
        white = sum(values[p.piece_type] for p in board.piece_map().values()
                    if p.color == chess.WHITE and p.piece_type in values)
        black = sum(values[p.piece_type] for p in board.piece_map().values()
                    if p.color == chess.BLACK and p.piece_type in values)
        score = white - black
        return score if board.turn == chess.WHITE else -score


class _BatchStaticEvaluator(_StaticEvaluator):
    kind = "strong3"
    actual_device = "cpu"

    def __init__(self, score=0):
        super().__init__(score)
        self.batch_calls = 0

    def evaluate_batch(self, boards):
        self.batch_calls += 1
        return [self.evaluate(board) for board in boards]


class TestSearchAlgorithmCorrectness(unittest.TestCase):
    def test_root_batch_prefills_exact_cache_without_reordering_moves(self):
        evaluator = _BatchStaticEvaluator(17)
        searcher = Searcher(evaluator, hash_size_mb=1)
        searcher._remaining_search_s = lambda: 1.0
        board = chess.Board()
        original_fen = board.fen()
        with patch("engine.fast_evaluate.HAS_NUMBA", True), \
                patch("engine.fast_evaluate.HAS_BATCH_KERNEL", True):
            searcher._prefill_root_batch(board, list(board.legal_moves))
            expected = list(board.legal_moves)
            visited = []
            original_negamax = searcher.negamax

            def observe(position, depth, alpha, beta, ply):
                visited.append(position.peek())
                return original_negamax(position, depth, alpha, beta, ply)

            searcher.negamax = observe
            with patch.object(searcher.orderer, "order_moves",
                              return_value=expected):
                searcher.search_root(
                    board, depth=1, alpha=-MATE_SCORE, beta=MATE_SCORE)

        self.assertEqual(evaluator.batch_calls, 1)
        self.assertEqual(searcher.stats.root_batch_calls, 1)
        self.assertEqual(searcher.stats.root_batch_positions, 16)
        self.assertEqual(visited, expected)
        self.assertGreater(searcher.stats.root_batch_cache_hits, 0)
        self.assertEqual(board.fen(), original_fen)
        self.assertEqual(len(board.move_stack), 0)

    def test_root_batch_skips_short_deadlines_and_non_strong3_models(self):
        cuda_evaluator = _BatchStaticEvaluator(0)
        cuda_evaluator.actual_device = "cuda:0"
        for evaluator, remaining in (
                (_BatchStaticEvaluator(0), 0.35),
                (cuda_evaluator, 1.0),
                (_StaticEvaluator(0), 1.0)):
            searcher = Searcher(evaluator, hash_size_mb=1)
            searcher._remaining_search_s = lambda value=remaining: value
            with patch("engine.fast_evaluate.HAS_NUMBA", True), \
                    patch("engine.fast_evaluate.HAS_BATCH_KERNEL", True):
                searcher._prefill_root_batch(
                    chess.Board(), list(chess.Board().legal_moves))
            self.assertEqual(searcher.stats.root_batch_calls, 0)

    def test_batch_result_length_mismatch_falls_back_to_scalar_values(self):
        class ShortBatchEvaluator(_StaticEvaluator):
            def __init__(self):
                super().__init__(lambda board: len(board.piece_map()))
                self.batch_calls = 0

            def evaluate_batch(self, boards):
                self.batch_calls += 1
                return []

        evaluator = ShortBatchEvaluator()
        searcher = Searcher(evaluator, hash_size_mb=1)
        board = chess.Board()
        children = []
        for move in list(board.legal_moves)[:2]:
            child = board.copy(stack=True)
            child.push(move)
            children.append(child)

        values = searcher.evaluate_leaf_batch(children)

        self.assertEqual(evaluator.batch_calls, 1)
        self.assertEqual(evaluator.calls, len(children))
        self.assertEqual(len(values), len(children))
        self.assertTrue(all(value is not None for value in values))

    def test_quiescence_at_depth_limit_searches_check_evasions(self):
        fen = "7k/8/8/8/8/8/4r3/4K3 w - - 0 1"
        board = chess.Board(fen)
        self.assertTrue(board.is_check())
        self.assertTrue(list(board.legal_moves))
        evaluator = _StaticEvaluator(1000)
        searcher = Searcher(evaluator, hash_size_mb=1)

        score = searcher.quiescence(
            board, -MATE_SCORE, 100, 0, MAX_QUIESCENCE_DEPTH)

        self.assertLess(score, 100)
        self.assertNotIn(fen, evaluator.positions)
        self.assertGreater(evaluator.calls, 0)

    def test_quiescence_does_not_cut_off_on_stand_pat_while_in_check(self):
        fen = "7k/8/8/8/8/8/4r3/4K3 w - - 0 1"
        board = chess.Board(fen)
        evaluator = _StaticEvaluator(1000)
        searcher = Searcher(evaluator, hash_size_mb=1)

        score = searcher.quiescence(board, -MATE_SCORE, 100, 0, 0)

        self.assertLess(score, 100)
        self.assertNotIn(fen, evaluator.positions)

    def test_search_skips_synchronous_evaluation_when_reserve_is_insufficient(self):
        evaluator = _StaticEvaluator(10)
        searcher = Searcher(evaluator, hash_size_mb=1)
        searcher._eval_cost_samples.append(25.0)
        searcher._remaining_search_s = lambda: 0.01

        with self.assertRaises(SearchAborted):
            searcher._cached_evaluate(chess.Board())

        self.assertEqual(evaluator.calls, 0)

    def test_root_aspiration_fail_low_is_stored_as_upper_bound(self):
        board = chess.Board()
        searcher = Searcher(_StaticEvaluator(0), hash_size_mb=1)

        searcher.search_root(board, depth=1, alpha=100, beta=200)

        entry = searcher.tt.probe(searcher.tt.zobrist(board))
        self.assertIsNotNone(entry)
        self.assertEqual(entry.flag, UPPERBOUND)

    def test_root_aspiration_fail_high_is_stored_as_lower_bound(self):
        board = chess.Board()
        searcher = Searcher(_StaticEvaluator(-1000), hash_size_mb=1)

        searcher.search_root(board, depth=1, alpha=-200, beta=-100)

        entry = searcher.tt.probe(searcher.tt.zobrist(board))
        self.assertIsNotNone(entry)
        self.assertEqual(entry.flag, LOWERBOUND)

    def test_root_search_stops_after_single_pv_beta_cutoff(self):
        board = chess.Board()
        searcher = Searcher(_StaticEvaluator(0), hash_size_mb=1)
        ordered = list(board.legal_moves)
        visited = []

        def fake_negamax(child, depth, alpha, beta, ply):
            visited.append(child.peek())
            return -200 if len(visited) == 1 else 0

        searcher.negamax = fake_negamax
        with patch.object(searcher.orderer, "order_moves",
                          return_value=ordered):
            searcher.search_root(board, depth=1, alpha=0, beta=100)

        self.assertEqual(visited, [ordered[0]])

    def test_principal_variation_stops_at_nonexact_or_shallow_entry(self):
        root_move = chess.Move.from_uci("e2e4")
        child_move = chess.Move.from_uci("e7e5")

        for flag, child_depth in ((UPPERBOUND, 2), (EXACT, 1)):
            board = chess.Board()
            searcher = Searcher(_StaticEvaluator(0), hash_size_mb=1)
            searcher.tt.store(searcher.tt.search_key(board), 3, 0,
                              EXACT, root_move)
            child = board.copy(stack=True)
            child.push(root_move)
            searcher.tt.store(searcher.tt.search_key(child), child_depth,
                              0, flag, child_move)

            self.assertEqual(searcher._extract_pv(board, 3), [root_move])

    def test_quiescence_keeps_see_losing_checking_capture(self):
        board = chess.Board("4k3/4p3/8/8/8/1r6/P7/K3R3 w - - 0 1")
        checking_capture = chess.Move.from_uci("e1e7")
        self.assertTrue(board.is_valid())
        self.assertTrue(board.gives_check(checking_capture))
        self.assertIn(checking_capture, board.legal_moves)
        evaluator = _StaticEvaluator(0)
        searcher = Searcher(evaluator, hash_size_mb=1)
        seen_check = []
        original_quiescence = searcher.quiescence

        def observe_check(position, alpha, beta, ply, qdepth):
            if position.is_check():
                seen_check.append(position.fen())
                return 0
            return original_quiescence(position, alpha, beta, ply, qdepth)

        def see_value(position, move):
            return -200 if position.gives_check(move) else 500

        searcher.quiescence = observe_check
        with patch("engine.see.see", side_effect=see_value):
            original_quiescence(board, -MATE_SCORE, MATE_SCORE, 0, 0)

        self.assertTrue(seen_check)

    def test_cuda_strong3_batch_matches_scalar_v15_values(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        model = os.path.join("models", "v15_100m_a01.pt")
        if not os.path.isfile(model):
            self.skipTest("V15 checkpoint is unavailable")
        from engine.fast_evaluate import FastNNUEEvaluator

        board = chess.Board()
        boards = []
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6",
                    "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5",
                    "a4b3", "d7d6", "c2c3", "e8g8"):
            board.push_uci(uci)
            boards.append(board.copy(stack=True))
        evaluator = FastNNUEEvaluator(model, device="cuda")
        self.assertTrue(str(evaluator.actual_device).startswith("cuda"))
        self.assertEqual(evaluator.kind, "strong3")
        scalar = [evaluator.evaluate(position) for position in boards]
        batch = evaluator.evaluate_batch(boards)
        torch.cuda.synchronize(evaluator.device)

        self.assertEqual(batch, scalar)

    def test_mate_scores_round_trip_at_a_different_ply(self):
        stored = score_to_tt(MATE_SCORE - 7, 7)
        self.assertEqual(stored, MATE_SCORE)
        self.assertEqual(score_from_tt(stored, 2), MATE_SCORE - 2)
        self.assertEqual(score_from_tt(score_to_tt(37, 7), 2), 37)

    def test_builtin_endgame_score_stays_inside_mate_score_range(self):
        board = chess.Board("7k/8/8/8/8/8/4R3/K7 w - - 0 1")

        score = probe_builtin_endgame(board, 0)

        self.assertIsNotNone(score)
        self.assertFalse(board.is_checkmate())
        self.assertLess(abs(score), MATE_SCORE)

    def test_exact_en_passant_state_separates_transposition_and_eval_keys(self):
        with_ep = chess.Board(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
        without_ep = chess.Board(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        self.assertEqual(chess.polyglot.zobrist_hash(with_ep),
                         chess.polyglot.zobrist_hash(without_ep))
        table = TranspositionTable(size_mb=1)
        self.assertNotEqual(table.zobrist(with_ep), table.zobrist(without_ep))

        evaluator = _StaticEvaluator(
            lambda board: 900 if board.ep_square is not None else -900)
        searcher = Searcher(evaluator, hash_size_mb=1)
        self.assertEqual(searcher._cached_evaluate(with_ep), 900)
        self.assertEqual(searcher._cached_evaluate(without_ep), -900)
        self.assertEqual(evaluator.calls, 2)

    def test_halfmove_clock_separates_transposition_scores(self):
        base = "7k/8/8/8/8/8/4K3/8 w - - {} 1"
        table = TranspositionTable(size_mb=1)
        self.assertNotEqual(table.zobrist(chess.Board(base.format(99))),
                            table.zobrist(chess.Board(base.format(100))))

    def test_search_key_separates_repetition_history(self):
        board = chess.Board()
        for move in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split():
            board.push_uci(move)
        same_position_without_history = chess.Board(board.fen())
        same_history_copy = board.copy(stack=True)
        table = TranspositionTable(size_mb=1)

        self.assertEqual(board.fen(), same_position_without_history.fen())
        self.assertEqual(table.zobrist(board),
                         table.zobrist(same_position_without_history))
        self.assertNotEqual(table.search_key(board),
                            table.search_key(same_position_without_history))
        self.assertEqual(table.search_key(board),
                         table.search_key(same_history_copy))
        self.assertEqual(table.evaluation_key(board),
                         table.evaluation_key(same_position_without_history))

    def test_search_key_context_updates_match_full_reconstruction(self):
        board = chess.Board()
        cached = TranspositionTable(size_mb=1)
        moves = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 e2e4".split()

        for move in moves:
            board.push_uci(move)
            self.assertEqual(
                cached.search_key(board),
                TranspositionTable(size_mb=1).search_key(board))

    def test_irreversible_move_resets_search_key_history(self):
        board = chess.Board()
        for move in "g1f3 g8f6 f3g1 f6g8 e2e4".split():
            board.push_uci(move)
        without_known_history = chess.Board(
            board.fen(en_passant="fen"))
        table = TranspositionTable(size_mb=1)

        self.assertEqual(table.search_key(board),
                         table.search_key(without_known_history))

    def test_null_move_context_does_not_alias_a_real_position(self):
        board = chess.Board()
        board.push(chess.Move.null())
        without_null_history = chess.Board(board.fen())
        table = TranspositionTable(size_mb=1)

        self.assertEqual(board.fen(), without_null_history.fen())
        self.assertNotEqual(table.search_key(board),
                            table.search_key(without_null_history))

    def test_exact_tt_entry_is_not_reused_across_repetition_histories(self):
        board = chess.Board()
        for move in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split():
            board.push_uci(move)
        same_position_without_history = chess.Board(board.fen())
        evaluator = _StaticEvaluator(0)
        searcher = Searcher(evaluator, hash_size_mb=1)
        self.assertFalse(searcher.can_claim_draw(board))
        future_claim = board.copy(stack=True)
        future_claim.push_uci("f3g1")
        self.assertTrue(searcher.can_claim_draw(future_claim))

        searcher.tt.store(
            searcher.tt.search_key(same_position_without_history),
            1, 12345, EXACT, None)
        score = searcher.negamax(board, 1, -MATE_SCORE, MATE_SCORE, 1)

        self.assertNotEqual(score, 12345)
        self.assertEqual(searcher.stats.tt_hits, 0)
        self.assertGreater(evaluator.calls, 0)

    def test_claimable_fifty_move_draw_does_not_hide_a_winning_capture(self):
        board = chess.Board("7k/4r3/8/8/4Q3/8/8/4K3 w - - 100 51")
        evaluator = _MaterialEvaluator()
        searcher = Searcher(evaluator, hash_size_mb=1)

        score = searcher.negamax(board, 1, -MATE_SCORE, MATE_SCORE, 1)

        self.assertGreater(score, 0)

    def test_claimable_threefold_draw_does_not_hide_winning_continuation(self):
        board = chess.Board("7k/8/8/8/8/P7/Q7/7K w - - 0 1")
        cycle = ("a2b2", "h8g8", "b2a2", "g8h8")
        for move in cycle * 2:
            board.push_uci(move)
        self.assertTrue(board.is_repetition(3))
        evaluator = _MaterialEvaluator()
        searcher = Searcher(evaluator, hash_size_mb=1)

        score = searcher.negamax(board, 1, -MATE_SCORE, MATE_SCORE, 1)

        self.assertGreater(score, 0)

    def test_claimable_draw_is_a_floor_not_a_forced_score(self):
        board = chess.Board("7k/p7/8/8/4Q3/8/P7/K7 w - - 100 51")
        searcher = Searcher(_StaticEvaluator(-200), hash_size_mb=1)

        score = searcher.negamax(board, 0, -MATE_SCORE, MATE_SCORE, 1)

        self.assertEqual(score, 0)

    def test_fifty_move_claim_can_be_announced_before_the_quiet_move(self):
        board = chess.Board("7k/p7/8/8/4Q3/8/P7/K7 w - - 99 51")
        searcher = Searcher(_StaticEvaluator(-200), hash_size_mb=1)

        self.assertTrue(searcher.can_claim_draw(board))
        self.assertEqual(searcher.quiescence(
            board, -MATE_SCORE, MATE_SCORE, 1, 0), 0)

    def test_threefold_claim_can_be_announced_before_the_repeating_move(self):
        board = chess.Board()
        for move in ("g1f3", "g8f6", "f3g1", "f6g8",
                     "g1f3", "g8f6", "f3g1"):
            board.push_uci(move)
        evaluator = _StaticEvaluator(-200)
        searcher = Searcher(evaluator, hash_size_mb=1)

        self.assertFalse(board.is_repetition(3))
        self.assertTrue(searcher.can_claim_draw(board))
        self.assertEqual(searcher.quiescence(
            board, -MATE_SCORE, MATE_SCORE, 1, 0), 0)

    def test_claimable_draw_overrides_a_losing_builtin_tablebase_score(self):
        board = chess.Board("7k/8/8/8/8/8/4R3/K7 b - - 100 51")
        searcher = Searcher(_StaticEvaluator(-200), hash_size_mb=1)

        score = searcher.negamax(board, 1, -MATE_SCORE, MATE_SCORE, 1)

        self.assertEqual(score, 0)

    def test_seventyfive_move_rule_is_automatic(self):
        board = chess.Board("7k/8/8/8/8/8/4R3/K7 w - - 150 76")
        searcher = Searcher(_StaticEvaluator(500), hash_size_mb=1)

        self.assertTrue(searcher.is_draw(board))
        self.assertEqual(searcher.quiescence(
            board, -MATE_SCORE, MATE_SCORE, 0, 0), 0)

    def test_fivefold_repetition_is_automatic(self):
        board = chess.Board("7k/8/8/8/8/P7/Q7/7K w - - 0 1")
        cycle = ("a2b2", "h8g8", "b2a2", "g8h8")
        for move in cycle * 4:
            board.push_uci(move)

        searcher = Searcher(_StaticEvaluator(500), hash_size_mb=1)
        self.assertTrue(board.is_fivefold_repetition())
        self.assertTrue(searcher.is_draw(board))

    def test_model_reload_clears_position_dependent_search_caches(self):
        model = os.path.join("models", "v15_100m_a01.pt")
        old_evaluator = _StaticEvaluator(0)
        engine = UCIEngine(model_path=model, device="cpu",
                           hash_size_mb=1, evaluator=old_evaluator)
        engine.searcher.tt.store(engine.searcher.tt.zobrist(chess.Board()),
                                 1, 0, EXACT, chess.Move.from_uci("e2e4"))
        engine.searcher._eval_cache[(1, None)] = 123
        engine.searcher._root_policy_cache[(1, None)] = ([], [])
        engine.searcher._eval_cost_samples.append(25.0)
        new_evaluator = _StaticEvaluator(50)

        with patch("engine.uci.FastNNUEEvaluator", return_value=new_evaluator):
            engine.load_model(model)

        self.assertIs(engine.searcher.evaluator, new_evaluator)
        self.assertEqual(len(engine.searcher.tt), 0)
        self.assertEqual(engine.searcher._eval_cache, {})
        self.assertEqual(engine.searcher._root_policy_cache, {})
        self.assertEqual(list(engine.searcher._eval_cost_samples), [])
        self.assertIs(new_evaluator._search_eval_cost_samples,
                      engine.searcher._eval_cost_samples)

    def test_model_reload_is_refused_while_search_is_active(self):
        model = os.path.join("models", "v15_100m_a01.pt")
        evaluator = _StaticEvaluator(0)
        engine = UCIEngine(model_path=model, device="cpu",
                           hash_size_mb=1, evaluator=evaluator)
        engine._active_search = {"generation": 1}

        with self.assertRaisesRegex(RuntimeError, "search is active"):
            engine.load_model(model)

        self.assertIs(engine.searcher.evaluator, evaluator)


class TestSearchCancellation(unittest.TestCase):
    def test_position_cancellation_event_stops_search_budget(self):
        cancelled = threading.Event()
        limits = SearchLimits(depth=50, movetime=60000,
                              cancel_event=cancelled)
        manager = TimeManager(limits, chess.WHITE)
        self.assertFalse(manager.should_stop(0))
        cancelled.set()
        self.assertTrue(manager.should_stop(0))


@unittest.skipUnless(_have_model(), "no v8 checkpoint available")
class TestMateScoreAspiration(unittest.TestCase):
    def setUp(self):
        self.engine = UCIEngine(model_path=MODEL, device="cpu",
                                hash_size_mb=16)

    def _search(self, board, movetime=800, depth=10):
        return self.engine.searcher.iterative_deepening(
            board.copy(stack=True),
            SearchLimits(movetime=movetime, use_book=False,
                         use_experience=False),
            depth_cap=depth)

    def test_kqk_returns_a_legal_move_not_none(self):
        # regression: this returned None because the aspiration loop could
        # not widen beta past MATE_SCORE + 1 and timed out on depth 1.
        board = kqk()
        move, score, _pv = self._search(board)
        self.assertIsNotNone(move, "KQ vs K must not return None")
        self.assertIn(move, board.legal_moves)
        # and it must be recognised as a forced win
        self.assertGreaterEqual(abs(score), 900000)

    def test_checkmate_position_returns_none(self):
        # Fool's mate built by real moves -> guaranteed legal + checkmate.
        board = chess.Board()
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            board.push(chess.Move.from_uci(uci))
        self.assertTrue(board.is_checkmate())
        move, _score, _pv = self._search(board, movetime=50, depth=4)
        self.assertIsNone(move)

    def test_never_returns_illegal_move(self):
        for fen in (
            chess.STARTING_FEN,
            "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
            '8/8/8/8/8/8/4P3/4K3 w - - 0 1',
        ):
            board = chess.Board(fen)
            move, _score, _pv = self._search(board, movetime=200, depth=6)
            self.assertIn(move, board.legal_moves, fen)

    def test_promotion_positions_return_promotion_moves(self):
        board = chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
        move, _score, _pv = self._search(board, movetime=200, depth=6)
        self.assertIn(move, board.legal_moves)
        # the engine should promote (it is clearly the best move)
        self.assertIsNotNone(move.promotion)

    def test_stalemate_returns_none(self):
        board = chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
        self.assertTrue(board.is_stalemate())
        move, _s, _pv = self._search(board, movetime=50, depth=4)
        self.assertIsNone(move)


class TestSearchLimitsFlags(unittest.TestCase):
    def test_book_flags_default_on(self):
        lim = SearchLimits(movetime=100)
        self.assertTrue(lim.use_book)
        self.assertTrue(lim.use_experience)

    def test_flags_can_be_disabled(self):
        lim = SearchLimits(movetime=100, use_book=False, use_experience=False)
        self.assertFalse(lim.use_book)
        self.assertFalse(lim.use_experience)

    def test_mate_score_constant(self):
        self.assertEqual(MATE_SCORE, 1000000)


if __name__ == "__main__":
    unittest.main()
