"""Tests for the Ollama/Qwen benchmark harness (engine.ollama_bench).

These tests do NOT require a running Ollama daemon: they cover the parts
that must be correct regardless -- move parsing, start-position validity,
honest accounting, and the "unavailable -> claim nothing" contract.
"""
import unittest

import chess

from engine.ollama_bench import (
    _legal_uci, DEFAULT_STARTS, OllamaBenchConfig, run_ollama_benchmark,
    OllamaOpponent,
)


class TestMoveParsing(unittest.TestCase):
    def setUp(self):
        self.board = chess.Board()

    def test_plain_uci(self):
        self.assertEqual(_legal_uci("e2e4", self.board),
                         chess.Move.from_uci("e2e4"))

    def test_uci_with_whitespace_and_prose(self):
        self.assertEqual(_legal_uci("  e2e4\n", self.board),
                         chess.Move.from_uci("e2e4"))
        self.assertEqual(_legal_uci("e2e4 because it's best", self.board),
                         chess.Move.from_uci("e2e4"))

    def test_san(self):
        self.assertEqual(_legal_uci("e4", self.board),
                         chess.Move.from_uci("e2e4"))
        self.assertEqual(_legal_uci("Nf3", self.board),
                         chess.Move.from_uci("g1f3"))

    def test_backticks_and_quotes(self):
        self.assertEqual(_legal_uci("`e2e4`", self.board),
                         chess.Move.from_uci("e2e4"))
        self.assertEqual(_legal_uci("'e2e4'", self.board),
                         chess.Move.from_uci("e2e4"))

    def test_illegal_returns_none(self):
        self.assertIsNone(_legal_uci("e2e5", self.board))
        self.assertIsNone(_legal_uci("a1a8", self.board))
        self.assertIsNone(_legal_uci("xyz", self.board))
        self.assertIsNone(_legal_uci("", self.board))
        self.assertIsNone(_legal_uci(None, self.board))

    def test_promotion_requires_legal_piece(self):
        fen = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1'
        b = chess.Board(fen)
        self.assertIsNotNone(_legal_uci("a7a8q", b))
        self.assertIsNotNone(_legal_uci("a7a8n", b))
        self.assertIsNone(_legal_uci("a7a8k", b))   # cannot promote to king


class TestStarts(unittest.TestCase):
    def test_all_default_starts_are_valid_and_legal(self):
        self.assertGreaterEqual(len(DEFAULT_STARTS), 4)
        for fen in DEFAULT_STARTS:
            b = chess.Board(fen)
            self.assertTrue(b.is_valid(), fen)
            self.assertGreater(len(list(b.legal_moves)), 0, fen)

    def test_start_positions_are_balanced_material(self):
        # every start must have equal material (no side gifts a piece)
        vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9}
        for fen in DEFAULT_STARTS:
            b = chess.Board(fen)
            w = sum(vals[p.piece_type] for p in b.piece_map().values()
                    if p.color == chess.WHITE and p.piece_type in vals)
            bl = sum(vals[p.piece_type] for p in b.piece_map().values()
                     if p.color == chess.BLACK and p.piece_type in vals)
            self.assertEqual(w, bl, fen)


class TestAccounting(unittest.TestCase):
    def test_score_and_winrate_are_distinct(self):
        from training.gate import score_of, winrate_of
        # 50 wins + 80 draws + 70 losses: must never be reported as 90%
        wins, draws, losses = 50, 80, 70
        self.assertNotAlmostEqual(score_of(wins, draws, losses),
                                  winrate_of(wins, draws, losses))
        self.assertLess(score_of(wins, draws, losses), 0.6)


class TestUnavailablePath(unittest.TestCase):
    def test_report_claims_nothing_when_no_ollama(self):
        # point at a dead host so the connection fails fast and predictably
        cfg = OllamaBenchConfig(model_key="qwen2.5-3b", games=4,
                                host="http://127.0.0.1:59999")
        rep = run_ollama_benchmark("models/v8_3m_strong.pt", cfg)
        if rep.get("available"):
            self.skipTest("an Ollama daemon happened to be reachable")
        self.assertEqual(rep["games"], 0)
        self.assertEqual(rep["score"], 0.0)
        self.assertEqual(rep["win_rate"], 0.0)
        self.assertEqual(rep["wins"], 0)
        self.assertIn("unavailable", rep["note"].lower())
        self.assertFalse(rep["available"])


if __name__ == "__main__":
    unittest.main()
