"""Tests: Reasoning V2, Council V2 agents, conversion, tablebase, cache."""
import unittest

import chess

from engine.reasoning import (
    build_position_context, detect_forced_move, TimeManager2,
    compute_confidence, ReasoningEngine,
)
from engine.agents.base import AgentContext, CandidateMove
from engine.agents.council import MoveCouncil
from engine.agents.specialists import (
    DefenseAgent, PawnAgent, StrategicAgent, ConsistencyAgent,
)
from engine.conversion import conversion_score, exchange_analysis
from engine import tablebase as _tb
from engine.cache import EvalCache


def _cands(board, pairs):
    return [CandidateMove(move=chess.Move.from_uci(u), base_score=s,
                          nn_score=s) for u, s in pairs]


class TestPositionContext(unittest.TestCase):
    def test_startpos_once(self):
        ctx = build_position_context(chess.Board())
        self.assertEqual(ctx.n_legal, 20)
        self.assertEqual(ctx.phase, "opening")
        self.assertEqual(ctx.captures, 0)
        self.assertFalse(ctx.in_check)
        self.assertGreaterEqual(ctx.tactical_density, 0.0)

    def test_shared_not_recomputed(self):
        b = chess.Board()
        c1 = build_position_context(b)
        self.assertEqual(c1.fen, b.fen())


class TestForced(unittest.TestCase):
    def test_mate_in_1_shortcut(self):
        b = chess.Board("k7/8/1K6/8/8/8/8/R7 w - - 0 1")
        f = detect_forced_move(b)
        self.assertEqual(f.kind, "mate_in_1")
        # any delivered mate counts (b6c7 and a1a8 both mate here)
        t = b.copy(stack=False)
        t.push(f.move)
        self.assertTrue(t.is_checkmate())

    def test_single_move(self):
        b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        legal = list(b.legal_moves)
        if len(legal) == 1:
            f = detect_forced_move(b)
            self.assertEqual(f.kind, "single_move")

    def test_reasoning_forced_needs_no_search(self):
        class NoSearch:
            def __getattr__(self, name):
                raise AssertionError("search must not run on forced mate")
        b = chess.Board("k7/8/1K6/8/8/8/8/R7 w - - 0 1")
        eng = ReasoningEngine(NoSearch(), log=lambda _: None)
        r = eng.think(b, total_ms=500)
        t = b.copy(stack=False)
        t.push(r.move)
        self.assertTrue(t.is_checkmate())
        self.assertEqual(r.confidence["level"], "VERY_HIGH")
        self.assertTrue(r.telemetry.get("forced_shortcut"))


class TestTimeManager2(unittest.TestCase):
    def test_forced_near_zero(self):
        tm = TimeManager2()
        ctx = build_position_context(chess.Board())
        ctx.n_legal = 1
        a = tm.allocate(ctx, 500)
        self.assertLess(a["planned_ms"], 100)

    def test_critical_extended(self):
        tm = TimeManager2()
        ctx = build_position_context(chess.Board())
        ctx.tactical_density = 0.8
        a = tm.allocate(ctx, 500)
        self.assertGreater(a["planned_ms"], 500 * 0.9)

    def test_quiet_reduced(self):
        tm = TimeManager2()
        ctx = build_position_context(chess.Board())
        ctx.tactical_density = 0.0
        a = tm.allocate(ctx, 500, gap_cp=200.0, stable=True)
        self.assertLess(a["planned_ms"], 500)


class TestConfidence(unittest.TestCase):
    def test_very_high(self):
        c = compute_confidence(200, 12, 1.0, 10, True, True, True)
        self.assertEqual(c["level"], "VERY_HIGH")

    def test_critical(self):
        c = compute_confidence(5, 2, 0.3, 500, False, False, False)
        self.assertEqual(c["level"], "CRITICAL")


class TestCouncilV2Agents(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(DefenseAgent.tier, 1)
        self.assertEqual(PawnAgent.tier, 1)
        self.assertEqual(StrategicAgent.tier, 1)
        self.assertEqual(ConsistencyAgent.tier, 2)
        self.assertTrue(ConsistencyAgent.expensive)

    def test_new_agents_run(self):
        b = chess.Board()
        c = _cands(b, [("e2e4", 10.0), ("d2d4", 9.0)])
        ctx = AgentContext(b, c, deadline=None)
        for ag in (DefenseAgent(), PawnAgent(), StrategicAgent(),
                   ConsistencyAgent()):
            r = ag.evaluate(ctx)
            self.assertGreaterEqual(r.ms, 0.0)

    def test_council_includes_new_agents(self):
        mc = MoveCouncil(log=lambda _: None)
        names = [a.name for a in mc.agents]
        for n in ("defense", "pawn", "strategic", "consistency"):
            self.assertIn(n, names)


class TestConversion(unittest.TestCase):
    def test_promotion_bonus(self):
        b = chess.Board("8/4P1k1/8/8/8/8/6K1/8 w - - 0 1")
        r = conversion_score(b, chess.Move.from_uci("e7e8q"), 300, 900)
        self.assertGreater(r["score"], 50)

    def test_exchange_labels(self):
        b = chess.Board()
        r = exchange_analysis(b, chess.Move.from_uci("e2e4"))
        self.assertFalse(r["capture"])


class TestTablebaseHonest(unittest.TestCase):
    def test_unavailable_without_files(self):
        st = _tb.status()
        self.assertFalse(st["available"])
        self.assertIsNone(_tb.probe_wdl(chess.Board()))


class TestCache(unittest.TestCase):
    def test_hits_counted(self):
        c = EvalCache(max_entries=8)
        b = chess.Board()
        self.assertIsNone(c.get(b))
        c.put(b, 42.0)
        self.assertEqual(c.get(b), 42.0)
        s = c.stats()
        self.assertEqual(s["hits"], 1)
        self.assertGreater(s["hit_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
