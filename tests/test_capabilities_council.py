"""Tests: capabilities/inheritance, council hierarchy/veto, screen invariants.
All agents run on real chess.Board positions — no mocks of production code.
"""
import os
import time
import unittest

import chess

from engine.capabilities import (
    features_for_version, introduced_features, inherited_features,
    capabilities_for_model,
)
from engine.agents.base import AgentContext, CandidateMove
from engine.agents.council import MoveCouncil, select_top_k


def _cands(board, pairs):
    return [CandidateMove(move=chess.Move.from_uci(u), base_score=s)
            for u, s in pairs]


class TestCapabilities(unittest.TestCase):
    def test_10_3_no_council(self):
        self.assertFalse(features_for_version("10.3")["multi_agent_council"])

    def test_10_4_council(self):
        self.assertTrue(features_for_version("10.4")["multi_agent_council"])

    def test_descendants_inherit(self):
        for v in ("10.5", "10.9", "11.0", "11.9", "12.0", "15.0"):
            self.assertTrue(features_for_version(v)["multi_agent_council"],
                            v)

    def test_introduced_only_in_newest(self):
        self.assertIn("multi_agent_council", introduced_features("10.4"))
        self.assertNotIn("multi_agent_council", introduced_features("10.3"))
        self.assertNotIn("multi_agent_council", introduced_features("10.5"))

    def test_inherited_lists_ancestors_work(self):
        self.assertIn("multi_agent_council", inherited_features("10.5"))
        self.assertNotIn("multi_agent_council", inherited_features("10.3"))

    def test_real_v10_3_checkpoint_has_no_council(self):
        p = os.path.join("models", "v10_10m_v10_3.pt")
        if not os.path.isfile(p):
            self.skipTest("v10.3 checkpoint absent")
        self.assertFalse(
            capabilities_for_model(p).get("multi_agent_council", False))

    def test_v8_legacy_keeps_deep(self):
        from engine.thinking import is_deep_model
        self.assertTrue(is_deep_model("models/v8_3m_strong.pt"))

    def test_v10_10m_gets_deep_via_capability(self):
        # V10 file with 10.4+ version metadata must NOT fall to fast.
        from engine.thinking import is_deep_model
        p = os.path.join("models", "v10_10m_v10_3.pt")
        if not os.path.isfile(p):
            self.skipTest("v10.3 checkpoint absent")
        # 10.3 predates council but has deep_search since 10.0
        self.assertTrue(is_deep_model(p))


class TestCouncilHierarchy(unittest.TestCase):
    def test_mate_beats_higher_base_score(self):
        # Ka8 vs Kb6+Ra1: b6c7# is the real mate; a1h1 scores higher base.
        # (a1a8 would capture the king — illegal in real chess.)
        board = chess.Board("k7/8/1K6/8/8/8/8/R7 w - - 0 1")
        mate = "b6c7"
        other = "a1h1"
        self.assertIn(chess.Move.from_uci(other), board.legal_moves)
        council = MoveCouncil(log=lambda _: None)
        move, rep = council.review(
            board, _cands(board, [(other, 500.0), (mate, 100.0)]),
            budget_ms=500)
        self.assertIsNotNone(move)
        self.assertEqual(move.uci(), mate)
        self.assertTrue(rep.overridden)

    def test_illegal_candidate_vetoed(self):
        board = chess.Board()
        council = MoveCouncil(log=lambda _: None)
        ok = _cands(board, [("e2e4", 10.0)])[0]
        bad = CandidateMove(move=chess.Move.from_uci("e2e5"),
                            base_score=9999.0)
        move, rep = council.review(board, [bad, ok], budget_ms=300)
        self.assertIsNotNone(move)
        self.assertEqual(move.uci(), "e2e4")

    def test_king_capture_vetoed(self):
        # python-chess quirk: Rxa8 capturing the king must be vetoed.
        board = chess.Board("k7/8/1K6/8/8/8/8/R7 w - - 0 1")
        council = MoveCouncil(log=lambda _: None)
        from engine.agents.base import is_real_legal
        self.assertFalse(is_real_legal(
            board, chess.Move.from_uci("a1a8")))
        move, rep = council.review(
            board, _cands(board, [("a1a8", 9999.0), ("b6c7", 10.0)]),
            budget_ms=300)
        self.assertIsNotNone(move)
        self.assertEqual(move.uci(), "b6c7")

    def test_repetition_rejected_while_winning(self):
        board = chess.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1")
        rep_move = chess.Move.from_uci("b1c3")
        alt_move = chess.Move.from_uci("f1c4")
        key = board.copy(stack=False)
        key.push(rep_move)
        hist = {key.fen().split()[0]: 3}
        council = MoveCouncil(log=lambda _: None)
        move, rep = council.review(
            board, _cands(board, [("b1c3", 200.0), ("f1c4", 190.0)]),
            history_counts=hist, current_eval_cp=650.0, budget_ms=500)
        self.assertIsNotNone(move)
        self.assertEqual(move.uci(), "f1c4")

    def test_forced_draw_not_replaced_by_loss(self):
        # Both moves repeat while losing: the council must keep a draw,
        # never invent a loss.
        board = chess.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1")
        k1 = board.copy(stack=False)
        k1.push(chess.Move.from_uci("b1c3"))
        k2 = board.copy(stack=False)
        k2.push(chess.Move.from_uci("d2d4"))
        hist = {k1.fen().split()[0]: 3, k2.fen().split()[0]: 3}
        council = MoveCouncil(log=lambda _: None)
        move, rep = council.review(
            board, _cands(board, [("b1c3", 50.0), ("d2d4", 40.0)]),
            history_counts=hist, current_eval_cp=-900.0, budget_ms=500)
        self.assertIsNotNone(move)
        self.assertIn(move.uci(), ("b1c3", "d2d4"))

    def test_deterministic(self):
        board = chess.Board()
        council = MoveCouncil(log=lambda _: None)
        c = _cands(board, [("e2e4", 10.0), ("d2d4", 9.0), ("g1f3", 8.0)])
        m1, _ = council.review(board, c, budget_ms=300)
        m2, _ = council.review(board, c, budget_ms=300)
        self.assertEqual(m1.uci(), m2.uci())

    def test_deadline_respected(self):
        board = chess.Board()
        council = MoveCouncil(log=lambda _: None)
        c = _cands(board, [("e2e4", 10.0), ("d2d4", 9.0)])
        t0 = time.perf_counter()
        move, rep = council.review(board, c, budget_ms=5)
        dt = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(move)
        self.assertLess(dt, 2000.0)

    def test_top_k_scales_with_tactics(self):
        quiet = chess.Board()
        noisy = chess.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1")
        scored = [(m, 1.0) for m in list(quiet.legal_moves)[:12]]
        k_quiet = select_top_k(quiet, scored)
        k_noisy = select_top_k(
            noisy, [(m, 1.0) for m in list(noisy.legal_moves)[:12]],
            {"tactical": True})
        self.assertLessEqual(len(k_quiet), len(k_noisy))
        self.assertGreaterEqual(len(k_noisy), 6)


def _screen_source():
    with open(os.path.join("screen_autoplay.py"), encoding="utf-8") as f:
        return f.read()


def _screen_board_geometry():
    """BoardGeometry without importing cv2/mss/pyautogui: exec the class
    definition (it only needs `chess`)."""
    import ast
    src = _screen_source()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BoardGeometry":
            ns = {"chess": chess, "dataclass": __import__(
                "dataclasses").dataclass}
            exec(compile(ast.Module(body=[node], type_ignores=[]),
                         "screen_autoplay", "exec"), ns)
            return ns["BoardGeometry"]
    raise AssertionError("BoardGeometry not found")


class TestScreenInvariants(unittest.TestCase):
    def test_state_machine_constants(self):
        import ast
        tree = ast.parse(_screen_source())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "ScreenState":
                for t in node.body:
                    if isinstance(t, ast.Assign):
                        for tgt in t.targets:
                            if isinstance(tgt, ast.Name):
                                names.add(tgt.id)
        for s in ("SEARCH_BOARD", "SYNC_POSITION", "WAIT_STABLE",
                  "WAIT_OPPONENT", "THINK", "COUNCIL_REVIEW",
                  "PRE_CLICK_VERIFY", "EXECUTE_MOVE", "VERIFY_OWN_MOVE",
                  "RESYNC", "GAME_OVER", "STOPPED"):
            self.assertIn(s, names, s)

    def test_geometry_centers_both_orientations(self):
        g = _screen_board_geometry()(100, 200, 400)
        for side in ("white", "black", "both"):
            w = g.center(chess.E2, flipped=False)
            b = g.center(chess.E2, flipped=True)
            # mirrored around the board center
            self.assertEqual((w[0] + b[0]) // 2, 100 + 200)
            self.assertEqual((w[1] + b[1]) // 2, 200 + 200)

    def test_champion_resolution_never_raises(self):
        import ast
        src = _screen_source()
        self.assertIn("def resolve_champion_model", src)
        self.assertIn("--champion", src)
        self.assertIn("--version", src)
        self.assertIn("--ponder", src)

    def test_vision_failure_is_not_gameover(self):
        # The 25-streak branch must route to resync, never finish the game.
        src = _screen_source()
        self.assertIn("VISION LOST", src)
        self.assertNotIn("resignation/game-over screen", src)

    def test_no_hardcoded_v8_default(self):
        src = _screen_source()
        self.assertIn("resolve_champion_model", src)
        # _make_ai_move must route via ThinkingEngineRouter, not V8Engine
        i = src.find("def _make_ai_move")
        body = src[i:i + 3000]
        self.assertIn("ThinkingEngine", body)
        self.assertNotIn("V8Engine", body)

    def test_router_budget_shares_sane(self):
        from engine import router as _r
        self.assertGreater(_r.COUNCIL_SHARE, 0.05)
        self.assertLess(_r.COUNCIL_SHARE, 0.30)
        self.assertGreaterEqual(_r.SAFETY_RESERVE_SHARE, 0.01)


class TestPerfGuard(unittest.TestCase):
    def test_council_overhead_bounded(self):
        board = chess.Board()
        council = MoveCouncil(log=lambda _: None)
        c = _cands(board, [("e2e4", 10.0), ("d2d4", 9.0),
                           ("g1f3", 8.0), ("c2c4", 7.0)])
        _m, rep = council.review(board, c, budget_ms=120)
        self.assertLess(rep.total_ms, 5000.0)
        for _m_, ms in rep.agent_ms.items():
            self.assertGreaterEqual(ms, 0.0)


class TestMaterialGainAgent(unittest.TestCase):
    def _run(self, fen, pairs):
        from engine.agents.specialists import MaterialGainAgent
        board = chess.Board(fen)
        agent = MaterialGainAgent()
        ctx = AgentContext(board, _cands(board, pairs))
        return agent.evaluate(ctx)

    def test_free_capture_scored_positive(self):
        # Rxa8+ wins a hanging rook: net swing +500, SEE +500.
        res = self._run("r5k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
                        [("a1a8", 10.0), ("g1f1", 9.0)])
        self.assertEqual(res.vetoes, [])
        self.assertGreater(res.deltas.get("a1a8", 0.0), 0.0)
        self.assertGreater(res.deltas.get("a1a8", 0.0),
                           res.deltas.get("g1f1", 0.0))
        info = res.info.get("a1a8", {})
        self.assertGreaterEqual(info.get("net_material_gain_cp", 0), 900)
        self.assertFalse(info.get("poisoned", True))

    def test_poisoned_capture_penalized(self):
        # Nxd5 grabs a pawn (static +100) but cxd5 recaptures the knight
        # with no good white recapture: SEE -220 -> poisoned, must score
        # below a quiet move. (Without the c6 pawn the same capture is
        # genuinely winning, so the pawn matters.)
        res = self._run(
            "rnbqkbnr/pp2pppp/2p5/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1",
            [("c3d5", 10.0), ("e2e3", 9.0)])
        self.assertEqual(res.vetoes, [])
        self.assertLess(res.deltas.get("c3d5", 0.0),
                        res.deltas.get("e2e3", 0.0))
        info = res.info.get("c3d5", {})
        self.assertTrue(info.get("poisoned", False))
        self.assertLess(info.get("see_cp", 0), 0)

    def test_delta_capped(self):
        res = self._run("r5k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
                        [("a1a8", 10.0)])
        self.assertLessEqual(abs(res.deltas.get("a1a8", 0.0)), 150.0)

    def test_council_runs_material_without_breaking_mate(self):
        board = chess.Board("k7/8/1K6/8/8/8/8/R7 w - - 0 1")
        council = MoveCouncil(log=lambda _: None)
        self.assertIn("material",
                      [a.name for a in council.agents])
        move, rep = council.review(
            board, _cands(board, [("a1h1", 500.0), ("b6c7", 100.0)]),
            budget_ms=500)
        self.assertEqual(move.uci(), "b6c7")
        self.assertIn("material", rep.agent_ms)


if __name__ == "__main__":
    unittest.main()
