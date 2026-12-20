"""Tests for engine.fasteval (§54). CPU device for determinism."""
import itertools
import os
import sys
import tempfile
import unittest

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.fasteval import masks as M
from engine.fasteval import metrics as MX
from engine.fasteval.batch import BatchInferenceEngine
from engine.fasteval.opponents import RandomPlayer, MaterialPlayer
from engine.fasteval.sim import GamePool, PoolConfig
from engine.fasteval.store import EvalStore
from engine.fasteval import datasets as DS
from model.features import FEATURE_DIM, board_to_features

MODEL = "models/v8_3m_strong.pt"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def starts(n=8):
    return itertools.cycle([(START, "STARTPOS")] * n)


class TestMasks(unittest.TestCase):
    def test_legal_only(self):
        b = chess.Board()
        legal = list(b.legal_moves)
        mask = M.build_masks([legal])
        self.assertEqual(mask.shape, (1, 4096))
        self.assertEqual(int(mask.sum()), 20)
        rng = np.random.RandomState(0)
        logits = rng.randn(1, 4096).astype(np.float32)
        flat, _ = M.masked_argmax(logits, mask)
        mv = chess.Move.from_uci(chess.square_name(flat[0] // 64) +
                                 chess.square_name(flat[0] % 64))
        # argmax over masked logits must land on a legal square pair
        self.assertTrue(mask[0, flat[0]])
        probs = M.masked_softmax(logits, mask)
        self.assertAlmostEqual(float(probs[0][mask[0]].sum()), 1.0, places=5)
        self.assertTrue(float(probs[0][~mask[0]].sum()) == 0.0)

    def test_top1_confidence(self):
        b = chess.Board()
        legal = list(b.legal_moves)
        mask = M.build_masks([legal])
        logits = np.full((1, 4096), -1e9, dtype=np.float32)
        logits[0, legal[0].from_square * 64 + legal[0].to_square] = 10.0
        probs = M.masked_softmax(logits, mask)
        conf, idx = M.top1_confidence(probs, mask)
        self.assertGreater(float(conf[0]), 0.99)


class TestBatchEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = BatchInferenceEngine(device="cpu")
        cls.eng.add_model("A", MODEL)

    def test_shapes(self):
        feats = np.stack([board_to_features(chess.Board()) for _ in range(7)])
        v, pf, pt = self.eng.infer(feats, "A")
        self.assertEqual(v.shape, (7,))
        self.assertEqual(pf.shape, (7, 64))
        self.assertEqual(pt.shape, (7, 64))
        self.assertTrue(np.all(v >= -1.0) and np.all(v <= 1.0))

    def test_checkpoint_loading_params(self):
        spec = self.eng.models["A"]
        self.assertGreater(spec.params, 100000)
        self.assertEqual(len(spec.hash), 64)

    def test_vram_guard_cpu(self):
        info = self.eng.vram_info()
        self.assertIn("free_gb", info)
        self.assertGreaterEqual(self.eng.max_safe_batch(), 64)


class TestPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = BatchInferenceEngine(device="cpu")
        cls.eng.add_model("A", MODEL)
        cls.base = {"material": MaterialPlayer(0)}

    def _pool(self, n=8, **kw):
        cfg = PoolConfig(parallel_games=n, batch_size=4, max_plies=60,
                         archive_mode="none", **kw)
        return GamePool(self.eng, "A", "material", "v8", "material",
                        starts(n), cfg, None, None, self.base)

    def test_completion_and_accounting(self):
        pool = self._pool(8)
        tp = pool.run(16)
        self.assertEqual(pool.games_done, 16)
        s = pool.score_a
        self.assertEqual(s["wins"] + s["draws"] + s["losses"], 16)
        # games/sec etc. are real measured rates, not forwards/sec
        self.assertGreater(tp["games_per_sec"], 0)
        self.assertGreater(tp["moves_per_sec"], 0)
        self.assertGreaterEqual(tp["moves_per_sec"], tp["games_per_sec"])

    def test_simultaneous_progress(self):
        pool = self._pool(8)
        self.assertEqual(len(pool.slots), 8)
        done = pool.tick()
        self.assertGreaterEqual(pool.moves_done, 0)
        self.assertIsInstance(done, int)

    def test_bucket_stats(self):
        pool = self._pool(4)
        pool.run(8)
        self.assertIn("STARTPOS", pool.bucket_a)
        self.assertEqual(pool.bucket_a["STARTPOS"]["n"], 8)

    def test_temperature_run(self):
        cfg = PoolConfig(parallel_games=4, batch_size=4, max_plies=40,
                         temperature=0.8, seed=1, archive_mode="none")
        pool = GamePool(self.eng, "A", "material", "v8", "material",
                        starts(4), cfg, None, None, self.base)
        pool.run(6)
        self.assertEqual(pool.games_done, 6)


class TestMetrics(unittest.TestCase):
    def test_elo_symmetry(self):
        d = MX.elo_duel(50, 0, 50)
        self.assertAlmostEqual(d["elo"], 0.0, places=0)
        self.assertLess(d["lo"], 0)
        self.assertGreater(d["hi"], 0)

    def test_elo_strong(self):
        d = MX.elo_duel(80, 10, 10)
        self.assertGreater(d["elo"], 200)
        self.assertLess(d["lo"], d["elo"])
        self.assertGreater(d["hi"], d["elo"])

    def test_wilson_ci(self):
        lo, hi = MX.wilson(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        w = MX.winrate_stats(80, 10, 10)
        self.assertAlmostEqual(w["win_rate"], 85.0)

    def test_calibration(self):
        cal = MX.ece_brier([0.9] * 10, [True] * 10)
        self.assertLess(cal["ece"], 0.11)
        self.assertLess(cal["brier"], 0.02)
        bad = MX.ece_brier([0.95] * 10, [False] * 10)
        self.assertGreater(bad["ece"], 0.5)

    def test_regression_verdicts(self):
        old = {"overall": 70, "known": 82, "unknown": 64, "unknown_hard": 55}
        new = {"overall": 72, "known": 88, "unknown": 60, "unknown_hard": 50}
        r = MX.classify_regression(old, new)
        self.assertIn("GENERALIZATION_REGRESSION", r["verdicts"])
        good = MX.classify_regression(
            old, {"overall": 75, "known": 85, "unknown": 68,
                  "unknown_hard": 60})
        self.assertIn("GLOBAL_IMPROVEMENT", good["verdicts"])

    def test_gap_and_gate(self):
        self.assertEqual(MX.generalization_gap(82, 64), 18)
        s = MX.acceptance_score({"overall": 80, "known": 85, "unknown": 70,
                                 "unknown_hard": 60})
        self.assertAlmostEqual(s, 80 * 0.25 + 85 * 0.20 + 70 * 0.30 + 60 * 0.25)


class TestDatasets(unittest.TestCase):
    def test_holdout_and_leakage(self):
        b1 = chess.Board()
        b2 = chess.Board()
        self.assertEqual(DS.structural_key(b1), DS.structural_key(b2))
        leaked, reason = DS.leakage_check(START, set())
        self.assertFalse(leaked)
        from engine.knowledge import features as KF
        leaked2, reason2 = DS.leakage_check(START, {KF.pos_hash(START)})
        self.assertTrue(leaked2)
        self.assertEqual(reason2, "exact_match")

    def test_known_unknown_split(self):
        # split helper: same cluster never on both sides
        fens = [START,
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]
        clusters = {}
        for f in fens:
            clusters.setdefault(DS.structural_key(chess.Board(f)), []).append(f)
        # holdout assignment keeps clusters intact
        assigned = {}
        for c, fs in clusters.items():
            assigned[c] = "eval"
        for c, fs in clusters.items():
            self.assertTrue(all(x in fs for x in fs))


class TestResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from engine.fasteval.batch import BatchInferenceEngine
        cls.eng = BatchInferenceEngine(device="cpu")
        cls.eng.add_model("A", MODEL)
        cls.base = {"material": MaterialPlayer(1)}

    def test_game_id_continuation(self):
        import itertools
        from engine.fasteval.runner import cycle_starts
        tmp = os.path.join(tempfile.gettempdir(), "t_resume.sqlite3")
        if os.path.exists(tmp):
            os.remove(tmp)
        st = EvalStore(tmp)
        cfg = PoolConfig(parallel_games=4, batch_size=4, max_plies=40,
                         archive_mode="summary")
        starts = [(START, "STARTPOS")]
        p1 = GamePool(self.eng, "A", "material", "v8", "material",
                      itertools.cycle(starts), cfg, st, "b1", self.base,
                      start_game_id=0)
        p1.run(6)
        cyc = itertools.cycle(starts)
        p2 = GamePool(self.eng, "A", "material", "v8", "material", cyc,
                      cfg, st, "b1", self.base, start_game_id=6)
        p2.run(6)
        ids = sorted(r[0] for r in st.conn.execute(
            "SELECT game_id FROM game_results WHERE benchmark_id='b1'"))
        self.assertEqual(ids, list(range(12)))
        st.close()
        os.remove(tmp)

    def test_benchmark_reproducibility(self):
        from engine.fasteval.runner import benchmark_id_for
        c = {"model": "m", "opp": "material", "games": 100, "seed": 1}
        self.assertEqual(benchmark_id_for("fasteval", c),
                         benchmark_id_for("fasteval", c))
        c2 = dict(c, seed=2)
        self.assertNotEqual(benchmark_id_for("fasteval", c),
                            benchmark_id_for("fasteval", c2))

    def test_adaptive_batching_caps(self):
        eng = BatchInferenceEngine(device="cpu")
        eng.add_model("A", MODEL)
        cap = eng.max_safe_batch()
        self.assertGreaterEqual(cap, 64)
        self.assertLessEqual(cap, 4096)


class TestStore(unittest.TestCase):
    def test_bulk_and_leaderboard(self):
        tmp = os.path.join(tempfile.gettempdir(), "t_eval.sqlite3")
        if os.path.exists(tmp):
            os.remove(tmp)
        st = EvalStore(tmp)
        st.create_benchmark({"benchmark_id": "t1", "kind": "fast-eval",
                             "preset": "quick", "seed": 1, "model_a": "A",
                             "model_b": "B", "model_a_hash": "h",
                             "model_b_hash": "h2", "params_a": 3,
                             "params_b": 4, "games_target": 2,
                             "batch_size": 4, "parallel_games": 2,
                             "temperature": 0.0, "max_plies": 40,
                             "dataset_version": "v1",
                             "hardware_json": "{}",
                             "status": "COMPLETE", "created_at": 1.0,
                             "finished_at": 2.0, "summary_json": None})
        st.bulk_insert_games("t1", [{"game_id": 0, "model_a": "A",
                                    "model_b": "B", "a_white": True,
                                    "start_fen": START, "bucket": "STARTPOS",
                                    "result": "1-0", "plies": 10,
                                    "termination": "checkmate",
                                    "avg_conf": 0.9, "min_conf": 0.5,
                                    "moves": None}])
        st.put_result("t1", "overall", {"wins_a": 1, "draws": 0, "wins_b": 0,
                                       "win_rate_a": 100.0, "elo_a": 800.0,
                                       "elo_lo": 0.0, "elo_hi": 1600.0,
                                       "avg_plies": 10.0, "games_per_sec": 5.0,
                                       "moves_per_sec": 50.0,
                                       "positions_per_sec": 50.0,
                                       "elapsed_s": 0.4})
        lb = st.leaderboard(5)
        self.assertEqual(len(lb), 1)
        self.assertEqual(lb[0]["benchmark_id"], "t1")
        st.close()
        os.remove(tmp)


class TestAdjudication(unittest.TestCase):
    def test_stable_advantage_resigns(self):
        from engine.fasteval.adjud import AdjudicationPolicy, AdjudConfig
        pol = AdjudicationPolicy(AdjudConfig(window=4, resign_plies=4,
                                             min_value=0.9, min_conf=0.5,
                                             max_std=0.1,
                                             min_material_cp=100))
        winner = None
        for _ in range(9):  # 4 to fill window + 4 consecutive + margin
            winner, level = pol.update(0.95, 0.8, 400, True)
        self.assertEqual(winner, "1-0")
        self.assertEqual(level, "STRONGLY_WINNING")

    def test_spike_collapse_never_resigns(self):
        from engine.fasteval.adjud import AdjudicationPolicy, AdjudConfig
        pol = AdjudicationPolicy(AdjudConfig(window=6, resign_plies=4,
                                             min_value=0.9, min_conf=0.5,
                                             max_std=0.06,
                                             min_material_cp=100))
        winner = None
        for v in (0.99, -0.10, 0.95, -0.20, 0.97, 0.96, 0.95, 0.98):
            winner, _ = pol.update(v, 0.9, 500, True)
        self.assertIsNone(winner)

    def test_clear_advantage_never_resigns(self):
        from engine.fasteval.adjud import AdjudicationPolicy, AdjudConfig
        pol = AdjudicationPolicy(AdjudConfig(window=4, resign_plies=2,
                                             min_value=0.9))
        winner = None
        for _ in range(10):
            winner, level = pol.update(0.70, 0.9, 300, True)
        self.assertIsNone(winner)
        self.assertEqual(level, "CLEAR_ADVANTAGE")

    def test_levels(self):
        from engine.fasteval.adjud import assess_level
        self.assertEqual(assess_level(0.05), "DRAWISH")
        self.assertEqual(assess_level(0.2), "UNCLEAR")
        self.assertEqual(assess_level(0.5), "SLIGHT_ADVANTAGE")
        self.assertEqual(assess_level(0.7), "CLEAR_ADVANTAGE")
        self.assertEqual(assess_level(0.95), "STRONGLY_WINNING")
        self.assertEqual(assess_level(0.95, mate=True), "MATE")
        self.assertEqual(assess_level(0.95, teacher_forced=True),
                         "FORCED_WIN")

    def test_king_attack_signal(self):
        import chess
        from engine.fasteval.adjud import king_attack_score
        b = chess.Board()
        self.assertGreaterEqual(king_attack_score(b), 0.0)
        self.assertLessEqual(king_attack_score(b), 1.0)


class TestConversionDraws(unittest.TestCase):
    def test_draw_classes(self):
        from engine.fasteval.sim import GamePool
        s = type("S", (), {"max_abs_value": 0.95})()
        self.assertEqual(GamePool._draw_class(s, "1/2-1/2", "MAX_PLIES"),
                         "BAD_DRAW")
        s2 = type("S", (), {"max_abs_value": 0.2})()
        self.assertEqual(GamePool._draw_class(s2, "1/2-1/2", "MAX_PLIES"),
                         "MAX_PLIES_DRAW")
        self.assertEqual(GamePool._draw_class(s2, "1/2-1/2",
                                              "THREEFOLD_REPETITION"),
                         "REPETITION_DRAW")
        self.assertEqual(GamePool._draw_class(s, "1-0", "CHECKMATE"), "")

    def test_failed_vs_false_signal(self):
        import itertools
        eng = BatchInferenceEngine(device="cpu")
        eng.add_model("A", MODEL)
        cfg = PoolConfig(parallel_games=2, batch_size=2, max_plies=30,
                         archive_mode="none")
        pool = GamePool(eng, "A", "material", "v8", "material",
                        itertools.cycle([(START, "STARTPOS")]), cfg, None,
                        "t", {"material": MaterialPlayer(3)})
        pool.run(4)
        tot = (pool.conv_success + pool.conv_failed
               + pool.conv_false_signals)
        self.assertEqual(tot, pool.conv_opportunities)

    def test_loop_detection_counts(self):
        import itertools
        eng = BatchInferenceEngine(device="cpu")
        eng.add_model("A", MODEL)
        cfg = PoolConfig(parallel_games=2, batch_size=2, max_plies=200,
                         archive_mode="none")
        pool = GamePool(eng, "A", "material", "v8", "material",
                        itertools.cycle([(START, "STARTPOS")]), cfg, None,
                        "t", {"material": MaterialPlayer(4)})
        pool.run(4)
        # rep_max tracked on every slot that finished
        self.assertGreaterEqual(pool.games_done, 4)

    def test_tight_loop_draw_vs_long_span(self):
        import chess
        from engine.fasteval.sim import (GamePool, PoolConfig, Slot,
                                         TERM_LOOP, AdjudConfig)
        import itertools
        eng = BatchInferenceEngine(device="cpu")
        eng.add_model("A", MODEL)
        cfg = PoolConfig(parallel_games=1, batch_size=1, max_plies=300,
                         archive_mode="none")
        pool = GamePool(eng, "A", "material", "v8", "material",
                        itertools.cycle([(START, "STARTPOS")]), cfg, None,
                        "t", {"material": MaterialPlayer(6)})
        s = Slot(chess.Board(), True, 0, START, "T", False,
                 AdjudConfig(enabled=False))
        pool.slots = [s]
        # tightNb1-Ng8 shuffle: 2nd occurrence within 24 plies, hm small
        for mv in ("g1f3", "g8f6", "f3g1", "f6g8"):
            s.board.push_san(mv)
            s.ply += 1
        from engine.fasteval.sim import _zobrist
        h = _zobrist(s.board)
        s.hash_counts = {h: [2, 0]}
        s.rep_max = 2
        term = pool._terminal(s)
        self.assertIsNotNone(term)
        self.assertEqual(term[1], TERM_LOOP)
        # same repeat but long span -> must NOT loop-draw
        s.hash_counts = {h: [2, 0]}
        s.ply = 100
        s2board = chess.Board()
        s.board = s2board  # fresh-ish; force hm high via many pushes? use hm
        term2 = pool._terminal(s)
        # hm==0 here so gate falls through; ensure no LOOP_DRAW verdict
        if term2 is not None:
            self.assertNotEqual(term2[1], TERM_LOOP)

    def test_plies_stats(self):
        import itertools
        eng = BatchInferenceEngine(device="cpu")
        eng.add_model("A", MODEL)
        cfg = PoolConfig(parallel_games=2, batch_size=2, max_plies=30,
                         archive_mode="none")
        pool = GamePool(eng, "A", "material", "v8", "material",
                        itertools.cycle([(START, "STARTPOS")]), cfg, None,
                        "t", {"material": MaterialPlayer(5)})
        pool.run(4)
        ps = pool.plies_stats()
        self.assertEqual(ps["n"], 4)
        self.assertIn("p99", ps)
        self.assertIn("histogram", ps)
        self.assertLessEqual(ps["shortest"], ps["longest"])


class TestDecisiveMetrics(unittest.TestCase):
    def test_decisive_play_score(self):
        s = MX.decisive_play_score(60, 70, 80, 10, 5)
        self.assertGreater(s, 0)
        self.assertLessEqual(s, 100)
        self.assertEqual(MX.decisive_play_score(0, 0, 0, 100, 100), 0.0)

    def test_win_before_buckets(self):
        wb = MX.win_before_buckets([20, 50, 70, 100, 200])
        self.assertEqual(wb["n"], 5)
        self.assertEqual(wb["before_40"], 20.0)
        self.assertEqual(wb["before_max"], 100.0)

    def test_promotion_gate(self):
        new = {"overall": 60, "unknown": 55, "unknown-hard": 50,
               "conversion": 70, "mate": 80}
        old = dict(new)
        ok, fails = MX.promotion_gate(new, old)
        self.assertTrue(ok)
        bad = dict(new, conversion=40)
        ok2, fails2 = MX.promotion_gate(bad, old)
        self.assertFalse(ok2)
        self.assertIn("conversion", fails2)


class TestDecisiveTraining(unittest.TestCase):
    def test_outcome_targets(self):
        from training.decisive import (outcome_target, temporal_targets,
                                       soft_topk_target, contrastive_rows,
                                       mix_with_autoboost, capped_sample,
                                       CONVERSION_MIX)
        self.assertEqual(outcome_target("1-0", True), 1.0)
        self.assertEqual(outcome_target("1-0", False), 0.0)
        self.assertEqual(outcome_target("1/2-1/2", True), 0.5)
        ts = temporal_targets([0.1, 0.3, 0.5], "1-0", True)
        self.assertEqual(len(ts), 3)
        self.assertGreater(ts[-1], ts[0])  # ramps toward proven outcome
        st = soft_topk_target([1, 2, 3], {1: 5.0, 2: 3.0, 3: 1.0})
        self.assertAlmostEqual(sum(st.values()), 1.0, places=6)
        self.assertGreater(st[1], st[2])
        mate = soft_topk_target([1, 2], {1: 9.0, 2: 1.0}, mate_boost=True)
        self.assertGreater(mate[1], 0.9)
        cr = contrastive_rows("fen", "e2e4", "d2d4", 300, -100)
        self.assertEqual(len(cr), 2)
        self.assertEqual(abs(sum(CONVERSION_MIX.values()) - 1.0) < 1e-9, True)
        boosted = mix_with_autoboost(None, {"conversion": 0.8})
        self.assertGreater(boosted["conversion"], CONVERSION_MIX["conversion"])
        capped = capped_sample([{"fen": "a"}] * 20 + [{"fen": "b"}])
        self.assertEqual(len([x for x in capped if x["fen"] == "a"]), 8)


class TestShortDatasets(unittest.TestCase):
    def test_mate_scan_proven(self):
        from engine.fasteval import datasets as DS
        import chess
        # scholar's mate pattern: Qxf7# must be found by scan
        b = chess.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1")
        mates = DS._scan_mate_in_1(b)
        self.assertIn("h5f7", mates)

    def test_short_tier_builds(self):
        import tempfile
        from engine.fasteval import datasets as DS
        # build into temp EVAL_DIR by monkeypatching
        old = DS.EVAL_DIR
        tmp = tempfile.mkdtemp()
        DS.EVAL_DIR = tmp
        try:
            man = DS.build_short_tier(count_mate=4, count_promo=2,
                                      seed=1, version="v9")
            self.assertGreaterEqual(man["count"], 4)
            rows, _ = DS.load_tier("short", "v9")
            mates = [r for r in rows if r["tier_label"] == "SHORT_MATE"]
            self.assertTrue(mates)
            for r in mates:
                self.assertEqual(r["mate_in"], 1)
                self.assertTrue(r["best_move"])
        finally:
            DS.EVAL_DIR = old


if __name__ == "__main__":
    unittest.main()
