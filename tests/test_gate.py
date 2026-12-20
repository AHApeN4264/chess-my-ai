"""Tests for the honest strength gate (training.gate)."""
import os
import tempfile
import unittest

from training.gate import (
    GateConfig, evaluate_gate, composite_score, score_of, winrate_of,
    elo_from_score, elo_ci, wilson, PromotionLedger,
)


class TestStats(unittest.TestCase):
    def test_score_of(self):
        self.assertAlmostEqual(score_of(60, 20, 20), 0.7)
        self.assertAlmostEqual(score_of(0, 0, 0), 0.5)

    def test_winrate_is_not_score(self):
        # 50% wins + 80% draws must NOT read as 90% "winrate"
        self.assertAlmostEqual(winrate_of(50, 80, 70), 0.25)
        self.assertAlmostEqual(score_of(50, 80, 70), 0.45)

    def test_elo_monotonic(self):
        self.assertGreater(elo_from_score(0.75), elo_from_score(0.5))
        self.assertLess(elo_from_score(0.25), elo_from_score(0.5))

    def test_elo_ci_brackets_point(self):
        ci = elo_ci(60, 20, 20)
        self.assertLessEqual(ci["lo"], ci["elo"])
        self.assertGreaterEqual(ci["hi"], ci["elo"])

    def test_ci_narrows_with_more_games(self):
        small = elo_ci(6, 2, 2)
        big = elo_ci(600, 200, 200)
        self.assertGreater(small["hi"] - small["lo"],
                           big["hi"] - big["lo"])

    def test_wilson_bounds(self):
        lo, hi = wilson(5, 10)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)


class TestGate(unittest.TestCase):
    def cfg(self, **kw):
        return GateConfig(**kw)

    def test_rejects_tiny_sample(self):
        d = evaluate_gate({"wins": 30, "draws": 0, "losses": 0},
                          cfg=self.cfg(min_games=200))
        self.assertFalse(d.promote)
        self.assertIn("INSUFFICIENT_SAMPLE", d.verdicts)

    def test_rejects_weaker_model(self):
        d = evaluate_gate({"wins": 40, "draws": 60, "losses": 100},
                          cfg=self.cfg(min_games=100))
        self.assertFalse(d.promote)
        self.assertIn("WEAKER_THAN_BEST", d.verdicts)

    def test_rejects_practically_equal(self):
        # 101/100/99 -> score ~0.502, inside the equal band
        d = evaluate_gate({"wins": 101, "draws": 100, "losses": 99},
                          cfg=self.cfg(min_games=100))
        self.assertFalse(d.promote)
        self.assertIn("PRACTICALLY_EQUAL", d.verdicts)

    def test_promotes_clear_winner(self):
        d = evaluate_gate({"wins": 130, "draws": 60, "losses": 10},
                          cfg=self.cfg(min_games=100))
        self.assertTrue(d.promote)
        self.assertIn("STRONGER", d.verdicts)
        self.assertGreater(d.elo, 0)

    def test_regression_blocks_promotion(self):
        d = evaluate_gate({"wins": 130, "draws": 60, "losses": 10},
                          regressions={"tactical": -0.05},
                          cfg=self.cfg(min_games=100))
        self.assertFalse(d.promote)
        self.assertIn("REGRESSION_TACTICAL", d.verdicts)

    def test_small_regression_tolerated(self):
        d = evaluate_gate({"wins": 130, "draws": 60, "losses": 10},
                          regressions={"tactical": -0.01},
                          cfg=self.cfg(min_games=100))
        self.assertTrue(d.promote)

    def test_worse_than_previous_candidate(self):
        prev = {"wins": 160, "draws": 30, "losses": 10}   # score 0.875
        cur = {"wins": 120, "draws": 40, "losses": 40}    # score 0.70
        d = evaluate_gate(cur, baseline_match=prev,
                          cfg=self.cfg(min_games=100))
        self.assertFalse(d.promote)
        self.assertIn("WORSE_THAN_PREVIOUS_CANDIDATE", d.verdicts)

    def test_loss_alone_never_promotes(self):
        # a candidate that is strong but whose secondary metrics are absent
        # still promotes on game strength (that is the primary criterion)
        d = evaluate_gate({"wins": 150, "draws": 30, "losses": 20},
                          cfg=self.cfg(min_games=100))
        self.assertTrue(d.promote)
        self.assertEqual(d.verdicts, ["STRONGER"])


class TestComposite(unittest.TestCase):
    def test_primary_weight_is_tournament(self):
        w = GateConfig().weights
        self.assertEqual(max(w, key=lambda k: w[k]), "tournament")
        self.assertGreaterEqual(w["tournament"], 0.4)

    def test_composite_requires_all_components(self):
        full = composite_score({"tournament": 1, "tactical": 1, "unseen": 1,
                                "conversion": 1, "calibration": 1})
        self.assertAlmostEqual(full, 1.0)
        partial = composite_score({"tournament": 1})
        self.assertLess(partial, 1.0)


class TestLedger(unittest.TestCase):
    def test_roundtrip_and_last_promotion(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "ledger.jsonl")
        led = PromotionLedger(path)
        led.record({"generation": 1,
                    "decision": {"promote": False, "reason": "weak"}})
        led.record({"generation": 2,
                    "decision": {"promote": True, "reason": "stronger"}})
        self.assertEqual(len(led.history()), 2)
        last = led.last_promotion()
        self.assertIsNotNone(last)
        self.assertEqual(last["generation"], 2)
        os.remove(path)
        os.rmdir(tmp)

    def test_empty_ledger(self):
        tmp = tempfile.mkdtemp()
        led = PromotionLedger(os.path.join(tmp, "l.jsonl"))
        self.assertEqual(led.history(), [])
        self.assertIsNone(led.last_promotion())
        os.rmdir(tmp)


if __name__ == "__main__":
    unittest.main()
