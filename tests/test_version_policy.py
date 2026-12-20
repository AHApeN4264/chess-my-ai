"""Tests for the version-promotion policy (training/version_policy.py).

The core honesty property: draws NEVER turn 69% wins into a promotion.
70W/20D/10L (win_rate 0.70) on FINAL => PASS.
69W/31D/0L  (win_rate 0.69) on FINAL => FAIL (even with zero losses).
"""
import unittest

from training import version_policy as vp


class TestVersions(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(vp.parse_version("10.4"), (10, 4))

    def test_next_minor(self):
        self.assertEqual(vp.next_version("10.4"), "10.5")

    def test_next_major_rollover(self):
        self.assertEqual(vp.next_version("10.9"), "11.0")
        self.assertEqual(vp.next_version("11.9"), "12.0")

    def test_bad_version(self):
        with self.assertRaises(ValueError):
            vp.parse_version("10")

    def test_required_baseline(self):
        self.assertEqual(vp.required_baseline("10.5"), "10.4")
        self.assertEqual(vp.required_baseline("11.0"), "10.9")
        self.assertEqual(vp.required_baseline("12.0"), "11.9")

    def test_major_bump(self):
        self.assertTrue(vp.is_major_bump("10.9", "11.0"))
        self.assertFalse(vp.is_major_bump("10.4", "10.5"))

    def test_param_class(self):
        self.assertEqual(vp.param_class_for(10), "10M")
        self.assertEqual(vp.param_class_for(11), "20M")
        self.assertEqual(vp.param_class_for(12), "35M")
        self.assertEqual(vp.param_class_for(13), "50M")
        self.assertEqual(vp.param_class_for(14), "75M")
        self.assertEqual(vp.param_class_for(15), "100M")


class TestThreshold(unittest.TestCase):
    def test_threshold_is_70(self):
        self.assertAlmostEqual(vp.PROMOTION_WIN_RATE_THRESHOLD, 0.70)

    def test_stages(self):
        self.assertEqual(dict(vp.STAGES),
                         {"A": 100, "B": 250, "C": 500, "FINAL": 1000})

    def test_70_20_10_passes_final(self):
        v = vp.version_verdict(700, 200, 100, stage="FINAL")
        self.assertTrue(v["promote"])
        self.assertEqual(v["verdict"], "PASS")

    def test_69_31_0_fails_despite_zero_losses(self):
        v = vp.version_verdict(690, 310, 0, stage="FINAL")
        self.assertFalse(v["promote"])
        self.assertEqual(v["verdict"], "FAIL")

    def test_699_per_mille_fails(self):
        v = vp.version_verdict(699, 201, 100, stage="FINAL")
        self.assertFalse(v["promote"])

    def test_small_sample_fails(self):
        v = vp.version_verdict(70, 20, 10, stage="FINAL")
        self.assertFalse(v["promote"])
        self.assertIn("INSUFFICIENT_SAMPLE", " ".join(v["reasons"]))

    def test_non_final_never_promotes(self):
        v = vp.version_verdict(95, 3, 2, stage="A")
        self.assertFalse(v["promote"])

    def test_chess_score_is_info_only(self):
        # 69 wins + 31 draws = chess score 0.845 but raw win rate 0.69.
        v = vp.version_verdict(690, 310, 0, stage="FINAL")
        self.assertGreater(v["chess_score"], 0.80)
        self.assertFalse(v["promote"])

    def test_invalid_ratio_voids(self):
        v = vp.version_verdict(700, 200, 100, invalid=200, errors=0,
                               stage="FINAL")
        self.assertFalse(v["promote"])

    def test_boundary_extension_flag(self):
        v = vp.version_verdict(710, 200, 90, stage="FINAL")
        self.assertTrue(v["needs_extension"])
        v2 = vp.version_verdict(900, 50, 50, stage="FINAL")
        self.assertFalse(v2["needs_extension"])


class TestBudgets(unittest.TestCase):
    def test_all_nominal_pass(self):
        for cls, target in vp.PARAM_TARGETS.items():
            ok, _ = vp.check_param_budget(target, cls)
            self.assertTrue(ok, cls)

    def test_14m_is_not_20m(self):
        ok, _ = vp.check_param_budget(14_000_000, "20M")
        self.assertFalse(ok)

    def test_27m_is_not_20m(self):
        ok, _ = vp.check_param_budget(27_000_000, "20M")
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
