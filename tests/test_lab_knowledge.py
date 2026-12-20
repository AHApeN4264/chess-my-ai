"""Tests: knowledge store, curriculum, experiments, prompts, Model Lab."""
import os
import tempfile
import unittest


class TestKnowledgeStore(unittest.TestCase):
    def test_ingest_dedup_select(self):
        import training.knowledge_store as ks
        tmp = tempfile.mkdtemp()
        ks.POSITIONS_PATH = os.path.join(tmp, "positions.jsonl")
        rows = [
            {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
             "source_game": "g1", "model_version": "10.3",
             "failure_reason": "tactical_blunder", "difficulty": 3.0},
            {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
             "source_game": "g2", "model_version": "10.3"},
        ]
        r = ks.ingest(rows, verify_teacher=lambda f: {
            "best_move": "e7e5", "cp": 20, "alternatives": [],
            "wdl": "draw-ish", "mate": None})
        self.assertEqual(r["added"], 1)
        self.assertEqual(r["dupes"], 1)
        sel = ks.select_for_training(limit=10)
        self.assertEqual(len(sel), 1)
        self.assertTrue(sel[0]["verified"])
        self.assertEqual(ks.mark_trained([rows[0]["fen"]]), 1)


class TestCurriculum(unittest.TestCase):
    def test_failure_shift(self):
        from training.curriculum import DEFAULT_MIX, adjust_on_fail
        m = adjust_on_fail(DEFAULT_MIX, ["endgame_failure"])
        self.assertGreater(m["endgames"], DEFAULT_MIX["endgames"])
        self.assertAlmostEqual(sum(m.values()), 1.0, places=3)

    def test_validate_rejects(self):
        from training.curriculum import validate_mix
        with self.assertRaises(ValueError):
            validate_mix({"nope": 1.0})
        with self.assertRaises(ValueError):
            validate_mix({"general": 0.5})


class TestExperiments(unittest.TestCase):
    def test_veto_repeat(self):
        import training.experiments as ex
        tmp = tempfile.mkdtemp()
        ex.EXP_DIR = os.path.join(tmp, "exp")
        cfg = {"lr": 0.001, "arch": "x"}
        ex.record("t1", "h", "b10.3", {"lr": 0.001}, cfg, 1, {},
                  {"w": 0.5}, {"w": 0.4}, "failed", "revert")
        bad = ex.known_failed(cfg)
        self.assertIsNotNone(bad)
        self.assertEqual(bad["name"], "t1")
        self.assertIsNone(ex.known_failed({"lr": 0.002}))


class TestPrompts(unittest.TestCase):
    def test_registry_hashes_stable(self):
        import prompts as _p
        h1 = _p.prompt_hash("training_plan")
        h2 = _p.prompt_hash("training_plan")
        self.assertEqual(h1, h2)
        self.assertEqual(len(_p.REGISTRY), 8)

    def test_schema_validation(self):
        import prompts as _p
        self.assertEqual(_p.validate_output("training_plan", {}), [
            "missing key: diagnosis", "missing key: curriculum_shift",
            "missing key: expected_signal"])
        self.assertEqual(_p.validate_output(
            "training_plan", {"diagnosis": "x", "curriculum_shift": {},
                              "expected_signal": "y"}), [])


class TestModelLab(unittest.TestCase):
    def ev(self, **kw):
        base = {"arena": {"games": 1200, "wins": 840, "draws": 240,
                          "losses": 120, "elo": 120.0, "elo_lo": 90.0,
                          "elo_hi": 150.0},
                "measurement": {"scores": {
                    "mate_detection": 90, "tactical_correctness": 80,
                    "forcing_move": 80, "endgame": 70}},
                "conversion": {"conversion_rate": 0.6, "games": 1200},
                "perf": {"pos_per_sec": 14000},
                "stability": {"moves": 100000, "crashes": 0,
                              "illegal_moves": 0},
                "draws": {"bad_draw_rate": 0.1, "games": 1200}}
        base.update(kw)
        return base

    def test_rated_full_sample(self):
        from arena import model_lab as _lab
        r = _lab.rate(self.ev())
        self.assertEqual(r["state"], "RATED")
        self.assertEqual(r["confidence"], "HIGH")
        self.assertIn("strength", r["sub_scores"])
        self.assertLessEqual(r["overall"], 10.0)

    def test_unrated_empty(self):
        from arena import model_lab as _lab
        r = _lab.rate({})
        self.assertEqual(r["state"], "UNRATED")
        self.assertIsNone(r["overall"])

    def test_no_fake_10(self):
        from arena import model_lab as _lab
        r = _lab.rate(self.ev())
        self.assertLess(r["overall"], 10.0)  # draws 0.1 etc. cap it
        thin = self.ev()
        thin["arena"] = dict(thin["arena"], games=20)
        r2 = _lab.rate(thin)
        self.assertNotEqual(r2["state"], "RATED")
        self.assertLessEqual(r2["overall"], 8.0 + 1e-9)

    def test_illegal_caps_score(self):
        from arena import model_lab as _lab
        ev = self.ev()
        ev["stability"] = {"moves": 1000, "crashes": 0, "illegal_moves": 5}
        r = _lab.rate(ev)
        self.assertLessEqual(r["overall"], 4.0)

    def test_no_version_bonus(self):
        from arena import model_lab as _lab
        self.assertEqual(_lab.rate(self.ev())["overall"],
                         _lab.rate(self.ev())["overall"])


if __name__ == "__main__":
    unittest.main()
