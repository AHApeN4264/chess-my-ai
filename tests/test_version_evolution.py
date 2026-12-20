"""Tests for the evolution infrastructure: gate decision, arch planner,
registry/promotion guards, hard mining, evolution resume.
"""
import json
import os
import tempfile
import unittest

from training.gate import evaluate_version_gate
from training import version_policy as vp
from training.arch_planner import count_params, check_all
from training.hard_mining import classify_game, conversion_stats, canonical_fen


class TestVersionGateDecision(unittest.TestCase):
    def test_pass_70_20_10(self):
        d = evaluate_version_gate({"wins": 700, "draws": 200,
                                   "losses": 100}, stage="FINAL")
        self.assertTrue(d.promote)

    def test_fail_69_31_0(self):
        d = evaluate_version_gate({"wins": 690, "draws": 310,
                                   "losses": 0}, stage="FINAL")
        self.assertFalse(d.promote)

    def test_screening_never_promotes(self):
        d = evaluate_version_gate({"wins": 95, "draws": 3, "losses": 2},
                                  stage="A")
        self.assertFalse(d.promote)


class TestArchPlanner(unittest.TestCase):
    def test_10m_count_matches_checkpoint(self):
        self.assertEqual(count_params(909, 3400, 1024, 256), 10021745)

    def test_all_budgets_within_tolerance(self):
        rep = check_all()
        bad = {k: v for k, v in rep.items() if not v["ok"]}
        self.assertEqual(bad, {}, f"budget violations: {bad}")

    def test_exact_counts_documented(self):
        rep = check_all()
        self.assertEqual(rep["10M"]["actual"], 10021745)
        self.assertEqual(rep["100M"]["actual"], 99554321)
        for cls in ("20M", "35M", "50M", "75M"):
            self.assertTrue(rep[cls]["ok"], cls)


class TestPromotionGuards(unittest.TestCase):
    def test_non_final_verdict_never_promotes(self):
        import training.model_registry as mr
        with self.assertRaises(RuntimeError):
            mr.promote("10.4", {"promote": True, "stage": "A"})

    def test_failed_verdict_never_promotes(self):
        import training.model_registry as mr
        with self.assertRaises(RuntimeError):
            mr.promote("10.4", {"promote": False, "stage": "FINAL"})

    def test_registry_statuses(self):
        import training.model_registry as mr
        self.assertIn("CHAMPION", mr.STATUSES)
        self.assertIn("EXPERIMENTAL", mr.STATUSES)
        self.assertIn("REJECTED", mr.STATUSES)

    def test_atomic_promotion_and_rollback(self):
        import training.model_registry as mr
        tmp = tempfile.mkdtemp()
        try:
            c1 = os.path.join(tmp, "c1.pt")
            c2 = os.path.join(tmp, "c2.pt")
            with open(c1, "wb") as f:
                f.write(b"weights-one")
            with open(c2, "wb") as f:
                f.write(b"weights-two-longer")
            mr.REGISTRY_PATH = os.path.join(tmp, "registry.json")
            mr.CHAMPION_POINTER = os.path.join(tmp, "champion.json")
            # register without torch: monkeypatch provenance
            orig = mr.checkpoint_provenance
            mr.checkpoint_provenance = lambda p: {
                "checkpoint": os.path.basename(p),
                "checkpoint_hash": mr.sha256_file(p),
                "parameter_count": 10_021_745}
            try:
                mr.register_version("10.3", c1, status="CHAMPION")
                mr.register_version("10.4", c2, status="CANDIDATE")
                v = vp.version_verdict(700, 200, 100, stage="FINAL")
                champ = mr.promote("10.4", v, champion_dir=tmp)
                self.assertTrue(os.path.isfile(champ["path"]))
                with open(champ["path"], "rb") as f:
                    self.assertEqual(f.read(), b"weights-two-longer")
                # candidate file untouched, champion is a separate copy
                with open(c2, "rb") as f:
                    self.assertEqual(f.read(), b"weights-two-longer")
                rb = mr.rollback()
                self.assertEqual(rb["version"], "10.3")
            finally:
                mr.checkpoint_provenance = orig
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


class TestHardMining(unittest.TestCase):
    def test_canonical_dedup(self):
        self.assertEqual(canonical_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
                         canonical_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 5 27"))

    def test_max_length_draw_is_bad_draw(self):
        g = {"result": "DRAW", "max_plies": True, "moves_uci": [],
             "initial_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}
        reasons = classify_game(g)
        self.assertIn("bad_draw", reasons)
        self.assertIn("max_length_draw", reasons)

    def test_conversion_stats(self):
        games = [{"result": "WIN"}, {"result": "DRAW", "max_plies": True,
                                    "moves_uci": [], "initial_fen": ""}]
        s = conversion_stats(games)
        self.assertEqual(s["games"], 2)
        self.assertEqual(s["max_length_draws"], 1)


class TestEvolutionResume(unittest.TestCase):
    def test_state_roundtrip(self):
        import training.evolution as evo
        tmp = tempfile.mkdtemp()
        try:
            evo.STATE_PATH = os.path.join(tmp, "state.json")
            evo.LOG_PATH = os.path.join(tmp, "evolution.jsonl")
            st = evo.init_state("10.3", target="10.4")
            self.assertEqual(st["champion"], "10.3")
            self.assertEqual(st["target"], "10.4")
            self.assertEqual(st["required_baseline"], "10.3")
            st2 = evo.load_state()
            self.assertEqual(st2["target"], "10.4")
            v = vp.version_verdict(500, 300, 200, stage="FINAL")
            evo.record_gate(st2, "FINAL", "reports/x.json", v)
            st3 = evo.load_state()
            # 50% wins is FAIL -> stays on same target, status TRAINING
            self.assertEqual(st3["target"], "10.4")
            self.assertEqual(st3["status"], "TRAINING")
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_plateau_guard_suggests_change(self):
        import training.evolution as evo
        st = {"history": [{"val_loss": 1.0}, {"val_loss": 1.0},
                          {"val_loss": 1.0}]}
        plan = evo.plan_experiment(st)
        self.assertIn("teacher", plan["reason"].lower()
                      or plan["action"].lower() or "vary")


class TestNoBypass(unittest.TestCase):
    def test_gate_module_threshold_is_70(self):
        from training.gate import WIN_RATE_THRESHOLD
        self.assertAlmostEqual(float(WIN_RATE_THRESHOLD), 0.70)

    def test_benchmark_default_is_70(self):
        from arena.benchmark import MatchConfig
        import dataclasses
        d = {f.name: f.default for f in dataclasses.fields(MatchConfig)
             if f.default is not dataclasses.MISSING}
        self.assertAlmostEqual(float(d["threshold"]), 0.70)

    def test_auto_improve_requires_final_sample(self):
        from training.auto_improve import AutoImproveConfig
        cfg = AutoImproveConfig()
        self.assertGreaterEqual(int(cfg.min_gate_games), 1000)
        self.assertEqual(str(cfg.gate_stage).upper(), "FINAL")


if __name__ == "__main__":
    unittest.main()
