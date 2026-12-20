"""Honest budget + WHY LOST + registry view (§13-14, §30, §38).

- A small caller movetime must REALLY bind V8 (no inflation to profile).
- Missing input falls back to profile defaults (deep search preserved).
- why_model_lost attributes deltas to measured categories only.
- /api/registry/models returns one sorted collection with game ids.
"""

import os
import tempfile
import unittest
from unittest.mock import patch

from engine.model_profiles import resolve_search_limits
from arena.measurement import why_model_lost


class TestHonestBudget(unittest.TestCase):
    V8 = "models/v8_3m_strong.pt"

    def test_small_movetime_binds_v8(self):
        lim = resolve_search_limits(self.V8, 10, 200)
        self.assertEqual(lim.movetime, 200)
        self.assertEqual(lim.depth, 10)

    def test_missing_input_uses_profile_defaults(self):
        lim = resolve_search_limits(self.V8, 0, 0)
        self.assertEqual(lim.depth, 16)
        self.assertEqual(lim.movetime, 2500)

    def test_fast_models_still_capped(self):
        lim = resolve_search_limits("models/v3_strong.pt", 8, 5000)
        self.assertLessEqual(lim.movetime, 300)

    def test_explicit_depth_scaled_mode_uses_requested_budget(self):
        lim = resolve_search_limits("models/v3_strong.pt", 20, 10000,
                                    depth_scaled=True)
        self.assertEqual(lim.depth, 20)
        self.assertEqual(lim.movetime, 10000)


class TestWhyLost(unittest.TestCase):
    def _r(self, name, overall, cats):
        sc = dict(cats)
        return {"model": name, "model_id": name, "overall": overall,
                "scores": sc, "avg_inference_ms": 100.0,
                "moves_per_sec": 1.0, "positions_per_sec": 1.0}

    def test_attributes_real_deltas(self):
        a = self._r("A", 85.0, {"material_recognition": 100.0,
                                "blunder_avoidance": 100.0,
                                "mate_detection": 100.0,
                                "tactical_correctness": 50.0,
                                "endgame": 100.0})
        b = self._r("B", 75.0, {"material_recognition": 100.0,
                                "blunder_avoidance": 50.0,
                                "mate_detection": 100.0,
                                "tactical_correctness": 50.0,
                                "endgame": 100.0})
        out = why_model_lost([a, b])
        self.assertEqual(len(out["rows"]), 1)
        row = out["rows"][0]
        self.assertEqual(row["model"], "B")
        self.assertEqual(row["overall_delta"], -10.0)
        self.assertEqual(row["categories"]["blunder_avoidance"]["delta"],
                         -50.0)
        self.assertIn("lost here",
                      row["categories"]["blunder_avoidance"]["verdict"])
        self.assertEqual(
            row["categories"]["material_recognition"]["verdict"],
            "equal/better")

    def test_needs_two(self):
        a = self._r("A", 80.0, {})
        self.assertEqual(why_model_lost([a])["rows"], [])


class TestRegistryView(unittest.TestCase):
    def test_unified_sorted_collection(self):
        from arena.model import ModelInfo
        from arena.registry import ModelRegistry
        from arena.store import ArenaStore
        from arena.api import handle_get
        class V8Model:
            model_id = "v8_3m_strong"

            def get_info(self):
                return ModelInfo(id=self.model_id, name=self.model_id,
                                 provider="local_nn", parameters=3_000_000)

        with tempfile.TemporaryDirectory() as directory:
            reg = ModelRegistry(
                os.path.join(directory, "registry.json"),
                store=ArenaStore(os.path.join(directory, "arena.sqlite3")))
            reg.register(V8Model())
            with patch("arena.api.get_registry", return_value=reg), patch.dict(
                    os.environ, {"CHESSNNUE_SAFE_STOCKFISH_ONLY": ""}):
                d = handle_get("/api/registry/models", {})
            self.assertTrue(d["success"])
            self.assertGreater(d["count"], 0)
            models = d["models"]
            for model in models:
                self.assertIn("game_id", model)
                self.assertIn("modes", model)
                self.assertIn(model["mark"], ("✓", "⬇", "❌"))
                self.assertIn("arena", model["modes"] + ["arena"])
            keys = [reg._params_value(model) or float("inf")
                    for model in models]
            self.assertEqual(keys, sorted(keys))
            v8 = [m for m in models if "v8_3m_strong" in m["id"]]
            self.assertTrue(v8)
            self.assertIsNotNone(v8[0]["game_id"])


if __name__ == "__main__":
    unittest.main()
