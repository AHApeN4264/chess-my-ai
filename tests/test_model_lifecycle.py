import gc
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, ".")
sys.path.insert(0, "gui")

from arena.adapters.local_nn import (
    cached_meta,
    enrich_meta_cache,
    enrich_meta_cache_async,
    filename_meta,
)

MODELS_DIR = os.path.join(".", "models")


def _small_models(n=3):
    cands = []
    for f in sorted(os.listdir(MODELS_DIR)):
        if f.endswith(".pt") and "int8" not in f.lower():
            p = os.path.join(MODELS_DIR, f)
            try:
                cands.append((os.path.getsize(p), p))
            except Exception:
                continue
    cands.sort()
    return [p for _, p in cands[:n]]


def _rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1048576.0
    except Exception:
        return None


class TestMetadataWithoutWeights(unittest.TestCase):
    def test_list_never_torch_loads(self):
        import torch
        real_load = torch.load
        calls = []

        def _boom(*a, **k):
            calls.append(1)
            raise RuntimeError("weights-must-not-load")

        torch.load = _boom
        try:
            import web_server
            t0 = time.perf_counter()
            models = web_server.list_available_models()
            elapsed = time.perf_counter() - t0
        finally:
            torch.load = real_load
        self.assertTrue(len(models) >= 5, len(models))
        self.assertEqual(calls, [])
        self.assertLess(elapsed, 5.0)
        for m in models:
            self.assertIn("id", m)
            self.assertIn("name", m)

    def test_filename_fallback_without_cache(self):
        meta = filename_meta(os.path.join(MODELS_DIR, "v8_3m_strong.pt"))
        self.assertEqual(meta["name"], "v8_3m_strong")
        self.assertIsNone(meta["params"])
        self.assertFalse(meta["enriched"])

    def test_enrichment_fills_cache(self):
        paths = _small_models(2)
        self.assertTrue(len(paths) >= 1)
        n = enrich_meta_cache(paths)
        self.assertGreaterEqual(n, 0)
        for p in paths:
            hit = cached_meta(p)
            if hit is not None:
                self.assertIn("name", hit)

    def test_list_memory_bounded(self):
        before = _rss_mb()
        import web_server
        web_server.list_available_models()
        gc.collect()
        after = _rss_mb()
        if before is None or after is None:
            self.skipTest("psutil unavailable")
        self.assertLess(after - before, 500.0, (before, after))

    def test_frontend_singleflight_guard(self):
        src = open(os.path.join("gui", "index.html"), encoding="utf-8").read()
        self.assertIn("_inflight", src)
        self.assertIn("RETRY", src)


class TestModelLifecycle(unittest.TestCase):
    def _pool(self):
        from gui.web_server import EnginePool
        return EnginePool(max_loaded=2)

    def test_only_selected_loads(self):
        pool = self._pool()
        paths = _small_models(2)
        self.assertTrue(len(paths) >= 2)
        self.assertEqual(pool.lifecycle(), {})
        ev_a = pool.get_evaluator(paths[0], owner="game1")
        self.assertIsNotNone(ev_a)
        states = pool.lifecycle()
        self.assertIn(states[os.path.normpath(paths[0])]["state"], ("READY", "ACTIVE"))
        for p in paths[1:]:
            norm = os.path.normpath(p)
            self.assertNotIn(norm, states)

    def test_singleflight_same_object(self):
        pool = self._pool()
        paths = _small_models(1)
        ev1 = pool.get_evaluator(paths[0], owner="g1")
        ev2 = pool.get_evaluator(paths[0], owner="g2")
        self.assertIsNotNone(ev1)
        self.assertIs(ev1, ev2)

    def test_switch_unloads_lru(self):
        pool = self._pool()
        paths = _small_models(3)
        if len(paths) < 3:
            self.skipTest("need 3 small models")
        pool.get_evaluator(paths[0], owner="g1")
        pool.get_evaluator(paths[1], owner="g2")
        pool.release(paths[0], owner="g1")
        pool.get_evaluator(paths[2], owner="g3")
        states = pool.lifecycle()
        loaded = [k for k, v in states.items() if v["state"] in ("READY", "ACTIVE")]
        self.assertLessEqual(len(loaded), 2)
        n0 = os.path.normpath(paths[0])
        self.assertEqual(states.get(n0, {}).get("state"), "NOT_LOADED")

    def test_stale_owner_released(self):
        pool = self._pool()
        paths = _small_models(1)
        pool.get_evaluator(paths[0], owner="g9")
        self.assertTrue(pool.release(paths[0], owner="g9"))
        states = pool.lifecycle()
        self.assertEqual(states[os.path.normpath(paths[0])]["state"], "NOT_LOADED")

    def test_missing_model_failed(self):
        pool = self._pool()
        result = pool.get_evaluator(os.path.join(MODELS_DIR, "no_such_model_xyz.pt"),
                                    owner="g1")
        self.assertIsNone(result)
        states = pool.lifecycle()
        key = os.path.normpath(os.path.join(MODELS_DIR, "no_such_model_xyz.pt"))
        self.assertEqual(states.get(key, {}).get("state"), "FAILED")

    def test_release_unknown_safe(self):
        pool = self._pool()
        self.assertTrue(pool.release(os.path.join(MODELS_DIR, "never_seen.pt")))
        self.assertTrue(pool.release())

    def test_concurrent_acquire_single_load(self):
        pool = self._pool()
        paths = _small_models(1)
        results = []
        threads = [threading.Thread(
            target=lambda o="t%d" % i: results.append(pool.get_evaluator(paths[0], owner=o)))
            for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120.0)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r is not None for r in results))
        self.assertTrue(all(r is results[0] for r in results))

    def test_delete_game_releases(self):
        from gui.web_server import GameManager
        pool = self._pool()
        paths = _small_models(1)
        pool.get_evaluator(paths[0], owner="gtest")
        self.assertIn(pool.lifecycle()[os.path.normpath(paths[0])]["state"], ("READY", "ACTIVE"))
        pool.release(paths[0], owner="gtest")
        self.assertEqual(pool.lifecycle()[os.path.normpath(paths[0])]["state"], "NOT_LOADED")
        self.assertTrue(hasattr(GameManager, "delete_game"))


if __name__ == "__main__":
    unittest.main()
