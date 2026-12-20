"""Tests for the model stats tracker and API endpoint."""
import os
import json
import sys
import unittest
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.stats_tracker import ModelStatsTracker


class TestModelStatsTracker(unittest.TestCase):
    """Unit tests for ModelStatsTracker."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.stats_file = os.path.join(self.tmpdir, "test_model_stats.json")
        self.tracker = ModelStatsTracker(stats_file=self.stats_file)

    def tearDown(self):
        if os.path.exists(self.stats_file):
            os.remove(self.stats_file)
        tmp = self.stats_file + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)
        os.rmdir(self.tmpdir)

    def test_record_single_move(self):
        result = self.tracker.record_move("v4_master.pt", 150.0, nodes=5000, depth=6, nps=33000)
        self.assertEqual(result["total_moves"], 1)
        self.assertAlmostEqual(result["avg_time_ms"], 150.0, places=0)
        self.assertAlmostEqual(result["last_move_time_ms"], 150.0, places=0)
        self.assertEqual(result["avg_nodes"], 5000.0)
        self.assertAlmostEqual(result["avg_depth"], 6.0, places=0)

    def test_record_multiple_moves_averages(self):
        self.tracker.record_move("best.pt", 100.0, nodes=3000, depth=4, nps=30000)
        result = self.tracker.record_move("best.pt", 200.0, nodes=7000, depth=6, nps=40000)
        self.assertEqual(result["total_moves"], 2)
        self.assertAlmostEqual(result["avg_time_ms"], 150.0, places=0)
        self.assertEqual(result["avg_nodes"], 5000.0)
        self.assertAlmostEqual(result["avg_depth"], 5.0, places=0)
        self.assertAlmostEqual(result["min_time_ms"], 100.0, places=0)
        self.assertAlmostEqual(result["max_time_ms"], 200.0, places=0)

    def test_persistence(self):
        self.tracker.record_move("v3_strong.pt", 80.0, nodes=2000, depth=5, nps=25000)

                                                                  
        tracker2 = ModelStatsTracker(stats_file=self.stats_file)
        stats = tracker2.get_model_stats("v3_strong.pt")
        self.assertEqual(stats["total_moves"], 1)
        self.assertAlmostEqual(stats["avg_time_ms"], 80.0, places=0)

    def test_get_model_stats_missing(self):
        stats = self.tracker.get_model_stats("nonexistent.pt")
        self.assertEqual(stats["total_moves"], 0)
        self.assertIsNone(stats["last_played_at"])

    def test_reset_stats_specific_model(self):
        self.tracker.record_move("best.pt", 100.0)
        self.tracker.record_move("v2_enhanced.pt", 200.0)
        self.tracker.reset_stats("best.pt")

        stats_best = self.tracker.get_model_stats("best.pt")
        stats_v2 = self.tracker.get_model_stats("v2_enhanced.pt")
        self.assertEqual(stats_best["total_moves"], 0)
        self.assertEqual(stats_v2["total_moves"], 1)

    def test_reset_stats_all(self):
        self.tracker.record_move("best.pt", 100.0)
        self.tracker.record_move("v2_enhanced.pt", 200.0)
        self.tracker.reset_stats()

        stats_best = self.tracker.get_model_stats("best.pt")
        stats_v2 = self.tracker.get_model_stats("v2_enhanced.pt")
        self.assertEqual(stats_best["total_moves"], 0)
        self.assertEqual(stats_v2["total_moves"], 0)

    def test_normalize_key_from_path(self):
        result = self.tracker.record_move("/some/path/to/v4_master.pt", 50.0)
        stats = self.tracker.get_model_stats("v4_master.pt")
        self.assertEqual(stats["total_moves"], 1)

    def test_normalize_key_from_windows_path(self):
        result = self.tracker.record_move("C:\\models\\best.pt", 60.0)
        stats = self.tracker.get_model_stats("best.pt")
        self.assertEqual(stats["total_moves"], 1)

    def test_combined_report_structure(self):
        """Test that get_combined_report returns correct structure."""
        self.tracker.record_move("v4_master.pt", 120.0, nodes=5000, depth=7, nps=42000)

        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        if not os.path.exists(models_dir):
            self.skipTest("models/ directory not found")

        report = self.tracker.get_combined_report(models_dir=models_dir)
        self.assertIn("models", report)
        self.assertIn("summary", report)
        self.assertIsInstance(report["models"], list)
        self.assertGreater(len(report["models"]), 0)

        summary = report["summary"]
        self.assertIn("total_models_count", summary)
        self.assertIn("total_moves_played", summary)
        self.assertIn("global_avg_time_ms", summary)
        self.assertIn("fastest_model_name", summary)
        self.assertIn("best_loss_name", summary)

                               
        model = report["models"][0]
        self.assertIn("filename", model)
        self.assertIn("title", model)
        self.assertIn("params", model)
        self.assertIn("val_loss", model)
        self.assertIn("architecture", model)
        self.assertIn("total_moves", model)
        self.assertIn("avg_time_ms", model)
        self.assertIn("file_size_kb", model)

    def test_negative_elapsed_clamped(self):
        result = self.tracker.record_move("best.pt", -50.0)
        self.assertEqual(result["avg_time_ms"], 0.0)

    def test_last_played_at_set(self):
        result = self.tracker.record_move("best.pt", 100.0)
        self.assertIsNotNone(result["last_played_at"])
        self.assertIn("T", result["last_played_at"])


if __name__ == "__main__":
    unittest.main()
