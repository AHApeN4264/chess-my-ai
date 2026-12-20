"""Checkpoint / resume guarantees (audit requirement C).

Verify that a job created with the same logical config is found again, that
its progress is restored, and that a durable checkpoint round-trips.
Uses a unique operation name so it never touches real pipeline jobs.
"""
import os
import unittest

from engine.checkpoint_manager import (JobManager, CheckpointManager,
                                       atomic_write_json,
                                       load_json_with_backup)


class TestJobResume(unittest.TestCase):
    def setUp(self):
        self.jm = JobManager()
        self.op = "unittest_resume"
        self.cfg = {"marker": "test_resume_guarantee", "positions": 100}

    def tearDown(self):
        job = self.jm.find_matching_job(self.op, self.cfg)
        if job:
            self.jm.delete_job(job["job_id"])

    def test_same_config_same_job(self):
        a = self.jm.create_job(self.op, self.cfg, target=100)
        b = self.jm.create_job(self.op, self.cfg, target=100)
        self.assertEqual(a["job_id"], b["job_id"])
        self.assertEqual(a["config_hash"], b["config_hash"])

    def test_progress_and_checkpoint_roundtrip(self):
        job = self.jm.create_job(self.op, self.cfg, target=100)
        self.jm.update_job_status(job["job_id"], "RUNNING", completed=40)
        self.jm.save_checkpoint(job["job_id"], "progress",
                                {"completed": 40, "rng_state": [1, [2], 3]})
        found = self.jm.find_matching_job(self.op, self.cfg)
        self.assertIsNotNone(found)
        self.assertEqual(found["completed"], 40)
        cp = self.jm.get_last_checkpoint(job["job_id"], "progress")
        self.assertEqual(cp["checkpoint_data"]["completed"], 40)
        self.assertEqual(cp["checkpoint_data"]["rng_state"], [1, [2], 3])

    def test_different_config_different_job(self):
        a = self.jm.create_job(self.op, self.cfg, target=100)
        cfg2 = dict(self.cfg, positions=200)
        b = self.jm.create_job(self.op, cfg2, target=100)
        self.assertNotEqual(a["job_id"], b["job_id"])
        self.jm.delete_job(b["job_id"])


class TestAtomicCheckpointIO(unittest.TestCase):
    def test_backup_restores_on_corruption(self):
        import tempfile
        d = tempfile.mkdtemp()
        path = os.path.join(d, "cp.json")
        atomic_write_json(path, {"gen": 1, "ok": True})
        # write a second good value so a .bak is created
        atomic_write_json(path, {"gen": 2, "ok": True})
        # corrupt the main file
        with open(path, "w", encoding="utf-8") as f:
            f.write("{ this is not json")
        data = load_json_with_backup(path)
        self.assertIn(data["gen"], (1, 2))     # restored a valid copy
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))
        os.rmdir(d)

    def test_no_file_uses_default(self):
        data = load_json_with_backup("definitely_missing_file.json",
                                     default={"x": 1})
        self.assertEqual(data, {"x": 1})


if __name__ == "__main__":
    unittest.main()
