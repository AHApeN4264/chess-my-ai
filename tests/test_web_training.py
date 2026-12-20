"""Tests: web training safety (§88-96) + job control protocol.

No torch, no running jobs: validate_request guards (V14 frozen, no
duplicates, sane ranges) and the train_scale progress/control file
helpers.
"""
import json
import os
import tempfile
import unittest

from training import web_training as WT


class TestWebTrainingGuards(unittest.TestCase):
    def test_v14_frozen(self):
        r = WT.validate_request(".", 14, "NORMAL", set())
        self.assertFalse(r["ok"])
        self.assertIn("frozen", r["error"].lower())

    def test_unknown_generation(self):
        r = WT.validate_request(".", 99, "NORMAL", set())
        self.assertFalse(r["ok"])

    def test_duplicate_running_blocked(self):
        r = WT.validate_request(".", 15, "NORMAL", {15})
        self.assertFalse(r["ok"])
        self.assertIn("already", r["error"].lower())

    def test_bad_preset(self):
        r = WT.validate_request(".", 15, "ULTRA", set())
        self.assertFalse(r["ok"])

    def test_lr_range(self):
        r = WT.validate_request(".", 15, "NORMAL", set(), lr=99.0)
        self.assertFalse(r["ok"])
        r = WT.validate_request(".", 15, "NORMAL", set(), lr=1e-5)
        # may still fail on missing corpus in tmp cwd; lr itself is fine
        if not r["ok"]:
            self.assertNotIn("lr", r["error"].lower())

    def test_valid_request_repo(self):
        with tempfile.TemporaryDirectory() as base:
            corpus_dir = os.path.join(base, "data", "factory")
            os.makedirs(corpus_dir)
            corpus = os.path.join(corpus_dir, "combined-v1.jsonl")
            with open(corpus, "w", encoding="utf-8") as stream:
                stream.write("{}\n")
            r = WT.validate_request(base, 15, "QUICK", set())
            self.assertTrue(r["ok"], r.get("error"))
            spec = r["spec"]
            self.assertEqual(spec["epochs"], 1)
            self.assertTrue(spec["dataset"].endswith(".jsonl"))
            self.assertTrue(os.path.isfile(spec["dataset"]))
            self.assertIn("candidates", spec["out"])
            self.assertIsNone(spec["parent"])

    def test_presets_epochs(self):
        self.assertEqual(WT.PRESETS["QUICK"]["epochs"], 1)
        self.assertEqual(WT.PRESETS["MAX"]["epochs"], 12)

    def test_parent_never_from_candidates(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = WT.pick_parent(base, 15)
        if p:
            self.assertNotIn("candidates", p)


class TestJobControlProtocol(unittest.TestCase):
    def test_control_defaults_missing(self):
        from training import train_scale as TS
        self.assertEqual(TS.read_job_control("no-such-job-xyz"),
                         {"pause": False, "stop": False})
        self.assertEqual(TS.read_job_control(None),
                         {"pause": False, "stop": False})

    def test_progress_roundtrip(self):
        from training import train_scale as TS
        orig = TS.MODELS_DIR
        tmp = tempfile.mkdtemp()
        try:
            TS.MODELS_DIR = os.path.join(tmp, "models")
            TS.write_job_progress("t1", {"status": "RUNNING", "epoch": 2})
            pp = TS._progress_path("t1")
            self.assertTrue(os.path.isfile(pp))
            with open(pp, encoding="utf-8") as f:
                d = json.load(f)
            self.assertEqual(d["status"], "RUNNING")
            self.assertEqual(d["epoch"], 2)
            with open(TS._control_path("t1") + ".tmp", "w",
                      encoding="utf-8") as f:
                json.dump({"pause": True}, f)
            os.replace(TS._control_path("t1") + ".tmp",
                       TS._control_path("t1"))
            self.assertTrue(TS.read_job_control("t1")["pause"])
        finally:
            TS.MODELS_DIR = orig
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
