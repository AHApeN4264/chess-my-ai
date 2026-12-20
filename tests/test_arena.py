"""Tests for the arena benchmark layer (no substitution, honest stats).

These tests use a couple of tiny fake ChessModel adapters so they run fast and
do not depend on torch/Ollama/HF being present. They lock in the core rules:

  * a model that cannot produce a legal move makes the game ERROR/INVALID —
    NOT a win for the opponent, and never a substituted move;
  * win rate is wins / valid_games (valid = W+L+D);
  * the 90% threshold is never claimed on too few games;
  * Elo is fed only from valid games.
"""

import os
import sys
import tempfile
import unittest

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arena.model import ChessModel, ModelInfo, ModelStatus, IllegalMoveError
from arena.benchmark import MatchRunner, MatchConfig
from arena.store import ArenaStore, RESULT_WIN, RESULT_LOSS, RESULT_DRAW, \
    RESULT_ERROR, RESULT_INVALID


class ScriptedModel(ChessModel):
    """A model that plays a scripted sequence of moves, or fails if told to."""

    provider = "test"

    def __init__(self, name, move_fn=None, fail=False):
        super().__init__(model_id=f"test:{name}", name=name)
        self.move_fn = move_fn
        self.fail = fail

    def load(self):
        self.ready = True
        self.status = ModelStatus.LOADED.value

    def unload(self):
        self.ready = False

    def predict_move(self, board):
        if self.fail:
            raise IllegalMoveError("scripted failure", stage="test")
        if self.move_fn is not None:
            mv = self.move_fn(board)
            if mv is None:
                raise IllegalMoveError("no move", stage="test")
            return mv
        return next(iter(board.legal_moves))

    def health_check(self, positions=None):
        return {"ready": True}

    def get_info(self):
        return ModelInfo(id=self.model_id, name=self.name,
                         provider=self.provider)


def _first_legal(board):
    return next(iter(board.legal_moves))


def _isolated_registry(directory):
    from arena.registry import ModelRegistry
    reg = ModelRegistry(os.path.join(directory, "registry.json"))
    reg._discover_local_nn = lambda: None
    reg._discover_ollama = lambda: None
    reg._discover_stockfish = lambda: None
    return reg


class TestNoSubstitution(unittest.TestCase):
    def test_failing_model_marks_game_error_not_loss(self):
        a = ScriptedModel("good", move_fn=_first_legal)
        b = ScriptedModel("bad", fail=True)
        a.load(); b.load()
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            cfg = MatchConfig(games=2, max_plies=20, min_games=1)
            r = MatchRunner(a, b, cfg, store=store)
            r.run()
        # both games should be ERROR; no wins/losses recorded
        self.assertEqual(r.errors, 2)
        self.assertEqual(r.wins, 0)
        self.assertEqual(r.losses, 0)
        self.assertEqual(r.invalid, 0)

    def test_error_game_not_counted_as_win(self):
        a = ScriptedModel("good", move_fn=_first_legal)
        b = ScriptedModel("bad", fail=True)
        a.load(); b.load()
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            cfg = MatchConfig(games=2, max_plies=20, min_games=1)
            r = MatchRunner(a, b, cfg, store=store)
            out = r.run()
            summary = out["summary"]
        # valid games == 0 (all errored) -> win rate must be 0, passed False
        self.assertEqual(summary["valid_games"], 0)
        self.assertEqual(summary["win_rate"], 0.0)
        self.assertFalse(summary["passed"])
        # an error is recorded, not a win/loss
        self.assertEqual(summary["elo"], 0.0)


class TestWinRateFormula(unittest.TestCase):
    def test_win_rate_is_wins_over_valid(self):
        # A always checkmates quickly; B plays innocently.
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            # Use an empty-ish position where one side wins by 1 move: use a
            # start position and let A grab the king side... simpler: both play
            # legal random-ish moves but we assert the FORMULA, not strength.
            a = ScriptedModel("A", move_fn=_first_legal)
            b = ScriptedModel("B", move_fn=_first_legal)
            a.load(); b.load()
            cfg = MatchConfig(games=4, max_plies=10, min_games=2)
            r = MatchRunner(a, b, cfg, store=store)
            out = r.run()
            s = out["summary"]
            valid = r.wins + r.losses + r.draws
            self.assertEqual(s["valid_games"], valid)
            if valid:
                self.assertAlmostEqual(s["win_rate"],
                                       round(r.wins / valid, 4), places=4)


class TestThreshold(unittest.TestCase):
    def test_threshold_requires_min_games(self):
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            r = store.record_match("a", "b", wins=2, losses=0, draws=0,
                                   invalid=0, errors=0, threshold=0.90,
                                   min_games=100)
            self.assertFalse(r["passed"])   # only 2 games

    def test_threshold_passes_at_90_over_min_games(self):
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            r = store.record_match("a", "b", wins=93, losses=4, draws=3,
                                   invalid=0, errors=0, threshold=0.90,
                                   min_games=100)
            self.assertTrue(r["passed"])
            self.assertGreaterEqual(r["win_rate"], 0.90)

    def test_invalid_and_errors_are_not_wins(self):
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            r = store.record_match("a", "b", wins=90, losses=5, draws=5,
                                   invalid=500, errors=500, threshold=0.90,
                                   min_games=100)
            # 500 invalid + 500 errors must NOT inflate the win rate
            self.assertEqual(r["valid_games"], 100)
            self.assertAlmostEqual(r["win_rate"], 0.90, places=4)


class TestElo(unittest.TestCase):
    def test_elo_updates_only_on_valid_games(self):
        with tempfile.TemporaryDirectory() as d:
            store = ArenaStore(os.path.join(d, "t.sqlite3"))
            store.record_match("strong", "weak", wins=10, losses=0, draws=0,
                               invalid=0, errors=0)
            strong = store.get_rating("strong")
            weak = store.get_rating("weak")
            self.assertGreater(strong["elo"], 1500.0)
            self.assertLess(weak["elo"], 1500.0)
            # an all-invalid match must not move Elo at all
            before = strong["elo"]
            store.record_match("strong", "weak", wins=0, losses=0, draws=0,
                               invalid=20, errors=20)
            after = store.get_rating("strong")["elo"]
            self.assertEqual(before, after)


class TestPositionSuite(unittest.TestCase):
    def test_suite_has_at_least_100_valid_positions(self):
        from arena.health import build_position_suite
        suite = build_position_suite(100)
        self.assertGreaterEqual(len(suite), 100)
        cats = {}
        for item in suite:
            chess.Board(item["fen"])          # must not raise
            cats[item["category"]] = cats.get(item["category"], 0) + 1
        for cat in ("opening", "tactical", "middlegame", "king_attack",
                    "endgame", "forced_mate"):
            self.assertIn(cat, cats)


class TestModelInfo(unittest.TestCase):
    def test_local_nn_reports_real_metadata(self):
        # Only run if a checkpoint exists.
        from config import MODELS_DIR
        import glob
        pt = sorted(glob.glob(os.path.join(MODELS_DIR, "*.pt")))
        if not pt:
            self.skipTest("no .pt checkpoints available")
        from arena.adapters.local_nn import LocalNNAdapter
        a = LocalNNAdapter(pt[0])
        info = a.get_info()
        self.assertEqual(info.provider, "local_nn")
        self.assertTrue(info.sha256 and len(info.sha256) == 64)
        self.assertIsNotNone(info.parameters)


if __name__ == "__main__":
    unittest.main()



class TestHuggingFaceManager(unittest.TestCase):
    def test_dependency_report_lists_each_dependency(self):
        from arena.deps import check_dependencies
        rep = check_dependencies()
        labels = [d["label"] for d in rep["dependencies"]]
        for want in ("huggingface_hub", "transformers", "safetensors", "torch"):
            self.assertIn(want, labels)
        # every row must say individually whether it imports
        for row in rep["dependencies"]:
            self.assertIn("import_ok", row)
            self.assertIn("error", row)

    def test_verify_model_dir_rejects_empty(self):
        import tempfile
        from arena.hf_manager import verify_model_dir
        with tempfile.TemporaryDirectory() as d:
            ok, reason = verify_model_dir(d)
            self.assertFalse(ok)
            self.assertIn("config", reason)
            # a config without weights is still not a model
            with open(os.path.join(d, "config.json"), "w") as f:
                f.write("{}")
            ok, reason = verify_model_dir(d)
            self.assertFalse(ok)
            self.assertIn("weight", reason)
            # a zero-byte weight is not a model either
            with open(os.path.join(d, "model.safetensors"), "w") as f:
                f.write("")
            ok, reason = verify_model_dir(d)
            self.assertFalse(ok)
            self.assertIn("empty", reason)
            # real content -> ok
            with open(os.path.join(d, "model.safetensors"), "w") as f:
                f.write("x" * 10)
            ok, reason = verify_model_dir(d)
            self.assertTrue(ok)

    def test_manager_downloaded_requires_project_dir_not_cache(self):
        from arena.hf_manager import HuggingFaceModelManager
        mgr = HuggingFaceModelManager("definitely/not-a-real-repo-xyz")
        self.assertFalse(mgr.downloaded())
        self.assertFalse(mgr.check_model_exists())

    def test_catalog_sorted_small_to_large(self):
        with tempfile.TemporaryDirectory() as d:
            reg = _isolated_registry(d)
            reg.discover()
            models = reg.filtered_models(sort_by="params")
            params = []
            for m in models:
                p = reg._params_value(m)
                params.append(p if p is not None else float("inf"))
            self.assertEqual(params, sorted(params))
            known = [p for p in params if p != float("inf")]
            self.assertTrue(any(p < 5e7 for p in known))
            self.assertTrue(any(p > 5e8 for p in known))

    def test_provider_filter(self):
        with tempfile.TemporaryDirectory() as d:
            reg = _isolated_registry(d)
            reg.discover()
            for prov in ("local_nn", "ollama", "huggingface"):
                for m in reg.filtered_models(provider=prov):
                    self.assertEqual(m["provider"], prov)

    def test_size_filter(self):
        with tempfile.TemporaryDirectory() as d:
            reg = _isolated_registry(d)
            reg.discover()
            for m in reg.filtered_models(size_range="<50M"):
                p = reg._params_value(m)
                self.assertIsNotNone(p)
                self.assertLess(p, 5e7)

    def test_register_adds_to_catalog(self):
        from arena.adapters.ollama_adapter import OllamaAdapter
        with tempfile.TemporaryDirectory() as d:
            reg = _isolated_registry(d)
            reg.discover()
            a = OllamaAdapter("test:tag", display_name="TestTag")
            reg.register(a)
            ids = [m["id"] for m in reg.list_models()]
            self.assertIn("ollama:test:tag", ids)
            reg.unregister("ollama:test:tag")


if __name__ == "__main__":
    unittest.main()
