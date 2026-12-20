import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from arena.model import ModelInfo
from arena.registry import ModelRegistry, get_registry
from arena.store import ArenaStore


class _RegistryModel:
    def __init__(self, model_id):
        self.model_id = model_id

    def get_info(self):
        return ModelInfo(id=self.model_id, name=self.model_id,
                         provider="local_nn", parameters=3_000_000)


class TestArenaIsolation(unittest.TestCase):
    def test_store_crud_uses_each_instance_path(self):
        with tempfile.TemporaryDirectory() as directory:
            first_path = os.path.join(directory, "first.sqlite3")
            second_path = os.path.join(directory, "second.sqlite3")
            accidental_global = os.path.join(directory, "global.sqlite3")
            with patch("arena.store.DB_PATH", accidental_global):
                first = ArenaStore(first_path)
                second = ArenaStore(second_path)
                first_match = first.record_match(
                    "first-a", "first-b", 1, 0, 0, 0, 0,
                    threshold=0.5, min_games=1)
                second_match = second.record_match(
                    "second-a", "second-b", 0, 1, 0, 0, 0,
                    threshold=0.5, min_games=1)
                first.record_game(
                    white_model="first-a", black_model="first-b",
                    initial_fen="startpos", moves_uci=["e2e4"],
                    result="WIN", match_id=first_match["match_id"])
                first.record_gui_game(
                    white_model="first-a", black_model="first-b",
                    moves_uci=["e2e4"], result="DRAW", num_moves=1)
                first.save_tournament("first-series", {"round": 1})
                first.record_tokens(provider="test", model="first",
                                    prompt_tokens=2, completion_tokens=3)
                first.record_measurement(model_id="first-a", overall=7.5)

                self.assertGreater(first.get_rating("first-a")["games"], 0)
                self.assertEqual(second.get_rating("first-a")["games"], 0)
                self.assertEqual(len(first.match_history()), 1)
                self.assertEqual(len(second.match_history()), 1)
                self.assertEqual(len(first.gui_history()), 1)
                self.assertEqual(first.load_tournament("first-series"),
                                 {"round": 1})
                self.assertEqual(len(first.list_tournaments()), 1)
                self.assertEqual(first.token_stats()["total"], 5)
                self.assertEqual(len(first.measurement_history()), 1)

                connection = sqlite3.connect(first_path)
                try:
                    connection.execute("DELETE FROM matches WHERE id=?",
                                       (first_match["match_id"],))
                    connection.commit()
                finally:
                    connection.close()
                self.assertEqual(first.match_history(), [])
                self.assertEqual(len(second.match_history()), 1)

            self.assertTrue(os.path.isfile(first_path))
            self.assertTrue(os.path.isfile(second_path))
            self.assertFalse(os.path.exists(accidental_global))

    def test_parallel_store_writes_stay_in_separate_databases(self):
        with tempfile.TemporaryDirectory() as directory:
            first = ArenaStore(os.path.join(directory, "first.sqlite3"))
            second = ArenaStore(os.path.join(directory, "second.sqlite3"))

            def write_series(store, prefix):
                for index in range(4):
                    store.record_match(
                        f"{prefix}-a", f"{prefix}-b", 1, 0, 0, 0, 0,
                        series_id=f"{prefix}-{index}", threshold=0.5,
                        min_games=1)

            with ThreadPoolExecutor(max_workers=2) as pool:
                left = pool.submit(write_series, first, "left")
                right = pool.submit(write_series, second, "right")
                left.result()
                right.result()

            self.assertEqual(len(first.match_history(20)), 4)
            self.assertEqual(len(second.match_history(20)), 4)
            self.assertEqual(first.get_rating("right-a")["games"], 0)
            self.assertEqual(second.get_rating("left-a")["games"], 0)

    def test_parallel_instances_write_to_the_same_temporary_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "shared", "arena.sqlite3")
            first = ArenaStore(path)
            second = ArenaStore(path)

            def write_series(store, prefix):
                for index in range(4):
                    store.record_match(
                        f"{prefix}-a", f"{prefix}-b", 1, 0, 0, 0, 0,
                        series_id=f"{prefix}-{index}", threshold=0.5,
                        min_games=1)

            with ThreadPoolExecutor(max_workers=2) as pool:
                left = pool.submit(write_series, first, "left")
                right = pool.submit(write_series, second, "right")
                left.result()
                right.result()

            self.assertEqual(len(first.match_history(20)), 8)
            self.assertEqual(len(second.match_history(20)), 8)

    def test_missing_parent_directory_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "missing", "nested", "arena.sqlite3")
            store = ArenaStore(path)
            store.record_match("a", "b", 1, 0, 0, 0, 0,
                               threshold=0.5, min_games=1)
            self.assertTrue(os.path.isfile(path))

    def test_corrupt_database_fails_without_rewriting_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "corrupt.sqlite3")
            original = b"corrupt-test-database-content"
            with open(path, "wb") as stream:
                stream.write(original)
            with self.assertRaises(sqlite3.DatabaseError):
                ArenaStore(path)
            with open(path, "rb") as stream:
                self.assertEqual(stream.read(), original)

    def test_locked_database_surfaces_operational_error_without_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "locked.sqlite3")
            store = ArenaStore(path)
            lock_connection = sqlite3.connect(path, timeout=0.1)
            lock_connection.execute("BEGIN IMMEDIATE")
            original_connect = sqlite3.connect

            def short_timeout_connect(database, **kwargs):
                kwargs["timeout"] = 0.05
                return original_connect(database, **kwargs)

            try:
                with patch("arena.store.sqlite3.connect",
                           side_effect=short_timeout_connect):
                    with self.assertRaises(sqlite3.OperationalError):
                        store.record_match(
                            "locked-a", "locked-b", 1, 0, 0, 0, 0,
                            threshold=0.5, min_games=1)
            finally:
                lock_connection.rollback()
                lock_connection.close()
            self.assertEqual(store.match_history(), [])

    def test_failed_transaction_rolls_back_and_closes(self):
        from arena.store import _conn

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "rollback.sqlite3")
            ArenaStore(path)
            with self.assertRaisesRegex(RuntimeError, "isolated-rollback"):
                with _conn(path) as connection:
                    connection.execute(
                        "INSERT INTO tokens(ts,provider,model) VALUES(1,'t','t')")
                    raise RuntimeError("isolated-rollback")
            connection = sqlite3.connect(path)
            try:
                self.assertEqual(connection.execute(
                    "SELECT COUNT(*) FROM tokens").fetchone()[0], 0)
            finally:
                connection.close()

    def test_registry_persistence_and_rating_store_are_injected(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog_path = os.path.join(directory, "registry.json")
            db_path = os.path.join(directory, "ratings.sqlite3")
            accidental_global = os.path.join(directory, "global.sqlite3")
            accidental_catalog = os.path.join(directory, "global-registry.json")
            accidental_models = os.path.join(directory, "global-models")
            accidental_hf = os.path.join(directory, "global-hf")
            with patch("arena.store.DB_PATH", accidental_global), \
                    patch("arena.registry.CATALOG_PATH", accidental_catalog), \
                    patch("arena.registry.MODELS_DIR", accidental_models), \
                    patch("arena.registry.HF_DIR", accidental_hf):
                store = ArenaStore(db_path)
                store.record_match("isolated-model", "opponent", 1, 0, 0,
                                   0, 0, threshold=0.5, min_games=1)
                registry = get_registry(catalog_path, store=store)
                registry.register(_RegistryModel("isolated-model"))
                self.assertEqual(registry.load_persisted()[0]["id"],
                                 "isolated-model")
                elo = registry._rating_key("elo")
                self.assertGreater(elo({"id": "isolated-model"}), 1500.0)
            self.assertTrue(os.path.isfile(catalog_path))
            self.assertFalse(os.path.exists(os.path.join(
                directory, "registry.json.tmp")))
            self.assertFalse(os.path.exists(accidental_global))
            self.assertFalse(os.path.exists(accidental_catalog))
            self.assertFalse(os.path.exists(accidental_models))
            self.assertFalse(os.path.exists(accidental_hf))

    def test_partial_registry_injection_requires_catalog_path(self):
        with tempfile.TemporaryDirectory() as directory:
            accidental_catalog = os.path.join(directory, "global.json")
            accidental_models = os.path.join(directory, "global-models")
            accidental_hf = os.path.join(directory, "global-hf")
            injected_store = object()
            with patch("arena.registry.CATALOG_PATH", accidental_catalog), \
                    patch("arena.registry.MODELS_DIR", accidental_models), \
                    patch("arena.registry.HF_DIR", accidental_hf):
                injected_options = (
                    {"store": injected_store},
                    {"models_dir": os.path.join(directory, "models")},
                    {"hf_dir": os.path.join(directory, "hf")},
                )
                for options in injected_options:
                    with self.subTest(options=tuple(options)):
                        with self.assertRaisesRegex(ValueError,
                                                    "catalog_path is required"):
                            get_registry(**options)
                        with self.assertRaisesRegex(ValueError,
                                                    "catalog_path is required"):
                            ModelRegistry(**options)
            self.assertFalse(os.path.exists(accidental_catalog))
            self.assertFalse(os.path.exists(accidental_models))
            self.assertFalse(os.path.exists(accidental_hf))

    def test_relative_store_and_registry_paths_stay_pinned_after_chdir(self):
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            first_dir = os.path.join(directory, "first")
            second_dir = os.path.join(directory, "second")
            os.makedirs(first_dir)
            os.makedirs(second_dir)
            first_db = os.path.join(first_dir, "arena", "arena.sqlite3")
            first_catalog = os.path.join(first_dir, "registry", "registry.json")
            try:
                os.chdir(first_dir)
                store = ArenaStore(os.path.join("arena", "arena.sqlite3"))
                registry = ModelRegistry(os.path.join(
                    "registry", "registry.json"))
                self.assertEqual(store.path, first_db)
                self.assertEqual(registry.catalog_path, first_catalog)
                self.assertTrue(os.path.isabs(registry.models_dir))
                self.assertTrue(os.path.isabs(registry.hf_dir))
                os.chdir(second_dir)
                store.record_match("relative-a", "relative-b", 1, 0, 0,
                                   0, 0, threshold=0.5, min_games=1)
                registry.register(_RegistryModel("relative-model"))
                self.assertTrue(os.path.isfile(first_db))
                self.assertTrue(os.path.isfile(first_catalog))
                self.assertFalse(os.path.exists(os.path.join(
                    second_dir, "arena", "arena.sqlite3")))
                self.assertFalse(os.path.exists(os.path.join(
                    second_dir, "registry", "registry.json")))
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
