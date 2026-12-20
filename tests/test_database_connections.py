import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from arena import matches
from engine.checkpoint_manager import JobManager


class TestDatabaseConnections(unittest.TestCase):
    def verify_transactions_and_close(self, connection_factory):
        with connection_factory() as connection:
            connection.execute("CREATE TABLE connection_probe(value INTEGER)")
            connection.execute("INSERT INTO connection_probe VALUES (1)")
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
        with self.assertRaisesRegex(RuntimeError, "transaction-aborted"):
            with connection_factory() as failed_connection:
                failed_connection.execute("INSERT INTO connection_probe VALUES (2)")
                raise RuntimeError("transaction-aborted")
        with self.assertRaises(sqlite3.ProgrammingError):
            failed_connection.execute("SELECT 1")
        with connection_factory() as connection:
            values = [row[0] for row in connection.execute("SELECT value FROM connection_probe")]
        self.assertEqual(values, [1])

    def test_match_connections_commit_rollback_and_close(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(matches, "MATCH_DIR", directory), patch.object(
                    matches, "DB_PATH", os.path.join(directory, "matches.sqlite")):
                self.verify_transactions_and_close(matches._conn)

    def test_job_connections_commit_rollback_and_close(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = JobManager(os.path.join(directory, "jobs.sqlite"))
            self.verify_transactions_and_close(manager._db)
