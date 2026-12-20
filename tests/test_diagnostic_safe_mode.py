import os
import unittest
from pathlib import Path

os.environ["CHESS_DIAGNOSTIC_SAFE_MODE"] = "1"

import numpy as np

from diagnostic_safe_mode import FakeInputAdapter, OfflineDiagnosticRunner
from screen_autoplay import ScreenAutoPlayer
from screen_vision import FEAT_LEN, PieceRecognizer


class DiagnosticSafeModeTests(unittest.TestCase):
    def test_clock_parser_supports_hours_without_changing_legacy_formats(self):
        self.assertEqual(ScreenAutoPlayer._parse_clock_text("1:02:03"), 3723.0)
        self.assertEqual(ScreenAutoPlayer._parse_clock_text("00:00:59"), 59.0)
        self.assertEqual(ScreenAutoPlayer._parse_clock_text("03.21.5"), 201.5)
        self.assertEqual(ScreenAutoPlayer._parse_clock_text("03:21:5"), 201.5)
        self.assertEqual(ScreenAutoPlayer._parse_clock_text("5.00"), 300.0)
        self.assertIsNone(ScreenAutoPlayer._parse_clock_text("1:62:03"))

    def test_same_capture_sequence_does_not_advance_piece_stability(self):
        recognizer = PieceRecognizer(confirm_frames=2)
        features = {square: np.zeros(FEAT_LEN, dtype=np.float32)
                    for square in range(64)}
        energies = {square: 1.0 for square in range(64)}
        reliability = {square: 1.0 for square in range(64)}
        first = recognizer.classify(
            features, energies, reliability, capture_seq=7)
        repeated = recognizer.classify(
            features, energies, reliability, capture_seq=7)
        next_frame = recognizer.classify(
            features, energies, reliability, capture_seq=8)
        self.assertEqual(first[0].stable_frames, 1)
        self.assertEqual(repeated[0].stable_frames, 1)
        self.assertEqual(next_frame[0].stable_frames, 2)

    def test_fake_input_is_a_recording_adapter(self):
        adapter = FakeInputAdapter()
        self.assertEqual(adapter.events, [])
        self.assertEqual(adapter.executed, set())

    def test_engine_selection_rejects_unapproved_backend(self):
        runner = OfflineDiagnosticRunner(Path(__file__).resolve().parent,
                                         lambda message: None)
        with self.assertRaisesRegex(ValueError,
                                    "diagnostic-engine-choice-invalid"):
            runner.run("mouse")


if __name__ == "__main__":
    unittest.main()
