"""Tests for the priority replay buffer and hard-example mining (engine.replay)."""
import os
import tempfile
import unittest

from engine.replay import (
    PriorityReplayBuffer, PositionRecord, MoveAnalysis,
    priority_from_evidence, classify_analysis, mine_analyses,
    dedupe_key, ERROR_KINDS, HIGH, LOW, MEDIUM,
)

START = 'rnbqkbnr/pp/8/8/8/8/PPPP/RNBQKBNR w - - 0 1'


class TestPriority(unittest.TestCase):
    def test_quiet_equals_low(self):
        self.assertAlmostEqual(priority_from_evidence(), LOW, places=3)

    def test_blunder_outranks_quiet(self):
        quiet = priority_from_evidence()
        blunder = priority_from_evidence(cp_loss=250,
                                         is_tactical_blunder=True)
        self.assertGreater(blunder, quiet * 5)

    def test_missed_mate_is_most_important(self):
        a = priority_from_evidence(is_missed_mate=True, cp_loss=900)
        b = priority_from_evidence(cp_loss=120)
        self.assertGreater(a, b)

    def test_priority_is_bounded(self):
        p = priority_from_evidence(cp_loss=100000, is_tactical_blunder=True,
                                   is_missed_mate=True, novelty=50.0,
                                   teacher_disagreement=1e6)
        self.assertLessEqual(p, 120.0)


class TestClassifier(unittest.TestCase):
    def test_good_move_no_error(self):
        a = MoveAnalysis(fen=START, played="e2e4", best="e2e4",
                         played_score_cp=30, best_score_cp=30)
        prio, tac, kinds = classify_analysis(a)
        self.assertLess(prio, MEDIUM)
        self.assertEqual(tac, "none")
        self.assertFalse(kinds)

    def test_blunder_detected(self):
        a = MoveAnalysis(fen=START, played="a2a3", best="e2e4",
                         played_score_cp=-250, best_score_cp=30)
        prio, tac, kinds = classify_analysis(a)
        self.assertGreater(prio, MEDIUM)
        self.assertTrue(kinds.get("tactical_blunder"))
        self.assertEqual(tac, "hanging_piece")

    def test_missed_mate_detected(self):
        a = MoveAnalysis(fen=START, played="h2h4", best="d1h5",
                         played_score_cp=0, best_score_cp=1_000_000)
        prio, tac, kinds = classify_analysis(a)
        self.assertTrue(kinds.get("missed_mate"))
        self.assertEqual(tac, "mate_in_1")

    def test_teacher_disagreement(self):
        a = MoveAnalysis(fen=START, played="e2e4", best="e2e4",
                         played_score_cp=20, best_score_cp=20,
                         teacher_score_cp=200, model_score_cp=20)
        prio, tac, kinds = classify_analysis(a)
        self.assertTrue(kinds.get("teacher_disagreement"))

    def test_mine_counters(self):
        good = MoveAnalysis(fen=START, played="e2e4", best="e2e4",
                            played_score_cp=20, best_score_cp=20)
        bad = MoveAnalysis(fen=START, played="a2a3", best="e2e4",
                           played_score_cp=-300, best_score_cp=20)
        out, counters = mine_analyses([good, bad])
        self.assertEqual(len(out), 1)
        self.assertEqual(counters["tactical_blunder"], 1)


class TestBuffer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "replay.jsonl")
        self.buf = PriorityReplayBuffer(self.path, seed=1)

    def tearDown(self):
        for f in os.listdir(self.tmp):
            os.remove(os.path.join(self.tmp, f))
        os.rmdir(self.tmp)

    def _rec(self, fen, prio, source="selfplay", phase="middlegame"):
        return PositionRecord(fen=fen, priority=prio, source=source,
                              game_phase=phase, target_move="e2e4")

    def test_add_and_persist_roundtrip(self):
        self.buf.add(self._rec(START, HIGH))
        self.assertEqual(len(self.buf._records), 1)
        buf2 = PriorityReplayBuffer(self.path, seed=1)
        self.assertEqual(len(buf2._records), 1)
        self.assertEqual(buf2._records[0].fen, START)
        self.assertAlmostEqual(buf2._records[0].priority, HIGH)

    def test_sample_prefers_high_priority(self):
        # 50 DISTINCT low-priority positions (same fen would be dedupe-capped)
        for i in range(50):
            fen = "8/8/8/8/8/8/4P3/4K3 w - %d 1" % i
            self.buf.add(self._rec(fen, LOW))
        hard_fen = '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'
        self.buf.add(self._rec(hard_fen, HIGH * 6))
        picks = self.buf.sample(500)
        hard = sum(1 for p in picks if p.fen == hard_fen)
        # 1 record of 51, but must appear far more often than 1/51
        self.assertGreater(hard, 500 * 0.05)

    def test_dedupe_caps_repeats(self):
        for i in range(100):
            self.buf.add(self._rec(START, HIGH))
        w = self.buf._effective_weights()
        # the 100th copy must weigh far less than the 1st
        self.assertGreater(w[0], w[-1] * 3)

    def test_boost_raises_repeated_errors(self):
        r = self._rec(START, LOW)
        self.buf.add(r)
        n = self.buf.boost([r.key()], factor=3.0)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(self.buf._records[0].priority, LOW * 3)

    def test_stats_counts_categories(self):
        self.buf.add(self._rec(START, HIGH, source="tactical_mistake",
                               phase="opening"))
        self.buf.add(self._rec('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1', LOW,
                               source="selfplay", phase="endgame"))
        s = self.buf.stats()
        self.assertEqual(s["records"], 2)
        self.assertEqual(s["by_source"]["tactical_mistake"], 1)
        self.assertEqual(s["by_phase"]["endgame"], 1)

    def test_invalid_rows_do_not_crash(self):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("{not json}\n")
        self.buf.add(self._rec(START, HIGH))
        buf2 = PriorityReplayBuffer(self.path)
        self.assertEqual(len(buf2._records), 1)
        self.assertEqual(buf2.invalid_rows, 1)

    def test_sample_where_subset(self):
        self.buf.add(self._rec(START, HIGH, source="tactical_mistake"))
        self.buf.add(self._rec('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1', HIGH))
        only_tac = self.buf.sample_where(
            lambda r: r.source == "tactical_mistake", 10)
        self.assertEqual(len(only_tac), 1)
        self.assertEqual(only_tac[0].source, "tactical_mistake")

    def test_dedupe_key_stable_across_counters(self):
        a = '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'
        b = '4k3/8/8/8/8/8/4P3/4K3 w - - 5 42'
        self.assertEqual(dedupe_key(a), dedupe_key(b))


if __name__ == "__main__":
    unittest.main()
