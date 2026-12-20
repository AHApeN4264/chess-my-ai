"""Regression test for the reported autoplay bug:

    best move already selected + second THINK trigger + two vision
    failures + POSITION STABLE  ->  the move never executed, search ran twice.

Expected after the fix:
    search_count == 1, move_ready_count == 1, action_count == 1,
    duplicate_think_count == 0, vision failure does not cancel the search.

Plus: the same stable board x100 must not move the confirmed revision.
"""

import threading
import time
import unittest

import chess

from autoplay_coordinator import SearchCoordinator
from screen_observer import ContinuousBoardObserver


def _script_observer(fens, turn=True):
    state = {"i": 0}

    def cap():
        idx = min(state["i"], len(fens) - 1)
        state["i"] += 1
        return fens[idx]

    def rec(frame):
        if frame is None:
            return None
        try:
            b = chess.Board(frame)
        except Exception:
            return None
        return type("R", (), {"board": b, "confidence": 0.97,
                              "method": "script"})()

    obs = ContinuousBoardObserver(cap, rec, log=lambda _: None)
    obs.confirm(chess.STARTING_FEN)
    return obs


class TestLogScenario(unittest.TestCase):
    def test_vision_fail_during_think_no_duplicate(self):
        """MOVE_READY + 2nd THINK trigger + 2 vision fails + stable."""
        startpos = chess.STARTING_FEN
        after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        # frames: stable startpos (search runs), 2 vision fails, stable again
        obs = _script_observer([startpos] * 4 + [None, None]
                               + [startpos] * 4)
        coord = SearchCoordinator("game-repro", log=lambda _: None)
        obs.start()
        try:
            searches, readies, actions = [], [], []
            rev = obs.revision
            st, sid = coord.request(rev, "white")
            self.assertEqual(st, "run")
            coord.started(sid)
            searches.append(sid)
            time.sleep(0.35)  # THINK window incl. the 2 vision failures
            # second THINK trigger for the SAME revision (the old bug)
            st2, _ = coord.request(rev, "white")
            self.assertEqual(st2, "wait")
            ok = coord.finish(sid, {"move_uci": "e2e4"})
            self.assertTrue(ok)
            readies.append(sid)
            res, reason = coord.take_for_execute(rev, "white")
            self.assertEqual(reason, "ok")
            actions.append(res["action_id"])
            coord.executed_ok()
            # board did not change the whole time: revision must be rev
            for _ in range(30):
                if obs.frame_revision >= 8:
                    break
                time.sleep(0.05)
            self.assertEqual(obs.revision, rev)
        finally:
            obs.stop()
        c = coord.counters
        self.assertEqual(c["think_started"], 1)
        self.assertEqual(c["move_ready"], 1)
        self.assertEqual(c["executed"], 1)
        self.assertEqual(c["duplicate_think_refused"], 1)
        self.assertEqual(len(searches), 1)
        self.assertEqual(len(readies), 1)
        self.assertEqual(len(actions), 1)

    def test_stale_result_cannot_execute(self):
        coord = SearchCoordinator("game-stale", log=lambda _: None)
        st, sid = coord.request(10, "white")
        self.assertEqual(st, "run")
        coord.started(sid)
        self.assertTrue(coord.finish(sid, {"move_uci": "e2e4"}))
        # opponent moved meanwhile: revision advanced -> discard
        res, reason = coord.take_for_execute(11, "white")
        self.assertIsNone(res)
        self.assertEqual(reason, "no-move-ready")

    def test_same_board_100x_no_revision_change(self):
        obs = _script_observer([chess.STARTING_FEN] * 100)
        obs.start()
        try:
            for _ in range(240):
                if obs.frame_revision >= 100:
                    break
                time.sleep(0.05)
            self.assertGreaterEqual(obs.frame_revision, 100)
            # confirmed revision moved at most once (initial adopt is
            # silent); same FEN re-confirmations are no-ops.
            self.assertLessEqual(obs.revision, 1)
            r0 = obs.confirm(chess.STARTING_FEN)
            r1 = obs.confirm(chess.STARTING_FEN)
            self.assertEqual(r0, r1)
        finally:
            obs.stop()

    def test_thinking_to_thinking_is_state_error(self):
        coord = SearchCoordinator("game-sm", log=lambda _: None)
        st, sid = coord.request(5, "white")
        self.assertEqual(st, "run")
        coord.started(sid)
        # Simulate the legacy bug path: a *different* key requested while
        # THINKING without any confirmed position change.
        st2, _ = coord.request(6, "white")
        self.assertEqual(st2, "wait")
        self.assertEqual(coord.counters["state_errors"], 1)


if __name__ == "__main__":
    unittest.main()
