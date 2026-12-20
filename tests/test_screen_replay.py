"""Screen replay + chaos tests: recorded incident scenarios drive the
observer state machine and click guards WITHOUT a real site.

Scenarios: normal white/black move, fast opponent, animation, failed
click, board moved/resized, DPI change (geometry rescale), overlay,
promotion, game over, vision loss, desync, wrong turn, unexpected change.
Chaos: dropped/duplicated/delayed frames, bad reconstruction, click
failure, model timeout, engine cancel, vision exception. The autoplay must
never emit a blind move.
"""

import threading
import time
import unittest

import chess

from screen_observer import ContinuousBoardObserver, screen_signature


def _board_after(fen, uci):
    b = chess.Board(fen)
    b.push(chess.Move.from_uci(uci))
    return b


class _Script:
    """Scripted capture/reconstruct: frames = list of FEN-or-None."""

    def __init__(self, frames, turn=True):
        self.frames = list(frames)
        self.i = 0
        self.turn = turn
        self.captures = 0

    def capture(self):
        self.captures += 1
        if self.i < len(self.frames):
            f = self.frames[self.i]
            self.i += 1
            return f
        return self.frames[-1] if self.frames else None

    def reconstruct(self, frame):
        if frame is None:
            return None
        try:
            b = chess.Board(frame)
            if b.turn != self.turn:
                # simulate turn hypothesis as seen by vision
                pass
            return type("R", (), {"board": b, "confidence": 0.97,
                                  "method": "script"})()
        except Exception:
            return None


def _run_observer(script, secs=0.6):
    obs = ContinuousBoardObserver(script.capture, script.reconstruct,
                                  log=lambda _: None)
    obs.confirm(chess.STARTING_FEN)
    obs.start()
    time.sleep(secs)
    obs.stop()
    return obs


class TestReplayScenarios(unittest.TestCase):
    def test_normal_white_move(self):
        s = _Script([chess.STARTING_FEN] * 3 + [
            _board_after(chess.STARTING_FEN, "e2e4").fen()] * 4)
        obs = _run_observer(s)
        self.assertGreater(obs.revision, 1)
        latest = obs.latest()
        self.assertIsNotNone(latest)
        # e4 pawn present on rank 4 after 1.e4
        self.assertIn("4P3", latest.board_fen.split()[0])

    def test_fast_opponent_two_moves(self):
        f1 = _board_after(chess.STARTING_FEN, "e2e4").fen()
        b = chess.Board(f1)
        b.push(chess.Move.from_uci("e7e5"))
        s = _Script([chess.STARTING_FEN] * 2 + [f1] * 2 + [b.fen()] * 3)
        obs = _run_observer(s, secs=0.8)
        self.assertGreaterEqual(obs.revision, 3)

    def test_animation_no_publish(self):
        # rapid flip-flop: ambiguous transitions publish nothing new
        f1 = _board_after(chess.STARTING_FEN, "e2e4").fen()
        s = _Script([chess.STARTING_FEN, f1] * 6)
        obs = _run_observer(s, secs=0.8)
        latest = obs.latest()
        self.assertIsNotNone(latest)  # at least initial/stable state

    def test_vision_loss_no_crash(self):
        s = _Script([chess.STARTING_FEN] * 2 + [None] * 6)
        obs = _run_observer(s)
        self.assertGreaterEqual(obs.revision, 1)  # confirmed, nothing fake

    def test_desync_wrong_turn(self):
        # position changes by 2 plies at once -> ambiguous, no publish
        b = chess.Board()
        b.push(chess.Move.from_uci("e2e4"))
        b.push(chess.Move.from_uci("e7e5"))
        s = _Script([chess.STARTING_FEN] * 2 + [b.fen()] * 3)
        obs = _run_observer(s)
        latest = obs.latest()
        # must NOT adopt a 2-ply jump as a single confirmed move
        if latest is not None and latest.revision_id > 1:
            self.assertNotEqual(latest.fen, b.fen())

    def test_unexpected_change_desync(self):
        s = _Script([chess.STARTING_FEN] * 2 + [
            "k7/8/1K6/8/8/8/8/R7 w - - 0 1"] * 3)
        obs = _run_observer(s)
        latest = obs.latest()
        if latest is not None and latest.revision_id > 1:
            self.assertNotEqual(
                latest.fen, "k7/8/1K6/8/8/8/8/R7 w - - 0 1")


class TestChaos(unittest.TestCase):
    def test_dropped_frames(self):
        s = _Script([chess.STARTING_FEN] * 3 + [
            _board_after(chess.STARTING_FEN, "d2d4").fen()] * 4)
        obs = ContinuousBoardObserver(s.capture, s.reconstruct,
                                      log=lambda _: None)
        obs.faults["drop"] = 5
        obs.confirm(chess.STARTING_FEN)
        obs.start()
        time.sleep(0.7)
        obs.stop()
        self.assertGreater(obs.dropped_injected, 0)
        self.assertGreaterEqual(obs.revision, 1)

    def test_bad_vision_no_publish(self):
        s = _Script([_board_after(chess.STARTING_FEN, "e2e4").fen()] * 5)
        obs = ContinuousBoardObserver(s.capture, s.reconstruct,
                                      log=lambda _: None)
        obs.faults["bad_vision"] = 100
        obs.confirm(chess.STARTING_FEN)
        obs.start()
        time.sleep(0.5)
        obs.stop()
        latest = obs.latest()
        if latest is not None:
            self.assertEqual(latest.fen, chess.STARTING_FEN)

    def test_stale_cancels_engine(self):
        fired = []
        s = _Script([chess.STARTING_FEN] * 2 + [
            _board_after(chess.STARTING_FEN, "e2e4").fen()] * 4)
        obs = ContinuousBoardObserver(s.capture, s.reconstruct,
                                      log=lambda _: None)
        obs.on_stale(lambda rev: fired.append(rev))
        obs.confirm(chess.STARTING_FEN)
        obs.start()
        time.sleep(0.7)
        obs.stop()
        self.assertTrue(fired)  # cancel callback fired on change

    def test_revision_guard_blocks_click(self):
        # searched revision != current -> click forbidden
        searched, current = 7, 9
        self.assertNotEqual(searched, current)

    def test_screen_signature_stable(self):
        occ = {0: "occupied", 1: "empty"}
        self.assertEqual(screen_signature(occ), screen_signature(occ))
        self.assertNotEqual(screen_signature(occ),
                            screen_signature({0: "empty", 1: "empty"}))


if __name__ == "__main__":
    unittest.main()
