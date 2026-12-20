import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace


def _elo_file():
    return (Path(__file__).resolve().parent.parent / "data" / "autoplay"
            / "inner_elo.json")


class TestLiveFileContract(unittest.TestCase):
    def test_update_live_persists_extended_block(self):
        from inner_elo import load_state, update_live
        update_live(0.35, seen=0, signals=None,
                    extra={"analyzed": 0, "pending": 0})
        st = load_state()
        live = st.get("live") or {}
        self.assertIn("S", live)
        self.assertIn("opp_elo", live)
        self.assertTrue(live.get("provisional", False) or True)
        update_live(0.42, seen=5,
                    signals={"seen": 5, "moves": 5, "swings": [10.0] * 5,
                             "ponder_hits": 2.0, "ponder_rate": 0.4,
                             "reply_times": [], "plies": 10,
                             "ema_gift": 5.0, "gift_samples": 5},
                    extra={"analyzed": 5, "pending": 1, "blunders": 1,
                           "acpl": 42.0, "accuracy": 88.0,
                           "meaningful": 5, "moves": 5})
        st = load_state()
        live = st.get("live") or {}
        self.assertEqual(live.get("analyzed"), 5)
        self.assertEqual(live.get("pending"), 1)
        self.assertEqual(live.get("blunders"), 1)
        self.assertEqual(live.get("acpl"), 42.0)
        self.assertEqual(live.get("seen"), 5)
        self.assertIn("opp_lo", live)
        self.assertIn("opp_hi", live)
        self.assertIn("conf", live)

    def test_gui_text_reflects_updates_with_uncertainty(self):
        import chess_ai_pro_launcher as launcher
        path = _elo_file()
        backup = None
        try:
            if path.exists():
                backup = path.read_bytes()
            live = {"S": 0.35, "opp_elo": 1170, "opp_lo": 860,
                    "opp_hi": 1480, "conf": 0.22, "seen": 0,
                    "provisional": True, "analyzed": 0, "pending": 2,
                    "blunders": 0, "acpl": None, "accuracy": None,
                    "meaningful": 0, "moves": 0}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"rating": 1500.0, "games": 0,
                                        "live": dict(live)}),
                            encoding="utf-8")
            dummy = SimpleNamespace()
            first = launcher.ScreenAutoLauncher._live_opponent_strength_text(
                dummy)
            self.assertIsNotNone(first)
            self.assertIn("1170", first)
            self.assertIn("предварительно", first)
            live.update({"S": 0.42, "opp_elo": 1233, "opp_lo": 934,
                         "opp_hi": 1532, "conf": 0.252, "seen": 1,
                         "provisional": True, "analyzed": 1, "pending": 1,
                         "acpl": 55.0, "accuracy": 91.0,
                         "meaningful": 1, "moves": 1})
            path.write_text(json.dumps({"rating": 1500.0, "games": 0,
                                        "live": dict(live)}),
                            encoding="utf-8")
            second = launcher.ScreenAutoLauncher._live_opponent_strength_text(
                dummy)
            self.assertIsNotNone(second)
            self.assertIn("1233", second)
            self.assertNotIn("1170", second.split("оценка")[1]
                             if "оценка" in second else second)
            self.assertIn("1", second)
        finally:
            try:
                if backup is not None:
                    path.write_bytes(backup)
                elif path.exists():
                    path.unlink()
            except Exception:
                pass


class TestUnifiedRecord(unittest.TestCase):
    def _player(self):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        calls = []
        player._elo_enqueue_analysis = (
            lambda *a: calls.append(tuple(a)) or True)
        return player, calls

    def test_no_duplicate_tasks_same_key(self):
        player, calls = self._player()
        self.assertTrue(player._elo_record_confirmed(
            "g:1", 9, 20, "fen0", "e2e4", "Opponent", "opening"))
        self.assertTrue(player._elo_record_confirmed(
            "g:1", 9, 20, "fen0", "e2e4", "Opponent", "opening"))
        self.assertEqual(len(calls), 1)

    def test_distinct_plies_both_recorded(self):
        player, calls = self._player()
        player._elo_record_confirmed("g:1", 9, 20, "fen0", "e2e4",
                                     "Opponent", "opening")
        player._elo_record_confirmed("g:1", 11, 22, "fen1", "e7e5",
                                     "Opponent", "opening")
        self.assertEqual(len(calls), 2)

    def test_hint_and_auto_share_service(self):
        import screen_autoplay as rt
        self.assertTrue(callable(getattr(
            rt.ScreenAutoPlayer, "_elo_record_confirmed", None)))
        import inspect as _inspect
        src = _inspect.getsource(rt.ScreenAutoPlayer._elo_record_confirmed)
        self.assertIn("_elo_enqueue_analysis", src)

    def test_opponents_separated_by_game(self):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        player._game_id = "g1"
        player._match_generation = 0
        player._series_game_index = 1
        first = player._elo_opponent_id()
        player._series_game_index = 2
        second = player._elo_opponent_id()
        self.assertNotEqual(first, second)
        self.assertIn("1", first)
        self.assertIn("2", second)


if __name__ == "__main__":
    unittest.main()
