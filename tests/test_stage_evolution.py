"""Stage evolution tests: token exact/estimated split, improvement index,
idempotent backfill, latency p50/p95/p99, match replay payloads,
autoplay status snapshot. All read-only except isolated temp DBs."""

import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestTokenLedger(unittest.TestCase):
    def test_exact_estimated_split(self):
        from arena.store import ArenaStore
        with tempfile.TemporaryDirectory() as directory:
            s = ArenaStore(os.path.join(directory, "arena.sqlite3"))
            s.record_tokens(provider="test", model="exact", prompt_tokens=2,
                            completion_tokens=3, estimated=False)
            s.record_tokens(provider="test", model="estimated",
                            prompt_tokens=4, completion_tokens=1,
                            estimated=True,
                            estimation_method="test-fixture")
            d = s.token_dashboard()
            self.assertIn("all_time", d)
            at = d["all_time"]
            for k in ("prompt", "completion", "total", "events", "exact",
                      "estimated", "coverage_since"):
                self.assertIn(k, at, k)
            self.assertEqual(at["exact"] + at["estimated"], at["total"])
            self.assertLessEqual(d["session"]["total"], at["total"])
            self.assertIn("session_since", d)

    def test_chess_compute_not_tokens(self):
        # NN positions/nodes are NOT LLM tokens: the ledger records only
        # provider LLM calls; local NNUE usage must stay N/A.
        from arena import tokens as _t
        self.assertTrue(_t.LOCAL_NA.get("na"))
        from arena.store import ArenaStore
        with tempfile.TemporaryDirectory() as directory:
            store = ArenaStore(os.path.join(directory, "arena.sqlite3"))
            r = _t.record_llm_usage(
                provider="ollama", model="t", prompt_text="hi",
                completion_text="there", operation="stage-test",
                store=store)
            self.assertIn("ok", r)


class TestImprovementIndex(unittest.TestCase):
    def _card(self, ver, subs, state="PARTIALLY_RATED", conf="MEDIUM",
              elo=None):
        samples = {k: 10 for k in subs}
        return {"version": ver, "rating": {
            "state": state, "confidence": conf, "overall": 5.0,
            "sub_scores": dict(subs), "samples": samples,
            "weights": {}, "elo": elo, "note": ""}}

    def test_insufficient_data(self):
        from arena.model_lab import improvement_index, compare
        a = self._card("10.2", {"speed": 3.0})
        b = self._card("10.3", {"speed": 4.0})
        ii = improvement_index(a, b)
        self.assertEqual(ii["status"], "INSUFFICIENT DATA")
        self.assertIsNone(ii["value_pct"])
        c = compare(a, b)
        self.assertEqual(c["data_status"], "INSUFFICIENT DATA")

    def test_rated_index_and_pp_deltas(self):
        from arena.model_lab import improvement_index, compare
        subs_a = {"strength": 5.0, "tactics_mate": 4.0, "conversion": 3.0,
                  "endgames": 4.0, "speed": 3.0}
        subs_b = {"strength": 6.0, "tactics_mate": 4.4, "conversion": 3.0,
                  "endgames": 4.0, "speed": 3.3}
        a = self._card("10.2", subs_a)
        b = self._card("10.3", subs_b)
        ii = improvement_index(a, b)
        self.assertEqual(ii["status"], "RATED")
        self.assertEqual(ii["version"], "V1")
        self.assertGreater(ii["value_pct"], 0)
        c = compare(a, b)
        by_cat = {d["category"]: d for d in c["deltas"]}
        # percentage points, not "X% stronger"
        self.assertEqual(by_cat["strength"]["delta_pp"], 1.0)
        self.assertEqual(by_cat["strength"]["delta_rel"], 20.0)
        self.assertEqual(by_cat["conversion"]["delta_pp"], 0.0)
        self.assertIn("head_to_head", c)

    def test_head_to_head_raw_wins(self):
        from arena.model_lab import compare
        a = self._card("10.2", {"strength": 5.0, "speed": 1.0,
                                "stability": 9.0, "conversion": 2.0},
                       elo={"estimate": 100.0, "ci_95": [80, 120],
                            "games": 200, "wld": [90, 70, 40]})
        b = self._card("10.3", {"strength": 6.0, "speed": 2.0,
                                "stability": 9.5, "conversion": 2.5},
                       elo={"estimate": 130.0, "ci_95": [110, 150],
                            "games": 200, "wld": [110, 60, 30]})
        h = compare(a, b)["head_to_head"]
        self.assertEqual(h["a_wld"], [90, 70, 40])
        self.assertEqual(h["b_wld"], [110, 60, 30])
        self.assertEqual(h["elo_delta"], 30.0)


class TestMatchStore(unittest.TestCase):
    def test_latency_stats_shape(self):
        from arena.matches import latency_stats
        st = latency_stats()
        self.assertIn("n", st)
        if st["n"]:
            self.assertLessEqual(st["p50_ms"], st["p95_ms"])
            self.assertLessEqual(st["p95_ms"], st["p99_ms"])
        else:
            self.assertEqual(st["status"], "INSUFFICIENT DATA")

    def test_write_replay_latency_temp_db(self):
        import arena.matches as _m
        tmp = tempfile.mkdtemp()
        old = _m.DB_PATH
        _m.DB_PATH = os.path.join(tmp, "t.sqlite")
        try:
            mid = _m.begin_match(source="stage-test",
                                 white={"model": "t"}, black={"model": "o"})
            _m.record_moves_bulk(mid, ["e2e4", "e7e5", "g1f3"], "")
            for i, ms in enumerate((100.0, 200.0, 300.0), start=1):
                _m.record_ply(mid, i, think_ms=ms)
            pgn = _m.finish_match(mid, result="*")
            self.assertIn("e4", pgn)
            got = _m.get_match(mid)
            self.assertEqual(len(got["plies"]), 3)
            st = _m.latency_stats(mid)
            self.assertEqual((st["p50_ms"], st["p95_ms"], st["p99_ms"]),
                             (200.0, 300.0, 300.0))
            gr = _m.eval_graph(mid)
            self.assertEqual(len(gr["points"]), 3)
            lst = _m.list_matches(source="stage-test", limit=10)
            self.assertTrue(any(r["match_id"] == mid for r in lst))
        finally:
            _m.DB_PATH = old

    def test_backfill_idempotent_keys(self):
        from tools.backfill_matches import _already_imported
        keys = _already_imported()
        arena_keys = [k for k in keys if k[0] == "arena"]
        # the earlier arena import registered real keys: re-run must skip
        self.assertGreater(len(arena_keys), 1000)


class TestPgnFromCustomFen(unittest.TestCase):
    def test_midgame_export_not_empty(self):
        # Arena games often start mid-game: export must replay from the
        # recorded initial FEN, not from the standard startpos.
        import chess as _ch
        import arena.matches as _m
        tmp = tempfile.mkdtemp()
        old = _m.DB_PATH
        _m.DB_PATH = os.path.join(tmp, "t.sqlite")
        try:
            mid = _m.begin_match(source="stage-test",
                                 white={"model": "t"}, black={"model": "o"})
            b = _ch.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/"
                          "RNBQKB1R w KQkq - 0 1")
            sans = []
            for u in ("f3d4", "f6d5", "e4d5"):
                m = _ch.Move.from_uci(u)
                if m not in b.legal_moves:
                    break
                sans.append(b.san(m))
                fb = b.fen()
                b.push(m)
                _m.record_ply(mid, len(sans), uci=u, san=sans[-1],
                              fen_before=fb, fen_after=b.fen(),
                              side="white" if len(sans) % 2 == 1
                              else "black",
                              move_number=(len(sans) + 1) // 2)
            pgn = _m.finish_match(mid, result="*")
            self.assertTrue(sans)
            for s in sans:
                self.assertIn(s, pgn)
        finally:
            _m.DB_PATH = old


class TestAutoplayStatus(unittest.TestCase):
    def test_status_snapshot_schema(self):
        import chess
        import json as _j
        from screen_autoplay import ScreenAutoPlayer, ScreenState
        tmp = tempfile.mkdtemp()
        ns = types.SimpleNamespace(
            _status_last=0.0,
            _status_path=types.SimpleNamespace(
                parent=types.SimpleNamespace(
                    mkdir=lambda *a, **k: None)),
            _observer=None, _searched_revision=142,
            _game_id="game-17", model_path="m", side="white",
            _engine_tag=lambda: "v10.3",
            reasoning_profile="BALANCED", state=ScreenState.THINK,
            board=chess.Board(), move_count=3, _last_move_uci="b1c3",
            _last_analysis={"depth": 8, "nodes": 100, "nps": 50},
            latency={"think_ms": 900.0},
            metrics={"capture_ms": 1.0, "captures": 5, "vision_ms": 2.0,
                     "visions": 4, "capture_fps": 60.0},
            _vision_fail_streak=0)
        # capture the payload instead of touching disk
        seen = {}
        real_write = None

        class _FakePath:
            def __init__(self):
                self.parent = self

            def mkdir(self, *a, **k):
                pass

            def with_suffix(self, _):
                return self

            def write_text(self, txt, encoding=None):
                seen.update(_j.loads(txt))

            def replace(self, _):
                pass

        ns._status_path = _FakePath()
        ScreenAutoPlayer._publish_status(ns, force=True)
        for k in ("game", "state", "health", "revision", "turn",
                  "move_count", "last_move", "search", "latency"):
            self.assertIn(k, seen, k)
        self.assertEqual(seen["game"], "game-17")
        self.assertEqual(seen["revision"], 142)
        self.assertEqual(seen["health"], "HEALTHY")


class TestVersionsSnapshot(unittest.TestCase):
    def test_snapshot_has_all_subsystems(self):
        from engine.versions import snapshot
        s = snapshot()
        for k in ("engine_version", "search_version", "reasoning_version",
                  "council_version", "autoplay_version", "vision_version",
                  "benchmark_suite_version", "match_format_version",
                  "model_lab_version"):
            self.assertIn(k, s, k)


if __name__ == "__main__":
    unittest.main()
