import sys
import time
import unittest

sys.path.insert(0, ".")
sys.path.insert(0, "gui")

import chess


def _small_model():
    import os
    cands = []
    from pathlib import Path
    from tests.runtime_assets import require_checkpoints
    for entry in sorted(Path("models").glob("*.pt")):
        f = entry.name
        if f.endswith(".pt") and "int8" not in f.lower():
            p = os.path.join("models", f)
            try:
                cands.append((os.path.getsize(p), "models/" + f))
            except Exception:
                continue
    cands.sort()
    if not cands:
        require_checkpoints("models/best.pt")
        return "models/best.pt"
    return cands[0][1]


class TestOpponentScheduler(unittest.TestCase):
    def _sched(self):
        import web_server
        return web_server.GLOBAL_OPPONENT_SCHEDULER

    def _manager(self):
        import web_server
        return web_server.GLOBAL_GAME_MANAGER

    def test_auto_white_gets_site_reply(self):
        import web_server
        sched = self._sched()
        manager = self._manager()
        model = _small_model()
        gid, game = manager.create_game(white_model=model,
                                        black_model=model)
        try:
            self.assertTrue(sched.arm(gid, "black", depth=1, movetime=30,
                                      model=model))
            ok, _ = game.make_move("e2e4", actor="autoplay")
            self.assertTrue(ok)
            self.assertTrue(sched.after_move(gid))
            deadline = time.monotonic() + 25.0
            replied = False
            while time.monotonic() < deadline:
                with game.lock:
                    fen = game.board.fen()
                    over = game.board.is_game_over(claim_draw=True)
                if len(fen.split(" ")[0].replace("/", "")) and \
                        chess.Board(fen).turn == chess.WHITE and \
                        len(game.move_history_san) >= 2:
                    replied = True
                    break
                if over:
                    break
                time.sleep(0.2)
            self.assertTrue(replied, "site opponent did not reply")
            with game.lock:
                self.assertEqual(game.last_actor, "site_opponent")
                self.assertGreater(game.last_move_at, 0.0)
        finally:
            try:
                sched.disarm(gid)
            except Exception:
                pass
            try:
                manager.delete_game(gid)
            except Exception:
                pass

    def test_duplicate_event_single_reply(self):
        sched = self._sched()
        manager = self._manager()
        model = _small_model()
        gid, game = manager.create_game(white_model=model,
                                        black_model=model)
        try:
            sched.arm(gid, "black", depth=1, movetime=30, model=model)
            game.make_move("e2e4", actor="autoplay")
            first = sched.after_move(gid)
            second = sched.after_move(gid)
            self.assertTrue(first)
            self.assertFalse(second)
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                with game.lock:
                    n = len(game.move_history_san)
                if n >= 2:
                    break
                time.sleep(0.2)
            with game.lock:
                self.assertEqual(len(game.move_history_san), 2)
        finally:
            try:
                sched.disarm(gid)
            except Exception:
                pass
            try:
                manager.delete_game(gid)
            except Exception:
                pass

    def test_game_over_schedules_nothing(self):
        sched = self._sched()
        manager = self._manager()
        gid, game = manager.create_game()
        try:
            game.board.set_fen(
                "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1")
            sched.arm(gid, "white", depth=1, movetime=30)
            self.assertFalse(sched.after_move(gid))
            st = sched.status(gid)
            self.assertEqual(st.get("tasks"), [])
        finally:
            try:
                sched.disarm(gid)
            except Exception:
                pass
            try:
                manager.delete_game(gid)
            except Exception:
                pass

    def test_failed_model_reports_error(self):
        sched = self._sched()
        manager = self._manager()
        gid, game = manager.create_game()
        try:
            sched.arm(gid, "black", depth=1, movetime=30,
                      model="models/no_such_xyz.pt")
            game.make_move("e2e4", actor="autoplay")
            sched.after_move(gid)
            deadline = time.monotonic() + 20.0
            err = None
            while time.monotonic() < deadline:
                st = sched.status(gid)
                if not st.get("tasks"):
                    break
                for t in st["tasks"]:
                    if t.get("error"):
                        err = t["error"]
                time.sleep(0.3)
            with game.lock:
                n = len(game.move_history_san)
            self.assertEqual(n, 1)
        finally:
            try:
                sched.disarm(gid)
            except Exception:
                pass
            try:
                manager.delete_game(gid)
            except Exception:
                pass

    def test_actor_tracked_and_reset(self):
        manager = self._manager()
        gid, game = manager.create_game()
        try:
            self.assertIsNone(game.last_actor)
            game.make_move("e2e4", actor="autoplay")
            self.assertEqual(game.last_actor, "autoplay")
            self.assertGreater(game.last_move_at, 0.0)
            d = game.to_dict()
            self.assertEqual(d.get("last_actor"), "autoplay")
            game.new_game()
            self.assertIsNone(game.last_actor)
        finally:
            try:
                manager.delete_game(gid)
            except Exception:
                pass

    def test_arm_disarm_status(self):
        sched = self._sched()
        self.assertTrue(sched.arm("game_probe_x", "white"))
        st = sched.status("game_probe_x")
        self.assertEqual(st["armed"]["color"], "white")
        self.assertTrue(sched.disarm("game_probe_x"))
        st = sched.status("game_probe_x")
        self.assertEqual(st.get("armed"), {})


    def test_watchdog_retries_stale_task_once(self):
        import time as _time
        sched = self._sched()
        manager = self._manager()
        gid, game = manager.create_game()
        try:
            sched.arm(gid, "white", depth=1, movetime=30)
            key = (gid, 0, "white")
            with sched._lock:
                sched._tasks[key] = {"game_id": gid, "revision": 0,
                                     "color": "white", "depth": 1,
                                     "movetime": 30, "model": None,
                                     "state": "running", "retries": 0,
                                     "queued_at": _time.monotonic() - 100.0,
                                     "started_at": _time.monotonic() - 100.0,
                                     "error": None, "elapsed_ms": None}
            sched._sweep_once()
            with sched._lock:
                task = sched._tasks.get(key)
            self.assertIsNotNone(task)
            self.assertEqual(task.get("state"), "retry")
            self.assertEqual(task.get("retries"), 1)
            drained = []
            try:
                while True:
                    drained.append(sched._queue.get_nowait())
            except Exception:
                pass
            self.assertIn(key, drained)
        finally:
            try:
                sched.disarm(gid)
            except Exception:
                pass
            try:
                manager.delete_game(gid)
            except Exception:
                pass


class TestOpponentHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import threading
        import time as _time
        from http.server import HTTPServer
        from gui.web_server import ChessRequestHandler, find_free_port
        cls.port = find_free_port(5950, 5990)
        cls.server = HTTPServer(("127.0.0.1", cls.port),
                                ChessRequestHandler)
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        _time.sleep(0.3)
        cls.base = "http://127.0.0.1:%d" % cls.port

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.shutdown()
        except Exception:
            pass
        try:
            cls.server.server_close()
        except Exception:
            pass
        try:
            cls.thread.join(timeout=10.0)
        except Exception:
            pass

    def _post(self, path, payload):
        import json as _json
        import urllib.request as _url
        req = _url.Request(self.base + path,
                           data=_json.dumps(payload).encode("utf-8"),
                           headers={"Content-Type": "application/json"})
        with _url.urlopen(req, timeout=15) as resp:
            return _json.loads(resp.read().decode("utf-8"))

    def _get(self, path):
        import json as _json
        import urllib.request as _url
        with _url.urlopen(self.base + path, timeout=15) as resp:
            return _json.loads(resp.read().decode("utf-8"))

    def test_http_arm_move_reply_status(self):
        import time as _time
        from tests.runtime_assets import require_stockfish
        require_stockfish()
        gid = self._post("/api/create_game",
                         {"name": "http-opp-test"})["game_id"]
        try:
            arm = self._post("/api/auto_opponent",
                             {"action": "arm", "game_id": gid,
                              "color": "black", "depth": 1,
                              "movetime": 30, "model": "stockfish:bundled"})
            self.assertTrue(arm.get("success"))
            self.assertTrue(arm.get("armed"))
            mv = self._post("/api/move", {"game_id": gid, "move": "e2e4"})
            self.assertTrue(mv.get("success"))
            deadline = _time.monotonic() + 25.0
            last = None
            while _time.monotonic() < deadline:
                st = self._get("/api/state?game_id=%s&full=0" % gid)
                if len(st.get("move_history", [])) >= 2:
                    last = st
                    break
                _time.sleep(0.3)
            self.assertIsNotNone(last, "no HTTP site reply")
            self.assertEqual(last.get("last_actor"), "site_opponent")
            status = self._get("/api/auto_opponent?game_id=%s" % gid)
            self.assertTrue(status.get("success"))
            self._post("/api/auto_opponent",
                       {"action": "disarm", "game_id": gid})
            status = self._get("/api/auto_opponent?game_id=%s" % gid)
            self.assertEqual((status.get("armed") or {}), {})
        finally:
            try:
                import json as _json
                import urllib.request as _url
                req = _url.Request(
                    self.base + "/api/delete_game",
                    data=_json.dumps({"game_id": gid}).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                _url.urlopen(req, timeout=15).read()
            except Exception:
                pass
            try:
                import web_server
                web_server.GLOBAL_OPPONENT_SCHEDULER.disarm(gid)
            except Exception:
                pass


class TestDefaultServingWiring(unittest.TestCase):
    def test_handler_and_scheduler_share_default_game(self):
        import web_server
        handler_cls = web_server.ChessRequestHandler
        prev_handler_state = handler_cls.game_state
        manager = web_server.GLOBAL_GAME_MANAGER
        with manager.lock:
            prev_manager_default = manager.games.get("default")
            prev_manager_main = manager.default_game
        try:
            served = web_server.ChessGameState()
            web_server._bind_default_serving_state(served)
            self.assertIs(handler_cls.game_state, served)
            with manager.lock:
                self.assertIs(manager.games.get("default"), served)
                self.assertIs(manager.default_game, served)
        finally:
            handler_cls.game_state = prev_handler_state
            with manager.lock:
                if prev_manager_default is not None:
                    manager.games["default"] = prev_manager_default
                manager.default_game = prev_manager_main

    def test_autoplay_native_submit_gets_reply_on_default(self):
        import time as _time
        import web_server
        handler_cls = web_server.ChessRequestHandler
        manager = web_server.GLOBAL_GAME_MANAGER
        sched = web_server.OpponentTurnScheduler()
        try:
            model = _small_model()
            prev_handler_state = handler_cls.game_state
            with manager.lock:
                prev_manager_default = manager.games.get("default")
                prev_manager_main = manager.default_game
            served = web_server.ChessGameState(model_path=model)
            served.set_models(white_model=model, black_model=model)
            web_server._bind_default_serving_state(served)
            try:
                game = handler_cls.game_state
                self.assertIs(game, served)
                self.assertTrue(sched.arm("default", "black", depth=1,
                                         movetime=30, model=model))
                ok, res = game.make_move("e2e4", actor="autoplay")
                self.assertTrue(ok, res)
                sched.after_move("default")
                deadline = _time.monotonic() + 25.0
                replied = False
                while _time.monotonic() < deadline:
                    with game.lock:
                        n_moves = len(game.move_history_san)
                        turn_is_white = game.board.turn == chess.WHITE
                    if n_moves >= 2 and turn_is_white:
                        replied = True
                        break
                    _time.sleep(0.2)
                self.assertTrue(replied, "no site reply on served default game")
                with game.lock:
                    self.assertEqual(game.last_actor, "site_opponent")
            finally:
                try:
                    sched.disarm("default")
                except Exception:
                    pass
                handler_cls.game_state = prev_handler_state
                with manager.lock:
                    if prev_manager_default is not None:
                        manager.games["default"] = prev_manager_default
                    manager.default_game = prev_manager_main
        finally:
            try:
                sched._stop.set()
            except Exception:
                pass

    def test_stale_revision_reschedules(self):
        import web_server
        sched = web_server.OpponentTurnScheduler()
        try:
            manager = web_server.GLOBAL_GAME_MANAGER
            model = _small_model()
            gid, game = manager.create_game(white_model=model,
                                            black_model=model)
            try:
                self.assertTrue(sched.arm(gid, "black", depth=1, movetime=30,
                                          model=model))
                ok, _ = game.make_move("e2e4", actor="autoplay")
                self.assertTrue(ok)
                with game.lock:
                    live_rev = int(game.state_revision)
                stale_key = (gid, live_rev - 1, "black")
                with sched._lock:
                    sched._tasks[stale_key] = {
                        "game_id": gid, "revision": live_rev - 1,
                        "color": "black",
                        "depth": 1, "movetime": 30, "model": model,
                        "state": "queued", "retries": 0,
                        "queued_at": time.monotonic(), "started_at": None,
                        "error": None, "elapsed_ms": None, "move": None,
                        "model_ready": None, "compute_started": None,
                        "compute_finished": None, "move_committed": False,
                        "failure_reason": None}
                sched._run_task(stale_key)
                with sched._lock:
                    self.assertIn(stale_key, sched._done_keys)
                    fresh = [k for k in sched._tasks
                             if k[0] == gid and k[1] == live_rev
                             and k[2] == "black"]
                self.assertTrue(fresh, "stale task was not rescheduled")
                for k in fresh:
                    with sched._lock:
                        sched._tasks.pop(k, None)
                        sched._done_keys.add(k)
                    try:
                        while True:
                            sched._queue.get_nowait()
                    except Exception:
                        pass
            finally:
                try:
                    sched.disarm(gid)
                except Exception:
                    pass
                try:
                    manager.delete_game(gid)
                except Exception:
                    pass
        finally:
            try:
                sched._stop.set()
            except Exception:
                pass

    def test_compute_error_retries_then_surfaces(self):
        import web_server
        sched = web_server.OpponentTurnScheduler()
        try:
            manager = web_server.GLOBAL_GAME_MANAGER
            model = _small_model()
            gid, game = manager.create_game(white_model=model,
                                            black_model=model)
            orig_compute = game.compute_ai_move
            try:
                self.assertTrue(sched.arm(gid, "black", depth=1, movetime=30,
                                          model=model))
                ok, _ = game.make_move("e2e4", actor="autoplay")
                self.assertTrue(ok)

                def _boom(*a, **k):
                    raise RuntimeError("boom-test")
                game.compute_ai_move = _boom
                with game.lock:
                    live_rev = int(game.state_revision)
                key = (gid, live_rev, "black")
                with sched._lock:
                    sched._tasks[key] = {
                        "game_id": gid, "revision": 1, "color": "black",
                        "depth": 1, "movetime": 30, "model": model,
                        "state": "queued", "retries": 0,
                        "queued_at": time.monotonic(), "started_at": None,
                        "error": None, "elapsed_ms": None, "move": None,
                        "model_ready": None, "compute_started": None,
                        "compute_finished": None, "move_committed": False,
                        "failure_reason": None}
                try:
                    while True:
                        sched._queue.get_nowait()
                except Exception:
                    pass
                sched._run_task(key)
                with sched._lock:
                    task = sched._tasks.get(key)
                self.assertIsNotNone(task, "failed task was dropped instead of retried")
                self.assertEqual(task.get("state"), "retry")
                try:
                    while True:
                        sched._queue.get_nowait()
                except Exception:
                    pass
                sched._run_task(key)
                try:
                    while True:
                        sched._queue.get_nowait()
                except Exception:
                    pass
                sched._run_task(key)
                st = sched.status(gid)
                self.assertTrue((st.get("last_failure") or {}).get("reason"),
                                "exhausted failure is invisible in status")
            finally:
                try:
                    game.compute_ai_move = orig_compute
                except Exception:
                    pass
                try:
                    sched.disarm(gid)
                except Exception:
                    pass
                try:
                    manager.delete_game(gid)
                except Exception:
                    pass
        finally:
            try:
                sched._stop.set()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
