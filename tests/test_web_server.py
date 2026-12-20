import threading
import unittest
import chess
from gui.web_server import ChessGameState, search_budget_for_depth


class TestSearchBudget(unittest.TestCase):
    def test_budget_grows_smoothly_and_caps_at_twelve_seconds(self):
        self.assertEqual(search_budget_for_depth(10, 2500), 2500)
        self.assertEqual(search_budget_for_depth(20, 2500), 6373)
        self.assertEqual(search_budget_for_depth(50, 2500), 7500)

class TestWebGameState(unittest.TestCase):
    def setUp(self):
        self.game = ChessGameState()

    def test_initial_state(self):
        state = self.game.to_dict()
        self.assertEqual(state["turn"], "white")
        self.assertFalse(state["is_game_over"])
        self.assertEqual(len(state["legal_moves"]), 20)
        self.assertEqual(state["captured"]["white"], [])
        self.assertEqual(state["captured"]["black"], [])

    def test_make_move_legal(self):
        ok, res = self.game.make_move("e2e4")
        self.assertTrue(ok)
        state = self.game.to_dict()
        self.assertEqual(state["turn"], "black")
        self.assertIn("e4", state["move_history"])
        self.assertEqual(state["last_move"], "e2e4")

    def test_position_change_cancels_active_analysis(self):
        cancel_event = threading.Event()
        self.game._active_analysis_event = cancel_event
        self.game._active_analysis_revision = self.game.state_revision
        ok, _ = self.game.make_move("e2e4")
        self.assertTrue(ok)
        self.assertTrue(cancel_event.is_set())

    def test_make_move_illegal(self):
        ok, res = self.game.make_move("e2e5")
        self.assertFalse(ok)

    def test_ai_move(self):
        self.game.make_move("e2e4")
        best_move, score, stats, pv_str, is_cap, model_name, think_time_ms = self.game.compute_ai_move(depth=2, movetime=200)
        self.assertIsNotNone(best_move)
        self.assertIsNotNone(model_name)
        state = self.game.to_dict()
        self.assertEqual(state["turn"], "white")
        self.assertEqual(len(state["move_history"]), 2)

    def test_undo_move(self):
        self.game.make_move("e2e4")
        self.game.make_move("e7e5")
        self.assertEqual(len(self.game.to_dict()["move_history"]), 2)
        self.game.undo_move(plies=2)
        self.assertEqual(len(self.game.to_dict()["move_history"]), 0)
        self.assertEqual(self.game.to_dict()["turn"], "white")

    def test_checkmate_winner_white(self):
                        
        self.game.new_game("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
        state = self.game.to_dict()
        self.assertTrue(state["is_game_over"])
        self.assertTrue(state["is_checkmate"])
        self.assertEqual(state["winner"], "white")
        self.assertEqual(state["winner_title"], "Победили Белые")
        self.assertIn("Мат!", state["termination"])

    def test_checkmate_winner_black(self):
                     
        self.game.new_game("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        state = self.game.to_dict()
        self.assertTrue(state["is_game_over"])
        self.assertTrue(state["is_checkmate"])
        self.assertEqual(state["winner"], "black")
        self.assertEqual(state["winner_title"], "Победили Чёрные")
        self.assertIn("Мат!", state["termination"])

    def test_stalemate_draw(self):
                            
        self.game.new_game("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        state = self.game.to_dict()
        self.assertTrue(state["is_game_over"])
        self.assertTrue(state["is_stalemate"])
        self.assertEqual(state["winner"], "draw")
        self.assertEqual(state["winner_title"], "Ничья")
        self.assertIn("Пат", state["termination"])

    def test_v4_master_evaluator(self):
        import os
        from engine.fast_evaluate import FastNNUEEvaluator
        v4_path = os.path.join("models", "v4_master.pt")
        if os.path.exists(v4_path):
            ev = FastNNUEEvaluator(v4_path, device="cpu")
            b_start = chess.Board()
            score_start = ev.evaluate(b_start)
                                                           
            self.assertTrue(-100 <= score_start <= 100)
                                                                                    
            b_fools = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3")
            score_fools = ev.evaluate(b_fools)
            self.assertLess(score_fools, -50)


class TestGameManager(unittest.TestCase):
    def setUp(self):
        from gui.web_server import GameManager
        self.mgr = GameManager()

    def test_create_multiple_games(self):
                             
        games = self.mgr.list_games()
        self.assertEqual(len(games), 1)
        self.assertEqual(games[0]["id"], "default")

                         
        gids = []
        for i in range(10):
            gid, g = self.mgr.create_game(name=f"Tournament #{i+1}")
            gids.append(gid)
            self.assertEqual(g.name, f"Tournament #{i+1}")

        games = self.mgr.list_games()
        self.assertEqual(len(games), 11)

                                                     
        g1 = self.mgr.get_game(gids[0])
        g2 = self.mgr.get_game(gids[1])
        g1.make_move("e2e4")
        g2.make_move("d2d4")

        self.assertEqual(g1.move_history_san, ["e4"])
        self.assertEqual(g2.move_history_san, ["d4"])

                       
        deleted = self.mgr.delete_game(gids[0])
        self.assertTrue(deleted)
        self.assertEqual(len(self.mgr.list_games()), 10)

                                    
        cannot_del = self.mgr.delete_game("default")
        self.assertFalse(cannot_del)

    def test_server_multi_game_endpoints(self):
        import urllib.request, json, threading, time
        from http.server import HTTPServer
        from gui.web_server import ChessRequestHandler, find_free_port

        port = find_free_port(5600)
        server = HTTPServer(('127.0.0.1', port), ChessRequestHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        time.sleep(0.2)

        url = f'http://127.0.0.1:{port}'
        try:
                              
            req = urllib.request.Request(
                f'{url}/api/create_game',
                data=json.dumps({'name': 'Тестовый бой'}).encode(),
                headers={'Content-Type': 'application/json'}
            )
            r = urllib.request.urlopen(req, timeout=15)
            d = json.loads(r.read().decode())
            self.assertTrue(d['success'])
            gid = d['game_id']

                                       
            req_m = urllib.request.Request(
                f'{url}/api/move',
                data=json.dumps({'game_id': gid, 'move': 'e2e4'}).encode(),
                headers={'Content-Type': 'application/json'}
            )
            rm = urllib.request.urlopen(req_m, timeout=15)
            dm = json.loads(rm.read().decode())
            self.assertTrue(dm['success'])
            self.assertIn('e4', dm['state']['move_history'])

                                                    
            r_def = urllib.request.urlopen(f'{url}/api/state?game_id=default', timeout=15)
            d_def = json.loads(r_def.read().decode())
            self.assertNotIn('e4', d_def['move_history'])

                                        
            req_del = urllib.request.Request(
                f'{url}/api/delete_game',
                data=json.dumps({'game_id': gid}).encode(),
                headers={'Content-Type': 'application/json'}
            )
            rd = urllib.request.urlopen(req_del, timeout=15)
            dd = json.loads(rd.read().decode())
            self.assertTrue(dd['success'])
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
