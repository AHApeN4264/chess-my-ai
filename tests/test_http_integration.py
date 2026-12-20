import threading
import time
import urllib.request
import json
import unittest
from http.server import HTTPServer
from tests.runtime_assets import require_checkpoints, require_stockfish
from unittest.mock import patch
import os
import chess
from gui.web_server import ChessRequestHandler, ChessGameState, find_free_port

class TestHttpIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = find_free_port(5055, 5100)
        cls.state = ChessGameState()
        ChessRequestHandler.game_state = cls.state
        cls.server = HTTPServer(("127.0.0.1", cls.port), ChessRequestHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.3)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=10.0)
        if cls.state.stockfish_engine is not None:
            cls.state.stockfish_engine.quit()

    def setUp(self):
        self.state.new_game()

    def test_get_index_html(self):
        url = f"http://127.0.0.1:{self.port}/"
        with urllib.request.urlopen(url, timeout=15) as response:
            self.assertEqual(response.status, 200)
            html = response.read().decode("utf-8")
            self.assertIn("Chess AI", html)
            self.assertIn("Матч: ИИ vs ИИ", html)

    def test_get_api_models(self):
        url = f"http://127.0.0.1:{self.port}/api/models"
        with urllib.request.urlopen(url, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertIn("models", data)
            self.assertGreater(len(data["models"]), 0)

    def test_get_api_state(self):
        url = f"http://127.0.0.1:{self.port}/api/state"
        with urllib.request.urlopen(url, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertEqual(data["turn"], "white")
            self.assertEqual(len(data["legal_moves"]), 20)
            self.assertIn("available_models", data)

    def test_post_api_move(self):
        url = f"http://127.0.0.1:{self.port}/api/move"
        req = urllib.request.Request(
            url,
            data=json.dumps({"move": "e2e4"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertEqual(data["state"]["turn"], "black")

    def test_post_api_ai_move(self):
        require_checkpoints("models/best.pt")
        url = f"http://127.0.0.1:{self.port}/api/ai_move"
        req = urllib.request.Request(
            url,
            data=json.dumps({"depth": 2, "movetime": 150, "model": "models/best.pt"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIsNotNone(data["move"])
            self.assertEqual(data["state"]["turn"], "black")

    def test_post_api_set_models(self):
        require_checkpoints("models/best.pt", "models/v2_enhanced.pt")
        url = f"http://127.0.0.1:{self.port}/api/set_models"
        req = urllib.request.Request(
            url,
            data=json.dumps({
                "white_model": "models/best.pt",
                "black_model": "models/v2_enhanced.pt"
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIn("best.pt", data["state"]["white_model"])
            self.assertIn("v2_enhanced.pt", data["state"]["black_model"])

    def test_post_api_hint(self):
        require_checkpoints("models/v2_enhanced.pt")
        url = f"http://127.0.0.1:{self.port}/api/hint"
        req = urllib.request.Request(
            url,
            data=json.dumps({"model": "models/v2_enhanced.pt", "depth": 2, "movetime": 150}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertTrue(data["success"])
            self.assertIsNotNone(data["move"])
            self.assertIsNotNone(data["san"])
            self.assertIn("v2_enhanced", data["model"])

    def test_stockfish_hint_and_move_without_nnue_checkpoint(self):
        executable = require_stockfish()
        model = "stockfish:bundled"
        with patch.dict(os.environ, {"CHESS_STOCKFISH_PATH": executable}):
            for endpoint in ("hint", "ai_move"):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.port}/api/{endpoint}",
                    data=json.dumps({"model": model, "depth": 2, "movetime": 150}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=15) as response:
                    result = json.load(response)
                self.assertTrue(result["success"])
                self.assertIn(chess.Move.from_uci(result["move"]), chess.Board().legal_moves)
        self.assertEqual(self.state.board.turn, chess.BLACK)

    def test_set_models_rejects_missing_checkpoint_without_changing_selection(self):
        before = self.state.to_dict()["white_model"]
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/set_models",
            data=json.dumps({"white_model": "models/absent-test-checkpoint.pt"}).encode(),
            headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(req, timeout=15)
        self.assertEqual(error.exception.code, 400)
        with error.exception as response:
            self.assertFalse(json.load(response)["success"])
        self.assertEqual(self.state.to_dict()["white_model"], before)

    def test_get_api_model_stats(self):
        url = f"http://127.0.0.1:{self.port}/api/model_stats"
        with urllib.request.urlopen(url, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertIn("models", data)
            self.assertIn("summary", data)
            self.assertGreater(len(data["models"]), 0)
            self.assertIn("total_models_count", data["summary"])

    def test_get_api_experience_stats(self):
        url = f"http://127.0.0.1:{self.port}/api/experience_stats"
        with urllib.request.urlopen(url, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertIn("total_positions", data)
            self.assertIn("proven_moves", data)
            self.assertIn("archived_games", data)

    def test_post_api_run_quick_selfplay(self):
        url = f"http://127.0.0.1:{self.port}/api/run_quick_selfplay"
        req = urllib.request.Request(
            url,
            data=json.dumps({"num_games": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertTrue(data["success"])


if __name__ == "__main__":
    unittest.main()
