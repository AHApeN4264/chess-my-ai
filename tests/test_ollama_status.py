import io
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from arena.adapters.ollama_adapter import OllamaAdapter


class TestOllamaStatus(unittest.TestCase):
    def setUp(self):
        OllamaAdapter._daemon_cache.clear()
        self.addCleanup(OllamaAdapter._daemon_cache.clear)

    def test_unavailable_daemon_has_bounded_shared_probe(self):
        with patch("arena.adapters.ollama_adapter._open_status_response",
                   side_effect=socket.timeout) as request:
            for name in ("model-a", "model-b", "model-c"):
                model = OllamaAdapter(name)
                self.assertFalse(model.daemon_reachable())
                self.assertEqual(model.list_installed(), [])
            request.assert_called_once_with("http://127.0.0.1:11434/api/tags", timeout=1.0)

    def test_installed_models_are_shared_without_loading_client(self):
        response = io.BytesIO(b'{"models":[{"name":"model-a:latest"},{"model":"model-b"}]}')
        with patch("arena.adapters.ollama_adapter._open_status_response",
                   return_value=response) as request:
            first = OllamaAdapter("model-a")
            second = OllamaAdapter("model-b")
            self.assertTrue(first.is_installed())
            self.assertTrue(second.is_installed())
            self.assertIsNone(first._client)
            self.assertEqual(request.call_count, 1)

    def test_trickling_response_cannot_extend_total_deadline(self):
        stop = threading.Event()

        class SlowStatusHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'{"models":[]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    for byte in body:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        if stop.wait(0.2):
                            break
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), SlowStatusHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = OllamaAdapter("model-a", host=f"http://127.0.0.1:{server.server_port}")
            started = time.monotonic()
            self.assertFalse(model.daemon_reachable())
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertEqual(model.list_installed(), [])
        finally:
            stop.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_status_probe_does_not_follow_redirects(self):
        requests = []

        class RedirectStatusHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_response(302)
                self.send_header("Location", "/redirected")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectStatusHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = OllamaAdapter("model-a", host=f"http://127.0.0.1:{server.server_port}")
            self.assertFalse(model.daemon_reachable())
            self.assertEqual(requests, ["/api/tags"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
