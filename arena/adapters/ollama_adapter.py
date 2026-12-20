"""Adapter for local Ollama LLMs (Qwen and others).

Design constraints from the task (§8, §9, §10, §11, §35):

  * Talk to the REAL local Ollama HTTP API (default http://localhost:11434).
  * Do NOT download a model that is already installed; only pull on request.
  * Do NOT inject chess strategy/knowledge into the prompt. The model must
    play on its own knowledge. We pass ONLY the minimally necessary position
    state (FEN + whose move + the legal move list, so the answer can be
    validated) and let Qwen decide. No "you are a grandmaster", no
    "look for checkmate", no tactical hints.
  * If the model answers with an illegal/unparseable move, that is a FAILURE
    for the game — never a silent substitution with another engine's move.

The tournament only ever sees :class:`chess.Move` or an exception.
"""

from __future__ import annotations

import json
import os
import re
import time
import threading
import urllib.error
import urllib.request

import chess

from arena.model import (
    ChessModel,
    ModelInfo,
    ModelStatus,
    IllegalMoveError,
    InferenceError,
    ModelUnavailableError,
)


def _host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


class _StatusRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _open_status_response(url, timeout):
    return urllib.request.build_opener(_StatusRedirectHandler()).open(url, timeout=timeout)


# A deliberately MINIMAL instruction. It only tells the model the output
# format and where the position is; it gives NO chess advice.
FORMAT_INSTRUCTION = (
    "The current chess position is given below as a FEN string and a list of "
    "legal moves in UCI notation. Choose one move for the side to move. "
    "Reply with ONLY a JSON object of the form "
    '{"move_uci": "<one of the legal UCI moves>"} and nothing else.'
)


class OllamaAdapter(ChessModel):
    provider = "ollama"
    category = "OLLAMA"
    _daemon_cache = {}
    _daemon_cache_lock = threading.Lock()

    def __init__(self, model_name: str, display_name: str = None,
                 host: str = None, **kwargs):
        # model_name is the exact Ollama tag, e.g. "qwen2.5:1.5b"
        super().__init__(
            model_id=f"ollama:{model_name}",
            name=display_name or model_name,
        )
        self.ollama_model = model_name
        self.host = (host or _host()).rstrip("/")
        self._client = None
        self.last_inference_ms = 0.0
        self.health = {}
        self._listed_info = {}

    # ---- Ollama-specific helpers ------------------------------------------

    def _lazy_client(self):
        if self._client is not None:
            return self._client
        try:
            import ollama
        except ImportError as exc:
            raise ModelUnavailableError(
                "the `ollama` python package is not installed "
                "(pip install ollama)", stage="ollama_import") from exc
        self._client = ollama.Client(host=self.host)
        return self._client

    def _daemon_snapshot(self):
        with self._daemon_cache_lock:
            cached = self._daemon_cache.get(self.host)
            if cached is not None and time.monotonic() - cached[0] < 5.0:
                return cached[1], list(cached[2])
            names = []
            reachable = False
            try:
                deadline = time.monotonic() + 1.0
                with _open_status_response(self.host + "/api/tags", timeout=1.0) as response:
                    chunks = []
                    total_bytes = 0
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Ollama status deadline exceeded")
                        raw_socket = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                        if raw_socket is not None:
                            raw_socket.settimeout(remaining)
                        chunk = response.read1(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > 1048576:
                            raise ValueError("Ollama status response too large")
                        chunks.append(chunk)
                    payload = json.loads(b"".join(chunks))
                models = payload.get("models", [])
                if not isinstance(models, list):
                    raise ValueError("invalid Ollama model list")
                for model in models:
                    name = model.get("model") or model.get("name")
                    if name:
                        names.append(str(name))
                reachable = True
            except urllib.error.HTTPError as exc:
                exc.close()
                names = []
            except Exception:
                names = []
            self._daemon_cache[self.host] = (time.monotonic(), reachable, tuple(names))
            return reachable, list(names)

    def daemon_reachable(self) -> bool:
        return self._daemon_snapshot()[0]

    def list_installed(self) -> list:
        return self._daemon_snapshot()[1]

    def is_installed(self) -> bool:
        installed = self.list_installed()
        # Ollama reports "qwen2.5:1.5b"; accept an exact tag match.
        return any(t == self.ollama_model or t == self.ollama_model + ":latest"
                   for t in installed)

    def pull(self, progress_cb=None) -> bool:
        self.status = ModelStatus.DOWNLOADING.value
        try:
            client = self._lazy_client()
            for chunk in client.pull(self.ollama_model, stream=True):
                if progress_cb:
                    progress_cb(chunk)
            self.status = ModelStatus.LOADED.value
            with self._daemon_cache_lock:
                self._daemon_cache.pop(self.host, None)
            return True
        except Exception as exc:
            self.status = ModelStatus.ERROR.value
            raise ModelUnavailableError(f"ollama pull failed: {exc}",
                                        stage="ollama_pull") from exc

    # ---- interface ---------------------------------------------------------

    def load(self) -> None:
        if not self.daemon_reachable():
            self.ready = False
            self.status = ModelStatus.OFFLINE.value
            raise ModelUnavailableError(
                f"Ollama daemon not reachable at {self.host} "
                f"(start it with `ollama serve`)", stage="ollama_daemon")
        if not self.is_installed():
            self.ready = False
            self.status = ModelStatus.NOT_INSTALLED.value
            raise ModelUnavailableError(
                f"model {self.ollama_model!r} is not pulled "
                f"(run `ollama pull {self.ollama_model}`)", stage="ollama_not_pulled")
        # A warm-up call confirms the model actually loads and responds.
        try:
            self._chat(FORMAT_INSTRUCTION + "\nFEN: " + chess.Board().fen() +
                       "\nLegal moves: " +
                       ", ".join(m.uci() for m in chess.Board().legal_moves))
        except Exception as exc:
            self.ready = False
            self.status = ModelStatus.NOT_READY.value
            raise ModelUnavailableError(f"ollama warmup failed: {exc}",
                                        stage="ollama_warmup") from exc
        self.ready = True
        self.status = ModelStatus.LOADED.value

    def unload(self) -> None:
        self._client = None
        self.ready = False
        self.status = ModelStatus.UNKNOWN.value

    def _chat(self, user_content: str) -> str:
        client = self._lazy_client()
        try:
            resp = client.chat(
                model=self.ollama_model,
                messages=[{"role": "user", "content": user_content}],
                options={"temperature": 0.0},
            )
        except Exception as exc:
            raise ModelUnavailableError(f"ollama chat failed: {exc}",
                                        stage="ollama_chat") from exc
        msg = resp.get("message", {}) if isinstance(resp, dict) else \
            getattr(resp, "message", {})
        content = msg.get("content", "") if isinstance(msg, dict) else \
            getattr(msg, "content", "")
        # §58-64: real provider counters (never invented).
        try:
            from arena.tokens import record_llm_usage, ollama_counts
            pt, ct = ollama_counts(resp)
            record_llm_usage(provider="ollama", model=self.ollama_model,
                             operation="chat",
                             prompt_tokens=pt, completion_tokens=ct,
                             prompt_text=user_content,
                             completion_text=content or "")
        except Exception:
            pass
        return content or ""

    def predict_move(self, board: chess.Board) -> chess.Move:
        if not self.ready:
            raise ModelUnavailableError("ollama model not loaded",
                                        stage="inference")
        legal = {m.uci(): m for m in board.legal_moves}
        prompt = (
            FORMAT_INSTRUCTION +
            "\nFEN: " + board.fen() +
            "\nLegal moves: " + ", ".join(legal.keys())
        )
        t0 = time.perf_counter()
        try:
            text = self._chat(prompt)
        except ModelUnavailableError:
            raise
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        uci = self._extract_move(text)
        if uci is None:
            raise IllegalMoveError(
                f"model returned no parseable move {text[:80]!r}",
                stage="llm_parse")
        if uci not in legal:
            raise IllegalMoveError(
                f"model returned illegal move {uci!r} for {board.fen()}",
                stage="llm_illegal")
        return legal[uci]

    @staticmethod
    def _extract_move(text: str):
        if not text:
            return None
        # Try JSON first.
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                for key in ("move_uci", "move", "best_move_uci", "best_move"):
                    if key in data and data[key]:
                        return str(data[key]).strip().lower()
            except Exception:
                pass
        # Fall back to a UCI-looking token anywhere in the reply.
        for tok in re.findall(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b", text.lower()):
            return tok
        return None

    def health_check(self, positions=None) -> dict:
        from arena.health import run_health_check
        return run_health_check(self, positions=positions)

    def get_info(self) -> ModelInfo:
        reachable, installed_tags = self._daemon_snapshot()
        installed = any(t == self.ollama_model or t == self.ollama_model + ":latest"
                        for t in installed_tags) if reachable else False
        if not reachable:
            status = ModelStatus.OFFLINE.value
        elif not installed:
            status = ModelStatus.NOT_INSTALLED.value
        elif self.ready:
            status = ModelStatus.READY.value if self.health.get("ready") else self.status
        else:
            status = ModelStatus.LOADED.value
        return ModelInfo(
            id=self.model_id,
            name=self.name,
            provider=self.provider,
            category=self.category,
            parameters=None,
            size_label=self._size_from_name(),
            path=None,
            status=status,
            downloaded=installed,
            installed=installed,
            loaded=self.ready,
            ready=bool(self.ready and self.health.get("ready")),
            device="ollama",
            dtype="scalar",
            checkpoint=self.ollama_model,
            health=dict(self.health),
            extra={"ollama_model": self.ollama_model, "host": self.host,
                   "daemon_reachable": reachable},
        )

    def _size_from_name(self) -> str:
        m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", self.ollama_model)
        if m:
            return f"{m.group(1)}B"
        return "?"
