"""Adapter for Stockfish, used ONLY as a reference / benchmark engine.

Stockfish is deliberately kept in its own category ("REFERENCE ENGINES") and
is never allowed to silently stand in for a tournament participant. The
tournament only schedules it when it was explicitly selected as a player.
"""

from __future__ import annotations

import os
import shutil
import time

import chess

from arena.model import (
    ChessModel,
    ModelInfo,
    ModelStatus,
    IllegalMoveError,
    ModelUnavailableError,
    InferenceError,
)


def find_stockfish() -> str:
    """Locate a Stockfish binary: env vars, then PATH, then repo folders."""
    for var in ("CHESS_STOCKFISH_PATH", "STOCKFISH_PATH"):
        env = os.environ.get(var)
        if env and os.path.isfile(env):
            return env
    exe = shutil.which("stockfish")
    if exe:
        return exe
    here = os.path.abspath(__file__)
    bases = [
        os.path.dirname(os.path.dirname(os.path.dirname(here))),
        os.path.dirname(os.path.dirname(here)),
        os.getcwd(),
    ]
    seen_bases = []
    for b in bases:
        if b and b not in seen_bases:
            seen_bases.append(b)
    for base in seen_bases:
        for cand in ("stockfish/stockfish-windows-x86-64-universal.exe",
                     "stockfish/stockfish.exe",
                     "stockfish/stockfish",
                     "tools/stockfish.exe", "tools/stockfish",
                     "../tools/stockfish.exe", "stockfish.exe"):
            p = os.path.abspath(os.path.join(base, cand))
            if os.path.isfile(p):
                return p
    try:
        import glob as _glob
        for base in seen_bases:
            for pattern in (os.path.join(base, "stockfish", "*.exe"),
                            os.path.join(base, "stockfish", "stockfish*"),
                            os.path.join(base, "tools", "stockfish*")):
                for p in sorted(_glob.glob(pattern)):
                    if os.path.isfile(p) and not os.path.basename(p).startswith("."):
                        return os.path.abspath(p)
    except Exception:
        pass
    return ""


class StockfishAdapter(ChessModel):
    provider = "stockfish"
    category = "REFERENCE ENGINES"

    def __init__(self, path: str = None, name: str = "Stockfish",
                 movetime_ms: int = 100, depth: int = None, **kwargs):
        super().__init__(model_id=f"stockfish:{name}", name=name)
        self.path = path or find_stockfish()
        self.movetime_ms = movetime_ms
        self.depth = depth
        self._engine = None
        self.health = {}
        self.last_inference_ms = 0.0

    def available(self) -> bool:
        return bool(self.path) and os.path.isfile(self.path)

    def load(self) -> None:
        if not self.available():
            self.status = ModelStatus.NOT_INSTALLED.value
            raise ModelUnavailableError(
                "Stockfish binary not found (set STOCKFISH_PATH)",
                stage="stockfish_missing")
        try:
            import chess.engine
            self._engine = chess.engine.SimpleEngine.popen_uci(self.path)
        except Exception as exc:
            self.ready = False
            self.status = ModelStatus.NOT_READY.value
            raise InferenceError(f"failed to start Stockfish: {exc}",
                                 stage="stockfish_start") from exc
        self.ready = True
        self.status = ModelStatus.LOADED.value

    def unload(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
        self._engine = None
        self.ready = False
        self.status = ModelStatus.UNKNOWN.value

    def predict_move(self, board: chess.Board) -> chess.Move:
        import chess.engine
        if self._engine is None:
            raise ModelUnavailableError("Stockfish not started",
                                        stage="inference")
        t0 = time.perf_counter()
        try:
            limit = (chess.engine.Limit(depth=self.depth) if self.depth
                     else chess.engine.Limit(time=self.movetime_ms / 1000.0))
            result = self._engine.play(board, limit)
        except Exception as exc:
            raise InferenceError(f"Stockfish play failed: {exc}",
                                 stage="inference") from exc
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        if result.move is None or result.move not in board.legal_moves:
            raise IllegalMoveError("Stockfish returned no legal move",
                                   stage="stockfish_illegal")
        return result.move

    def health_check(self, positions=None) -> dict:
        from arena.health import run_health_check
        return run_health_check(self, positions=positions)

    def get_info(self) -> ModelInfo:
        if self.ready:
            status = ModelStatus.READY.value if self.health.get("ready") \
                else self.status
        elif not self.available():
            status = ModelStatus.NOT_INSTALLED.value
        else:
            status = self.status
        return ModelInfo(
            id=self.model_id,
            name=self.name,
            provider=self.provider,
            category=self.category,
            parameters=None,
            size_label="classical",
            path=self.path or None,
            status=status,
            downloaded=self.available(),
            installed=self.available(),
            loaded=self._engine is not None,
            ready=bool(self.ready and self.health.get("ready")),
            device="cpu",
            dtype="classical",
            checkpoint=os.path.basename(self.path) if self.path else None,
            health=dict(self.health),
            notes="Reference engine — never substitutes a participant.",
        )
