"""Unified ChessModel interface and status types.

Every participant in the arena — local .pt nets, Ollama LLMs, Hugging Face
local models, Stockfish reference — implements :class:`ChessModel`. The
tournament engine only ever talks to this interface, so it never needs to
know about Ollama, transformers, torch, or Stockfish internals.

Contract (enforced by the game manager, not merely documented):
  * ``predict_move(board)`` MUST return either a legal ``chess.Move`` for
    ``board`` or raise. It must never return None, a random move, or a
    fallback from a different model.
  * ``health_check()`` performs a real inference + legality test and reports
    the outcome honestly.
  * A model that is not READY cannot enter an official tournament.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import chess


class ModelStatus(str, enum.Enum):
    """Lifecycle status of a model, based on real checks only."""

    UNKNOWN = "unknown"
    NOT_INSTALLED = "not_installed"      # files / weights absent
    NOT_DOWNLOADED = "not_downloaded"    # HF model not present locally
    DOWNLOADING = "downloading"
    OFFLINE = "offline"                  # provider daemon not reachable
    LOADING = "loading"
    LOADED = "loaded"                    # loaded but not yet health-checked
    READY = "ready"                      # loaded + health check passed
    NOT_READY = "not_ready"              # present but failed a real check
    ERROR = "error"


class ModelError(RuntimeError):
    """Base class for arena model errors (never swallowed silently)."""

    stage = "unknown"
    reason = ""

    def __init__(self, reason: str, stage: Optional[str] = None, **context: Any):
        self.reason = reason
        if stage:
            self.stage = stage
        self.context = context
        message = f"[{self.stage}] {reason}"
        if context:
            message += f" ({context})"
        super().__init__(message)


class ModelUnavailableError(ModelError):
    """The model could not be loaded / the provider is not reachable."""

    stage = "availability"


class IllegalMoveError(ModelError):
    """The model produced no legal move. The game becomes INVALID/ERROR."""

    stage = "illegal_move"


class InferenceError(ModelError):
    """Inference raised an exception."""

    stage = "inference"


@dataclass
class ModelInfo:
    """Everything the UI needs to describe a model truthfully."""

    id: str
    name: str
    provider: str                      # "local_nn" | "ollama" | "huggingface" | "stockfish"
    category: str = "LOCAL NEURAL NETWORKS"
    parameters: Optional[int] = None    # real parameter count when known
    size_label: Optional[str] = None    # "~24M", "135M", "1.5B", ...
    path: Optional[str] = None          # weights path / HF dir
    status: str = ModelStatus.UNKNOWN.value
    downloaded: bool = False
    installed: bool = False
    loaded: bool = False
    ready: bool = False
    device: Optional[str] = None
    dtype: Optional[str] = None
    sha256: Optional[str] = None
    checkpoint: Optional[str] = None
    notes: str = ""
    health: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class ChessModel:
    """Abstract participant. Subclasses implement the five methods below."""

    provider = "unknown"
    category = "UNKNOWN"

    def __init__(self, model_id: str, name: str, **kwargs: Any):
        self.model_id = model_id
        self.name = name
        self.ready = False
        self.status = ModelStatus.UNKNOWN.value
        self._info: Optional[ModelInfo] = None

    # ---- required interface ------------------------------------------------

    def load(self) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError

    def predict_move(self, board: chess.Board) -> chess.Move:
        """Return a legal move for ``board`` using THIS model's own knowledge.

        Must raise :class:`IllegalMoveError` / :class:`InferenceError` rather
        than returning a substitute move.
        """
        raise NotImplementedError

    def health_check(self, positions=None) -> dict:
        raise NotImplementedError

    def get_info(self) -> ModelInfo:
        raise NotImplementedError

    # ---- optional helpers --------------------------------------------------

    def get_model_info(self) -> ModelInfo:
        return self.get_info()

    def evaluate(self, board: chess.Board) -> int:
        """Optional static evaluation in centipawns (White-positive)."""
        raise NotImplementedError(
            f"{self.name} does not support static evaluation")

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<{type(self).__name__} id={self.model_id!r} status={self.status}>"


def assert_legal(board: chess.Board, move: Any) -> chess.Move:
    """Coerce ``move`` to a legal chess.Move or raise IllegalMoveError."""
    if move is None:
        raise IllegalMoveError("model returned no move", stage="illegal_move")
    if isinstance(move, str):
        try:
            move = chess.Move.from_uci(move.strip())
        except Exception as exc:
            raise IllegalMoveError(
                f"model returned unparseable move {move!r}", stage="illegal_move"
            ) from exc
    if not isinstance(move, chess.Move):
        raise IllegalMoveError(
            f"model returned {type(move).__name__}, not a chess.Move",
            stage="illegal_move",
        )
    if move not in board.legal_moves:
        raise IllegalMoveError(
            f"model returned illegal move {move.uci()} for {board.fen()}",
            stage="illegal_move",
        )
    return move
