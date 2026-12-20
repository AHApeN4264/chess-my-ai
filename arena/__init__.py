"""Chess AI Arena — a local, honest AI-vs-AI benchmark platform.

This package sits on top of the existing project (models, engine, search)
and adds the layer the task requires:

    ModelRegistry
          |
    ChessModel interface  (arena.model_base)
          |
    Adapters              (arena.adapters.*)
          |
    Tournament engine     (arena.tournament)
          |
    Game manager          (arena.game)
          |
    Statistics / storage   (arena.store)
          |
    Frontend (gui/web_server.py routes + gui/index.html tab)

Guiding principle
-----------------
Every participant plays with its OWN weights / OWN knowledge. A model that
cannot produce a legal move makes the game INVALID/ERROR — it is never
silently replaced by another net, a random move, or a fallback engine.
See arena.model_base for the contract and arena.game for enforcement.
"""

__all__ = [
    "ModelStatus",
    "ModelInfo",
    "ChessModel",
    "ModelError",
    "ModelUnavailableError",
    "IllegalMoveError",
]
