"""Search/Autoplay error taxonomy (§2 stabilization).

Permanent code errors must NEVER trigger a 100x search retry loop.
Transient vision errors trigger RESYNC. Fatal engine errors stop actions.

Classes:
    SEARCH_SYNTAX_ERROR  - SyntaxError/IndentationError/ImportError in engine code
    SEARCH_RUNTIME_ERROR - unexpected runtime failure inside search (bug, still bounded retry)
    MODEL_ERROR          - checkpoint missing/corrupt/incompatible
    POSITION_ERROR       - illegal FEN / empty legal moves / terminal confusion
    VISION_ERROR         - transient recognition failure -> RESYNC, never new search spam
    MOVE_GUARD_ERROR     - guard veto logic failure -> keep legal move, count, continue

Policy:
    ENGINE_FATAL  -> STOP ENGINE ACTIONS, surface exact error, Autoplay DEGRADED/STOPPED.
                     Caused by SEARCH_SYNTAX_ERROR (and ImportError chain).
    TRANSIENT     -> bounded retry (vision/resync).
    BOUNDED_RETRY -> at most N retries for runtime errors, then DEGRADED.
"""

from __future__ import annotations


SEARCH_SYNTAX_ERROR = "SEARCH_SYNTAX_ERROR"
SEARCH_RUNTIME_ERROR = "SEARCH_RUNTIME_ERROR"
MODEL_ERROR = "MODEL_ERROR"
POSITION_ERROR = "POSITION_ERROR"
VISION_ERROR = "VISION_ERROR"
MOVE_GUARD_ERROR = "MOVE_GUARD_ERROR"

ENGINE_FATAL = "ENGINE_FATAL"
TRANSIENT = "TRANSIENT"
BOUNDED_RETRY = "BOUNDED_RETRY"

# Permanent: never retry search loop.
_FATAL_TYPES = (SyntaxError, IndentationError, ImportError, ModuleNotFoundError)

# Max bounded retries for non-fatal runtime search errors per revision.
MAX_SEARCH_RETRIES_PER_REVISION = 2


def classify_exception(exc: BaseException) -> str:
    """Map an exception instance to a taxonomy class (never raises)."""
    try:
        if isinstance(exc, _FATAL_TYPES):
            # Syntax/Indentation/Import inside engine code.
            name = type(exc).__name__
            if "Import" in name or "Module" in name:
                # Import chain failure still surfaces as syntax-class fatal
                # when it originates from engine/search code.
                return SEARCH_SYNTAX_ERROR
            return SEARCH_SYNTAX_ERROR
        msg = f"{type(exc).__name__}: {exc}"
        low = msg.lower()
        if "vision" in low or "reconstruct" in low or "recognition" in low:
            return VISION_ERROR
        if "move_guard" in low or "veto" in low:
            return MOVE_GUARD_ERROR
        if "model" in low or "checkpoint" in low or "weights" in low:
            return MODEL_ERROR
        if "fen" in low or "legal move" in low or "position" in low:
            return POSITION_ERROR
        return SEARCH_RUNTIME_ERROR
    except Exception:
        return SEARCH_RUNTIME_ERROR


def action_for(exc: BaseException) -> str:
    """ENGINE_FATAL / TRANSIENT / BOUNDED_RETRY (never raises)."""
    try:
        cls = classify_exception(exc)
        if cls == SEARCH_SYNTAX_ERROR:
            return ENGINE_FATAL
        if cls == VISION_ERROR:
            return TRANSIENT
        return BOUNDED_RETRY
    except Exception:
        return BOUNDED_RETRY


def is_fatal(exc: BaseException) -> bool:
    return action_for(exc) == ENGINE_FATAL
