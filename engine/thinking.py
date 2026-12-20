"""Per-model thinking budgets (ModelThinkingConfig).

Contract:
- Ordinary models stay FAST (100-300 ms). Their time budget is a ceiling:
  resolve_search_limits() must never inflate a small caller budget.
- Deep pipeline ownership is decided by engine/capabilities.py
  (VERSION/CAPABILITY POLICY), never by a filename comparison here.
  Legacy V8/V9 filename behaviour is kept ONLY as a fallback for
  checkpoints without version metadata.
"""

from __future__ import annotations

import os

V8_BASENAME = "v8_3m_strong.pt"
V9_BASENAME = "v9_3m_strong.pt"

FAST_MOVETIME_MS = 300
FAST_DEPTH_DEFAULT = 8


def model_basename(model_path: str | None) -> str:
    if not model_path:
        return ""
    return os.path.basename(str(model_path)).lower()


def is_v8(model_path: str | None) -> bool:
    return model_basename(model_path) == V8_BASENAME


def is_v9(model_path: str | None) -> bool:
    return model_basename(model_path) == V9_BASENAME


def is_deep_model(model_path: str | None) -> bool:
    """Owners of the heavy pipeline (capability-based).

    Primary source: engine/capabilities.py `deep_search` for the model's
    version. Legacy V8/V9 filename match is the fallback for checkpoints
    without version metadata, so old models never lose their pipeline.
    """
    try:
        from engine.capabilities import capabilities_for_model
        caps = capabilities_for_model(model_path)
        if caps.get("deep_search"):
            return True
    except Exception:
        pass
    return is_v8(model_path) or is_v9(model_path)


def cap_movetime_for_model(model_path: str | None, requested_ms: int) -> int:
    """Ceiling for non-deep models so they never jump to seconds."""
    if is_deep_model(model_path):
        return int(requested_ms)
    try:
        req = int(requested_ms)
    except (TypeError, ValueError):
        req = FAST_MOVETIME_MS
    if req <= 0:
        return FAST_MOVETIME_MS
    return min(req, FAST_MOVETIME_MS)


def thinking_profile_for(model_path: str | None) -> dict:
    if is_v9(model_path):
        # V9 experimental_deep (§57): same heavy budget as V8 deep,
        # separate mode name so A/B comparisons stay attributable.
        return {
            "mode": "experimental_deep",
            "depth": 16,
            "movetime": 2500,
            "nodes_min": 80000,
            "hash_mb": 192,
            "candidate_moves": 6,
            "future_prediction": True,
            "quiescence": True,
            "transposition_table": True,
            "repetition_penalty": True,
            "anti_shuffle": True,
            "adaptive_depth": True,
        }
    if is_v8(model_path):
        return {
            "mode": "deep",
            "depth": 16,
            "movetime": 2500,
            "nodes_min": 80000,
            "hash_mb": 192,
            "candidate_moves": 6,
            "future_prediction": True,
            "quiescence": True,
            "transposition_table": True,
            "repetition_penalty": True,
            "anti_shuffle": True,
            "adaptive_depth": True,
        }
    return {
        "mode": "fast",
        "depth": FAST_DEPTH_DEFAULT,
        "movetime": FAST_MOVETIME_MS,
        "nodes_min": 0,
        "hash_mb": 32,
        "candidate_moves": 0,
        "future_prediction": False,
        "quiescence": True,
        "transposition_table": True,
        "repetition_penalty": False,
        "anti_shuffle": False,
        "adaptive_depth": False,
    }
