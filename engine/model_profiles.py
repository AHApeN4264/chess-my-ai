"""Per-model search and engine tuning profiles."""

from __future__ import annotations

import os
from engine.search import SearchLimits
# Root-cause note: earlier code in
# gui/web_server.py referenced a module-level name ``CAUTIOUS_MODELS`` that was
# never actually defined anywhere in the active code. That NameError was raised
# during per-game engine creation, swallowed by a broad ``except``, and the
# resulting ``engine_unavailable`` path silently played a *fallback legal move*
# instead of the model's own move. (P0-15: legacy archive/maintenance scripts
# removed.) This module exposes a real, documented ``CAUTIOUS_MODELS`` set so
# the name exists and stays in sync with the profiles below.
# ``is_cautious_model`` (what engine construction uses) is derived from those
# same profiles, so the set cannot disagree with them.

DEFAULT_PROFILE = {
    "depth": 10,
    "movetime": 700,
    "hash_mb": 128,
    "cautious": False,
    "nodes_min": 0,
}

MODEL_PROFILES = {
    "v4_master.pt": {
        "depth": 18,
        "movetime": 1400,
        "hash_mb": 256,
        "cautious": False,
        "nodes_min": 120000,
        "label": "v4 Master Turbo",
    },
    "v4_master_int8.pt": {
        "depth": 16,
        "movetime": 1200,
        "hash_mb": 256,
        "cautious": False,
        "nodes_min": 100000,
        "label": "v4 Master Turbo INT8",
    },
    "v8_3m_strong.pt": {
        # V8 Deep Analysis profile. Other models stay on fast budgets
        # (100-300 ms); V8/V9 alone get a higher budget spent on real
        # search, not sleep.
        "depth": 16,
        "movetime": 2500,
        "hash_mb": 192,
        "cautious": False,
        "nodes_min": 80000,
        "label": "v8 3M Strong",
        "thinking": "deep",
    },
    "v9_3m_strong.pt": {
        # V9 experimental_deep profile (§57): identical heavy budget,
        # separate mode so benchmarks stay attributable.
        "depth": 16,
        "movetime": 2500,
        "hash_mb": 192,
        "cautious": False,
        "nodes_min": 80000,
        "label": "v9 3M Strong (experimental)",
        "thinking": "experimental_deep",
    },
    "v4_master_5m.pt": {
        "depth": 16,
        "movetime": 1300,
        "hash_mb": 256,
        "cautious": False,
        "nodes_min": 90000,
        "label": "v4 Master 5M",
    },
}


def model_basename(model_path: str | None) -> str:
    if not model_path:
        return ""
    return os.path.basename(model_path).lower()

#: Filenames (lower-case basenames) of checkpoints that must be treated as
#: "cautious" by the engine. Defined here — NOT in the GUI — so that every
#: caller (GUI, tournament, benchmark) sees the same configuration and no
#: NameError can ever reach an engine-creation ``except`` clause again.
CAUTIOUS_MODELS = frozenset(
    name.lower()
    for name, profile in MODEL_PROFILES.items()
    if profile.get("cautious", DEFAULT_PROFILE["cautious"])
)


def get_model_profile(model_path: str | None) -> dict:
    profile = dict(DEFAULT_PROFILE)
    profile.update(MODEL_PROFILES.get(model_basename(model_path), {}))
    return profile

def is_cautious_model(model_path: str | None) -> bool:
    # Whether ``model_path`` should use cautious search. The profile entry is
    # authoritative; the CAUTIOUS_MODELS set mirrors it and is kept as a
    # stable, importable name for callers that want the raw set.
    return bool(get_model_profile(model_path).get("cautious", False))


def is_v8_model(model_path: str | None) -> bool:
    """True only for v8_3m_strong — the original heavy-pipeline owner."""
    return model_basename(model_path) == "v8_3m_strong.pt"


def is_v9_model(model_path: str | None) -> bool:
    """True only for v9_3m_strong — the experimental heavy-pipeline owner."""
    return model_basename(model_path) == "v9_3m_strong.pt"


def is_deep_model_path(model_path: str | None) -> bool:
    """V8 or V9: the only models allowed on heavy search budgets."""
    return is_v8_model(model_path) or is_v9_model(model_path)


#: Per-model thinking modes. V8 alone is "deep"; everything else is "fast"
#: by default so the new V8 logic never slows other models to seconds.
THINKING_MODES = {
    "fast": {
        "label": "Fast",
        "max_movetime_ms": 300,
        "future_prediction": False,
        "deep_variations": False,
        "strong_repetition_penalty": False,
        "quiescence_boost": False,
    },
    "balanced": {
        "label": "Balanced",
        "max_movetime_ms": 800,
        "future_prediction": False,
        "deep_variations": False,
        "strong_repetition_penalty": False,
        "quiescence_boost": False,
    },
    "deep": {
        "label": "Deep",
        "max_movetime_ms": 4000,
        "future_prediction": True,
        "deep_variations": True,
        "strong_repetition_penalty": True,
        "quiescence_boost": True,
    },
    "experimental_deep": {
        "label": "Experimental Deep (V9)",
        "max_movetime_ms": 4000,
        "future_prediction": True,
        "deep_variations": True,
        "strong_repetition_penalty": True,
        "quiescence_boost": True,
    },
}

#: Modes allowed on the heavy pipeline (V8 deep + V9 experimental_deep).
DEEP_MODES = ("deep", "experimental_deep")


def get_thinking_mode(model_path: str | None) -> str:
    profile = get_model_profile(model_path)
    mode = str(profile.get("thinking", "fast")).lower()
    if mode not in THINKING_MODES:
        if is_v9_model(model_path):
            mode = "experimental_deep"
        else:
            mode = "deep" if is_v8_model(model_path) else "fast"
    # Capability guarantee: deep modes require the `deep_search`
    # capability (engine/capabilities.py) — V8/V9 via legacy fallback,
    # V10.4+ via version. Models without it stay fast.
    try:
        from engine.thinking import is_deep_model as _is_deep
        if mode in DEEP_MODES and not _is_deep(model_path):
            mode = "fast"
    except Exception:
        if mode in DEEP_MODES and not is_deep_model_path(model_path):
            mode = "fast"
    return mode


def resolve_search_limits(model_path: str | None, depth: int, movetime: int,
                          depth_scaled: bool = False) -> SearchLimits:
    from engine.thinking import cap_movetime_for_model
    profile = get_model_profile(model_path)
    mode = get_thinking_mode(model_path)
    if mode not in DEEP_MODES:
        # Fast models: honour the caller's small budget, never inflate it
        # to seconds. Profile values are ceilings, not floors.
        eff_depth = int(depth) if int(depth) > 0 else int(profile.get("depth", depth))
        eff_movetime = (int(movetime) if depth_scaled else
                        cap_movetime_for_model(model_path, int(movetime)))
        limits = SearchLimits(depth=eff_depth, movetime=eff_movetime)
        # No forced node minimum for fast models — that was the source of
        # "100-200ms model suddenly takes seconds".
        try:
            limits.model_path = model_path
            limits.is_v8 = False  # hard: fast path is never V8
        except Exception:
            pass
        return limits
    # HONEST BUDGET: the caller's movetime IS the real limit (a small UI
    # movetime must actually bind V8; a big deadline is allowed ONLY when
    # the caller chose it). Profile values are defaults for missing input,
    # never floors that inflate time. Depth/candidates stay deep (§12).
    try:
        req_depth = int(depth)
    except (TypeError, ValueError):
        req_depth = 0
    try:
        req_time = int(movetime)
    except (TypeError, ValueError):
        req_time = 0
    eff_depth = req_depth if req_depth > 0 else int(profile.get("depth", 16))
    eff_movetime = req_time if req_time > 0 else int(profile.get("movetime",
                                                                 2500))
    limits = SearchLimits(depth=eff_depth, movetime=eff_movetime)
    nodes_min = int(profile.get("nodes_min", 0))
    if nodes_min > 0:
        limits.nodes = nodes_min
    try:
        limits.model_path = model_path
        limits.is_v8 = bool(is_deep_model_path(model_path))
    except Exception:
        pass
    return limits


def resolve_hash_mb(model_path: str | None, default_mb: int = 128) -> int:
    profile = get_model_profile(model_path)
    return int(profile.get("hash_mb", default_mb))
