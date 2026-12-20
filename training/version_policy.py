"""VERSION PROMOTION POLICY — the ONE source of truth for version gates.

Covers ONLY version promotion (candidate must prove >=70% RAW wins vs the
immediate previous champion). It deliberately does NOT own:

  * adjudication / conversion thresholds (engine/fasteval/adjud.py,
    engine/fasteval/sim.py — e.g. _V_STRONG=0.90, conv_thr=0.90);
  * search thresholds (LMP, move-guard vetoes);
  * generic arena match display defaults that are not promotion decisions.

Anything that decides "does version X.Y become champion?" MUST import from
here. Nothing may hardcode its own 0.70 / stage sizes / budgets.

Feature inheritance lives in engine/capabilities.py (VERSION/CAPABILITY
POLICY) and is re-exported here so promotion tooling has one import point.
"""

from __future__ import annotations

import math
import re

# --------------------------------------------------------------------------
# Promotion rule
# --------------------------------------------------------------------------

# Raw win rate: candidate_wins / valid_games. Draws do NOT count as half-wins
# for this requirement. 69.9% is FAIL, 70.0% is PASS (on the required sample).
PROMOTION_WIN_RATE_THRESHOLD = 0.70

# Minimum share of valid games (W+D+L) out of all played games. Below this
# the result is NOT reliable regardless of win rate.
MIN_VALID_RATIO = 0.95

# Maximum share of ERROR/INVALID games tolerated before the gate is void.
MAX_ERROR_RATE = 0.05

# Near-boundary zone: if win rate is within this band above threshold on a
# non-FINAL stage, the gate demands automatic sample extension (+500 games,
# cumulative) instead of an immediate PASS.
BOUNDARY_BAND = 0.02

# How many extra games to add when the result lands in the boundary band.
BOUNDARY_EXTENSION_GAMES = 500

# --------------------------------------------------------------------------
# Stages. A/B/C are screening; ONLY FINAL changes the champion.
# --------------------------------------------------------------------------

STAGES: dict[str, int] = {
    "A": 100,
    "B": 250,
    "C": 500,
    "FINAL": 1000,
}

STAGE_A_MIN_GAMES = STAGES["A"]
STAGE_B_MIN_GAMES = STAGES["B"]
STAGE_C_MIN_GAMES = STAGES["C"]
STAGE_FINAL_MIN_GAMES = STAGES["FINAL"]

_STAGE_ORDER = ("A", "B", "C", "FINAL")


def stage_for(games_done: int) -> str:
    cur = "A"
    for name in _STAGE_ORDER:
        if games_done >= STAGES[name]:
            cur = name
    return cur


def required_wins(min_games: int,
                  threshold: float = PROMOTION_WIN_RATE_THRESHOLD) -> int:
    return int(math.ceil(float(min_games) * float(threshold)))


# --------------------------------------------------------------------------
# Version lineage
# --------------------------------------------------------------------------

# Major generation -> parameter class target. Minor versions (10.4, 10.5, ...)
# MUST stay inside the generation budget; only X.0 may change the class.
MAJOR_PARAM_CLASS: dict[int, str] = {
    10: "10M",
    11: "20M",
    12: "35M",
    13: "50M",
    14: "75M",
    15: "100M",
    16: "150M",
    17: "250M",
}

# Nominal parameter targets per class.
PARAM_TARGETS: dict[str, int] = {
    "10M": 10_000_000,
    "20M": 20_000_000,
    "35M": 35_000_000,
    "50M": 50_000_000,
    "75M": 75_000_000,
    "100M": 100_000_000,
    "150M": 150_000_000,
    "250M": 250_000_000,
}

# 500M is BLOCKED until the 250M decision report
# (reports/scale_250m_decision.json) recommends it. No 500M class here.
BLOCKED_PARAM_CLASSES: tuple = ("500M",)

# Allowed relative deviation from the nominal target (e.g. 0.02 = ±2%).
PARAM_TOLERANCE = 0.02

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")


def parse_version(v: str | float) -> tuple[int, int]:
    s = str(v).strip()
    m = _VERSION_RE.match(s)
    if not m:
        raise ValueError(f"bad version {v!r} (expected 'MAJOR.MINOR', e.g. '10.4')")
    return int(m.group(1)), int(m.group(2))


def format_version(major: int, minor: int) -> str:
    return f"{int(major)}.{int(minor)}"


def next_version(current: str | float) -> str:
    major, minor = parse_version(current)
    if minor >= 9:
        return format_version(major + 1, 0)
    return format_version(major, minor + 1)


def is_major_bump(prev: str | float, nxt: str | float) -> bool:
    pmaj, _ = parse_version(prev)
    nmaj, nmin = parse_version(nxt)
    return nmaj != pmaj and nmin == 0


def param_class_for(major: int) -> str:
    if int(major) not in MAJOR_PARAM_CLASS:
        raise ValueError(f"unknown major generation {major!r} "
                         f"(known: {sorted(MAJOR_PARAM_CLASS)})")
    return MAJOR_PARAM_CLASS[int(major)]


def check_param_budget(actual: int, param_class: str,
                       tol: float = PARAM_TOLERANCE) -> tuple[bool, dict]:
    if param_class not in PARAM_TARGETS:
        raise ValueError(f"unknown param class {param_class!r}")
    target = PARAM_TARGETS[param_class]
    lo = target * (1.0 - tol)
    hi = target * (1.0 + tol)
    ok = lo <= actual <= hi
    return ok, {"target": target, "actual": int(actual),
                "lo": int(lo), "hi": int(hi),
                "rel_err": round(actual / target - 1.0, 4), "ok": ok}


def required_baseline(candidate: str | float) -> str:
    """Immediate previous version that `candidate` must beat.

    10.5 -> 10.4; 11.0 -> 10.9 (major candidates face the last minor of the
    previous generation). 10.0 has no baseline (genesis).
    """
    major, minor = parse_version(candidate)
    if minor > 0:
        return format_version(major, minor - 1)
    if major - 1 in MAJOR_PARAM_CLASS:
        return format_version(major - 1, 9)
    raise ValueError(f"version {candidate!r} has no defined baseline")


# --------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------

def version_verdict(wins: int, draws: int, losses: int, invalid: int = 0,
                    errors: int = 0, stage: str = "FINAL",
                    threshold: float = PROMOTION_WIN_RATE_THRESHOLD) -> dict:
    """Honest promotion verdict on RAW win rate.

    Draws never promote a 69% winner: only wins/valid counts.
    """
    stage = str(stage).upper()
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    valid = int(wins) + int(draws) + int(losses)
    total = valid + int(invalid) + int(errors)
    win_rate = (wins / valid) if valid else 0.0
    draw_rate = (draws / valid) if valid else 0.0
    loss_rate = (losses / valid) if valid else 0.0
    chess_score = ((wins + 0.5 * draws) / valid) if valid else 0.0
    valid_ratio = (valid / total) if total else 0.0
    error_rate = ((invalid + errors) / total) if total else 0.0
    need = STAGES[stage]
    req_wins = required_wins(max(need, valid), threshold)

    reasons: list[str] = []
    if valid < need:
        reasons.append(f"INSUFFICIENT_SAMPLE ({valid} < {need} for {stage})")
    if total and valid_ratio < MIN_VALID_RATIO:
        reasons.append(f"LOW_VALID_RATIO ({valid_ratio:.3f} < {MIN_VALID_RATIO})")
    if total and error_rate > MAX_ERROR_RATE:
        reasons.append(f"HIGH_ERROR_RATE ({error_rate:.3f} > {MAX_ERROR_RATE})")
    if valid and win_rate < threshold:
        reasons.append(f"BELOW_THRESHOLD ({win_rate:.4f} < {threshold})")
    if stage != "FINAL" and valid and win_rate >= threshold:
        reasons.append("NON_FINAL_STAGE (screening only, champion unchanged)")

    # Boundary extension: result just above threshold on non-FINAL (or even
    # FINAL with a thin margin) should be confirmed on a bigger sample.
    needs_extension = bool(
        valid >= need and 0.0 <= (win_rate - threshold) < BOUNDARY_BAND)

    promote = (stage == "FINAL" and valid >= need
               and valid_ratio >= MIN_VALID_RATIO
               and error_rate <= MAX_ERROR_RATE
               and win_rate >= threshold)
    return {
        "promote": promote,
        "stage": stage,
        "stage_min_games": need,
        "wins": int(wins), "draws": int(draws), "losses": int(losses),
        "invalid": int(invalid), "errors": int(errors),
        "valid": valid, "total": total,
        "win_rate": round(win_rate, 4),
        "draw_rate": round(draw_rate, 4),
        "loss_rate": round(loss_rate, 4),
        "chess_score": round(chess_score, 4),
        "valid_ratio": round(valid_ratio, 4),
        "error_rate": round(error_rate, 4),
        "threshold": threshold,
        "required_wins": req_wins,
        "needs_extension": needs_extension,
        "extension_games": BOUNDARY_EXTENSION_GAMES if needs_extension else 0,
        "reasons": reasons,
        "verdict": "PASS" if promote else "FAIL",
    }


# --------------------------------------------------------------------------
# Frozen champions (immutability §6 stabilization).
# V10.3 is the FROZEN BASELINE / IMMUTABLE CHAMPION REFERENCE: training,
# fine-tune or save code must NEVER overwrite it. All improvements go to
# V10.4 EXPERIMENTAL until promotion. After promotion 10.4 becomes frozen,
# 10.5 becomes the dev target, etc.
# --------------------------------------------------------------------------

FROZEN_VERSIONS: tuple = ("10.3",)
CURRENT_DEV_VERSION = "10.4"

# Filename fragments that resolve to a frozen champion (both legacy
# v10.3.pt and namespaced v10_10m_v10_3.pt forms).
FROZEN_FILENAME_HINTS: tuple = (
    "v10_10m_v10_3.pt",
    "v10.3.pt",
    "v10_3.pt",
    "champion_v10.3",
)


def is_protected_version(version: str | float) -> bool:
    try:
        return str(version).strip() in FROZEN_VERSIONS
    except Exception:
        return False


def is_protected_path(path: str) -> bool:
    try:
        import os as _os
        base = _os.path.basename(str(path or ""))
        low = base.lower()
        for hint in FROZEN_FILENAME_HINTS:
            if hint.lower() in low:
                return True
        return False
    except Exception:
        return False


def assert_not_protected(version: str | float | None = None,
                         path: str | None = None) -> None:
    """Raise RuntimeError if the target is a frozen champion (§103)."""
    if version is not None and is_protected_version(version):
        raise RuntimeError(
            f"Refusing to overwrite FROZEN champion {version!r}: "
            f"V10.3 is immutable baseline, develop on {CURRENT_DEV_VERSION}")
    if path is not None and is_protected_path(path):
        raise RuntimeError(
            f"Refusing to overwrite FROZEN champion file {path!r}: "
            f"V10.3 is immutable baseline, develop on {CURRENT_DEV_VERSION}")


# --------------------------------------------------------------------------
# Feature inheritance (re-exported from engine/capabilities.py).
# A feature appears ONLY in the newest model at introduction time and is
# inherited automatically by ALL descendants — never a manual per-version
# list. Checkpoints/registry store introduced_features + inherited_features.
# --------------------------------------------------------------------------

try:
    from engine.capabilities import (
        FEATURE_INTRODUCED_IN,
        FEATURE_INHERITANCE,
        ALL_FEATURES,
        features_for_version,
        introduced_features,
        inherited_features,
        feature_manifest,
        capabilities_for_version,
        capabilities_for_model,
    )
except Exception:  # pragma: no cover - engine importable in practice
    FEATURE_INTRODUCED_IN = {"multi_agent_council": "10.4"}
    FEATURE_INHERITANCE = {"multi_agent_council": "descendants"}
    ALL_FEATURES = ("multi_agent_council",)

    def features_for_version(version):  # type: ignore[misc]
        return {"multi_agent_council": str(version).strip() >= "10.4"}

    def introduced_features(version):  # type: ignore[misc]
        return ["multi_agent_council"] if str(version).strip() == "10.4" else []

    def inherited_features(version):  # type: ignore[misc]
        return ["multi_agent_council"] if str(version).strip() > "10.4" else []

    def feature_manifest(version):  # type: ignore[misc]
        return {"version": str(version),
                "introduced_features": introduced_features(version),
                "inherited_features": inherited_features(version),
                "capabilities": features_for_version(version),
                "inheritance": "descendants"}

    def capabilities_for_version(version):  # type: ignore[misc]
        return features_for_version(version)

    def capabilities_for_model(model_path):  # type: ignore[misc]
        return {"multi_agent_council": False}
