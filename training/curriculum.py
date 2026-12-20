"""Training curriculum V2: controlled, failure-driven category mix.

Categories: general / parent replay / hard losses / bad draws / mate /
tactics / conversion / endgames / king safety / teacher disagreement /
council corrections / self-play novel. Proportions are NOT fixed: after
every gate FAIL the mix shifts toward the diagnosed weakness. Evolution
records each change; failed mixes are not repeated blindly.
"""

from __future__ import annotations

CATEGORIES = ("general", "parent_replay", "hard_losses", "bad_draws",
              "mate", "tactics", "conversion", "endgames", "king_safety",
              "teacher_disagreement", "council_corrections", "selfplay_novel")

DEFAULT_MIX = {"general": 0.30, "parent_replay": 0.15, "hard_losses": 0.10,
               "bad_draws": 0.05, "mate": 0.05, "tactics": 0.08,
               "conversion": 0.07, "endgames": 0.07, "king_safety": 0.03,
               "teacher_disagreement": 0.04, "council_corrections": 0.03,
               "selfplay_novel": 0.03}

# gate-FAIL reason -> mix shift (added mass, renormalised afterwards)
FAILURE_SHIFTS = {
    "endgame": {"endgames": 0.10, "conversion": 0.03},
    "tactic": {"tactics": 0.10, "mate": 0.03},
    "mate": {"mate": 0.10, "tactics": 0.05},
    "draw": {"bad_draws": 0.08, "conversion": 0.08},
    "conversion": {"conversion": 0.12, "bad_draws": 0.05},
    "opening": {"general": 0.08, "tactics": 0.03},
    "blunder": {"tactics": 0.08, "king_safety": 0.05},
}


def adjust_on_fail(mix: dict, fail_reasons: list[str]) -> dict:
    """Shift the mix toward diagnosed weaknesses. Returns a NEW mix."""
    mix = dict(mix)
    for reason in (fail_reasons or []):
        r = str(reason).lower()
        for key, shift in FAILURE_SHIFTS.items():
            if key in r:
                for cat, add in shift.items():
                    mix[cat] = mix.get(cat, 0.0) + add
    total = sum(mix.values()) or 1.0
    return {k: round(v / total, 4) for k, v in mix.items()}


def validate_mix(mix: dict) -> dict:
    unknown = [k for k in mix if k not in CATEGORIES]
    if unknown:
        raise ValueError(f"unknown curriculum categories: {unknown}")
    total = sum(mix.values())
    if not 0.99 <= total <= 1.01:
        raise ValueError(f"mix must sum to 1.0 (got {total})")
    return dict(mix)
