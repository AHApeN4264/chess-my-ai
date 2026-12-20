"""Reasoning profiles — named thinking-complexity bundles (versioned).

A profile is NOT just depth: it sets time policy, Top-K range, agent
tiers, verification depth, opponent replies, batch policy and confidence
requirements. Profiles are versioned (Reasoning V2.1 ...); an algorithm
change ships a new profile version, never a silent semantic change.

    FAST     — small budget, Top-K 1-4, Tier 0-1 agents only.
    BALANCED — production default.
    DEEP     — more search, Top-K up to 12, Tier-2 agents, deeper
               opponent verification.
    MAX      — strongest reasonable analysis; benchmark/research only.
"""

from __future__ import annotations

REASONING_PROFILE_VERSION = "2.1"

PROFILES = {
    "FAST": {
        "version": REASONING_PROFILE_VERSION,
        "time_factor": 0.4,
        "top_k_cap": 4,
        "agent_tiers": (0, 1),
        "verify_replies": 1,
        "min_confidence": "LOW",
        "batch_policy": "direct",
    },
    "BALANCED": {
        "version": REASONING_PROFILE_VERSION,
        "time_factor": 1.0,
        "top_k_cap": 8,
        "agent_tiers": (0, 1, 2),
        "verify_replies": 2,
        "min_confidence": "MEDIUM",
        "batch_policy": "direct",
    },
    "DEEP": {
        "version": REASONING_PROFILE_VERSION,
        "time_factor": 2.0,
        "top_k_cap": 12,
        "agent_tiers": (0, 1, 2),
        "verify_replies": 4,
        "min_confidence": "HIGH",
        "batch_policy": "batched",
    },
    "MAX": {
        "version": REASONING_PROFILE_VERSION,
        "time_factor": 4.0,
        "top_k_cap": 12,
        "agent_tiers": (0, 1, 2),
        "verify_replies": 4,
        "min_confidence": "HIGH",
        "batch_policy": "batched",
    },
}

DEFAULT_PROFILE = "BALANCED"


def get_profile(name: str | None) -> dict:
    key = str(name or DEFAULT_PROFILE).upper()
    if key not in PROFILES:
        raise ValueError(f"unknown reasoning profile {name!r} "
                         f"(FAST/BALANCED/DEEP/MAX)")
    return dict(PROFILES[key])


def describe() -> dict:
    return {"profile_version": REASONING_PROFILE_VERSION,
            "profiles": {k: dict(v) for k, v in PROFILES.items()},
            "default": DEFAULT_PROFILE}
