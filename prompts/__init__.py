"""Prompt library registry: versioned offline prompts with hash provenance.

Runtime code NEVER calls an LLM. These prompts are for offline analysis
only (postmortem, curation, planning). The SHA256 of the used prompt
version is recorded into training provenance so analyses are reproducible.
"""

from __future__ import annotations

import hashlib
import json
import os

PROMPTS_DIR = os.path.join(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))), "prompts")

REGISTRY = {
    "game_postmortem": "game_postmortem_v1.txt",
    "draw_diagnosis": "draw_diagnosis_v1.txt",
    "loss_diagnosis": "loss_diagnosis_v1.txt",
    "tactical_failure": "tactical_failure_v1.txt",
    "training_plan": "training_plan_v1.txt",
    "dataset_curator": "dataset_curator_v1.txt",
    "experiment_review": "experiment_review_v1.txt",
    "model_comparison": "model_comparison_v1.txt",
}


def prompt_text(name: str) -> str:
    fn = REGISTRY.get(name)
    if not fn:
        raise KeyError(f"unknown prompt {name!r}")
    with open(os.path.join(PROMPTS_DIR, fn), encoding="utf-8") as f:
        return f.read()


def prompt_hash(name: str) -> str:
    return hashlib.sha256(prompt_text(name).encode("utf-8")).hexdigest()


def validate_output(name: str, obj: dict) -> list[str]:
    """Minimal schema check for structured JSON outputs. Returns errors."""
    required = {
        "game_postmortem": ("result_explanation", "errors",
                            "training_positions", "confidence"),
        "draw_diagnosis": ("draw_class", "cause", "training_positions"),
        "loss_diagnosis": ("losing_phase", "error_chain",
                           "training_positions"),
        "tactical_failure": ("patterns", "training_positions"),
        "training_plan": ("diagnosis", "curriculum_shift",
                          "expected_signal"),
        "dataset_curator": ("accepted", "rejected", "stats"),
        "experiment_review": ("verdict", "metric_deltas"),
        "model_comparison": ("summary", "deltas"),
    }
    errs = []
    for key in required.get(name, ()):
        if key not in obj:
            errs.append(f"missing key: {key}")
    return errs


def provenance(name: str) -> dict:
    return {"prompt": name, "file": REGISTRY[name],
            "sha256": prompt_hash(name)}
