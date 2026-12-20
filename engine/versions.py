"""Subsystem versions — every component carries its own version identifier.

Bumped ONLY when the subsystem really changes.
Reports and matches stamp these so any result is attributable.
"""

from __future__ import annotations

VERSIONS = {
    "model_version": None,          # per-checkpoint, not global
    "architecture_version": "gen-v10.1",
    "engine_version": "2.1",        # ThinkingEngineRouter + pipeline
    "search_version": "8.3",        # search + move_guard + v8_deep
    "reasoning_version": "2.1",     # ReasoningEngine V2 (+profiles)
    "council_version": "2.1",       # MoveCouncil + agent pack routing
    "agent_pack_version": "2.1",    # specialists.py set
    "autoplay_version": "2.2",      # + status file + per-ply search telem
    "vision_version": "1.4",        # screen_vision + observer
    "training_pipeline_version": "10.4",
    "teacher_pipeline_version": "1.1",  # tiers + DEGRADED flag
    "prompt_pack_version": "v1",
    "knowledge_schema_version": "1",
    "model_lab_version": "2",      # + W/L/D + Elo delta + index V1
    "benchmark_suite_version": "2",  # tools/model_perf.py BENCH_SUITE_VERSION
    "match_format_version": "2",    # Match History Store schema
}


def get(name: str):
    return VERSIONS.get(name)


def snapshot() -> dict:
    """Stampable version block for reports and matches."""
    return dict(VERSIONS)
