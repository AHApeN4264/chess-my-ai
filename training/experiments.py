"""Experiment registry: every configuration change is recorded with
hypothesis/baseline/metrics/decision, and the evolution loop consults it
so a proven-failed configuration is never repeated without new reason.

Storage: data/experiments/<name>.json (one file per experiment).
"""

from __future__ import annotations

import hashlib
import json
import os
import time

try:
    from config import DATA_DIR
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "data")

EXP_DIR = os.path.join(DATA_DIR, "experiments")


def config_fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def record(name: str, hypothesis: str, baseline: str, change: dict,
           config: dict, seed: int, hardware: dict,
           metrics_before: dict, metrics_after: dict, result: str,
           decision: str) -> dict:
    os.makedirs(EXP_DIR, exist_ok=True)
    rec = {"name": name, "hypothesis": hypothesis, "baseline": baseline,
           "change": change, "config": config,
           "config_fingerprint": config_fingerprint(config),
           "seed": seed, "hardware": hardware,
           "metrics_before": metrics_before, "metrics_after": metrics_after,
           "result": result, "decision": decision, "at": time.time()}
    path = os.path.join(EXP_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    return rec


def list_all() -> list[dict]:
    out = []
    if not os.path.isdir(EXP_DIR):
        return out
    for fn in sorted(os.listdir(EXP_DIR)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(EXP_DIR, fn), encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception:
            continue
    return out


def known_failed(config: dict) -> dict | None:
    """Return the failed experiment matching this config, if any."""
    fp = config_fingerprint(config)
    for rec in list_all():
        if rec.get("config_fingerprint") == fp and \
                str(rec.get("result", "")).lower() in (
                    "fail", "failed", "regressed"):
            return rec
    return None
