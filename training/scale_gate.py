"""Capacity scale gate (§32-35, §111): formal V13 -> V14 decision.

Not a champion gate — a SIZE gate. Verdicts: PASS (V14 AUTHORIZED),
CONDITIONAL_PASS (V14 as rapid capacity experiment only), FAIL
(V14 stays BLOCKED).

Inputs (all measured, never invented):
  * best_step / total_steps (early-generalization-collapse check §22)
  * val/holdout/policy/value deltas vs previous attempt
  * micro-arena W/L/D + sample size (CI-aware, §92)
  * capacity utilization status (§35-37): STARVED / LOW / HEALTHY / SATURATED
"""

from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def utilization_status(val_curve: list[float], density_per_million: float,
                       exposure: float) -> dict:
    """STARVED: val collapses immediately + tiny density/exposure.
    HEALTHY: val improves beyond early stage. LOW/SATURATED in between."""
    if not val_curve:
        return {"status": "UNKNOWN", "reason": "no val curve"}
    # Early-generalization-collapse: best at step 0/1 and never recovered.
    best_idx = int(min(range(len(val_curve)), key=lambda i: val_curve[i]))
    collapse = best_idx <= 1 and len(val_curve) >= 3 and \
        all(v >= val_curve[best_idx] for v in val_curve[best_idx + 1:])
    improves = any(v < val_curve[0] * 0.995 for v in val_curve[1:])
    if collapse and (density_per_million or 1e9) < 3000 and \
            (exposure or 1e9) < 0.02:
        return {"status": "STARVED", "best_idx": best_idx,
                "reason": "immediate overfit + low density/exposure"}
    if improves and not collapse:
        return {"status": "HEALTHY", "best_idx": best_idx,
                "reason": "val improves beyond early stage"}
    if collapse:
        return {"status": "LOW", "best_idx": best_idx,
                "reason": "early collapse without starvation profile"}
    return {"status": "SATURATED", "best_idx": best_idx,
            "reason": "flat curves, no collapse, no gain"}


def arena_ci(w: int, d: int, l: int) -> dict:
    """Wilson-ish CI on raw win rate; tiny samples stay inconclusive."""
    n = w + d + l
    if n == 0:
        return {"n": 0, "win_rate": None, "ci95": None,
                "conclusive": False}
    p = w / n
    z = 1.96
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"n": n, "win_rate": round(p, 3),
            "ci95": [round(max(0.0, center - half), 3),
                     round(min(1.0, center + half), 3)],
            "chess_score": round((w + 0.5 * d) / n, 3),
            "conclusive": n >= 20}


def scale_gate(evidence: dict) -> dict:
    """evidence keys: val_curve, density_per_million, exposure,
    val_delta (new-old, negative=better), holdout_delta, policy_delta
    (new-old top1, positive=better), arena {w,d,l} vs previous attempt,
    catastrophic (bool), regression_ci_proven (bool)."""
    util = utilization_status(evidence.get("val_curve", []),
                              evidence.get("density_per_million", 0),
                              evidence.get("exposure", 0))
    arena = arena_ci(**evidence.get("arena", {"w": 0, "d": 0, "l": 0}))
    fails: list[str] = []
    if evidence.get("catastrophic"):
        fails.append("catastrophic regression (illegal/crash/collapse)")
    if util["status"] == "STARVED":
        fails.append("capacity STARVED (early collapse + low density)")
    if (evidence.get("val_delta") or 0) > 0.02:
        fails.append(f"val regressed {evidence['val_delta']:+.4f}")
    if (evidence.get("policy_delta") or 0) < -0.02:
        fails.append(f"policy top1 regressed {evidence['policy_delta']:+.4f}")
    if fails:
        return {"verdict": "FAIL", "utilization": util, "arena": arena,
                "reasons": fails, "v14": "BLOCKED"}
    # Strength signal: no CI-proven regression + any quality gain.
    quality_gain = (evidence.get("val_delta") or 0) < -0.002 or \
        (evidence.get("holdout_delta") or 0) < -0.002 or \
        (evidence.get("policy_delta") or 0) > 0.005
    no_proven_regression = not evidence.get("regression_ci_proven", False)
    healthy = util["status"] in ("HEALTHY", "SATURATED")
    if quality_gain and no_proven_regression and healthy:
        return {"verdict": "PASS", "utilization": util, "arena": arena,
                "reasons": ["training healthy + measurable quality gain"],
                "v14": "AUTHORIZED"}
    return {"verdict": "CONDITIONAL_PASS", "utilization": util,
            "arena": arena,
            "reasons": ["offline gain without conclusive arena "
                        "(V14 as rapid capacity experiment only)"]
            if quality_gain else ["inconclusive: small sample, no collapse"],
            "v14": "AUTHORIZED_RAPID_ONLY" if quality_gain else "BLOCKED"}


GATE_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "reports", "scale_gate_v13_v14.json")


def evaluate_current() -> dict:
    """Gate inputs from the measured V13-a01/a02 evidence."""
    ev = {
        # a02 val curve (6 epochs): best idx 0, then rising.
        "val_curve": [1.213323, 1.244489, 1.230408, 1.252216, 1.28179,
                      1.290764],
        "density_per_million": 1004.0,
        "exposure": 0.0048,
        # a02 vs a01: val -0.0083 (tiny gain), policy unknown (no suite).
        "val_delta": 1.213323 - 1.221564,
        "holdout_delta": 1.211355 - 1.231467,
        "policy_delta": 0.0,
        # a02 vs a01 micro-arena: 0-7-3.
        "arena": {"w": 0, "d": 7, "l": 3},
        "catastrophic": False,
        "regression_ci_proven": False,  # n=10, inconclusive by design
    }
    rep = {"evidence": ev, **scale_gate(ev)}
    os.makedirs(os.path.dirname(GATE_PATH), exist_ok=True)
    with open(GATE_PATH, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return rep


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate-current", action="store_true")
    ap.add_argument("--out", default=GATE_PATH)
    args = ap.parse_args(argv)
    rep = evaluate_current()
    if args.out != GATE_PATH:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    print(json.dumps({k: v for k, v in rep.items()
                      if k != "evidence"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
