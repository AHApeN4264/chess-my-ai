"""Honest strength gate + model registry for promotion decisions.

Contract (this is the module that decides what `best.pt` is):

1. A candidate is NEVER promoted because its validation loss improved.
   Promotion requires a real head-to-head result plus regression checks.
2. `best.pt` is a promoted SNAPSHOT of the model that actually won, with
   full provenance (parent, teacher, dataset id, Elo, tournament record).
3. Nothing is decided by filename. `v8` means nothing; only measured
   results and recorded ancestry mean anything.
4. The gate refuses to call a result final on a tiny sample: it reports the
   Wilson interval and an Elo estimate with a confidence interval, and it
   fails the "practically equal" case unless an extra match is run.
5. Every decision is written to a ledger so the reason for a promotion or
   rejection can always be read back.

The module is deliberately free of torch/chess imports so it can be unit
tested with synthetic match results.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict

Z95 = 1.96


# --------------------------------------------------------------------------
# Statistics (kept self-contained and explicit so both metrics.py and this
# module can be checked against each other)
# --------------------------------------------------------------------------

def score_of(wins: int, draws: int, losses: int) -> float:
    n = wins + draws + losses
    return (wins + 0.5 * draws) / n if n else 0.5


def winrate_of(wins: int, draws: int, losses: int) -> float:
    n = wins + draws + losses
    return wins / n if n else 0.0


def elo_from_score(score: float) -> float:
    s = min(0.999, max(0.000001, float(score)))
    return 400.0 * math.log10(s / (1.0 - s))


def wilson(num: float, n: int, z: float = Z95):
    if n <= 0:
        return 0.0, 1.0
    p = num / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - m) / d), min(1.0, (c + m) / d)


def elo_ci(wins: int, draws: int, losses: int, z: float = Z95):
    n = wins + draws + losses
    if n == 0:
        return {"elo": 0.0, "lo": 0.0, "hi": 0.0}
    s = score_of(wins, draws, losses)
    sc = min(0.999, max(0.000001, s))
    deriv = 400.0 / (math.log(10) * sc * (1.0 - sc))
    se = math.sqrt(max(1e-12, sc * (1.0 - sc) / n))
    half = z * deriv * se
    return {"elo": elo_from_score(s), "lo": elo_from_score(s) - half,
            "hi": elo_from_score(s) + half}


# --------------------------------------------------------------------------
# Gate configuration and result
# --------------------------------------------------------------------------

# Version-promotion rules live in training/version_policy.py — the ONE source
# of truth. This module re-exports them so legacy importers keep working, but
# new promotion code must import training.version_policy directly.
# NOTE: WIN_RATE_THRESHOLD here is the RAW version-promotion threshold
# (wins/valid >= 0.70). Adjudication/conversion thresholds elsewhere
# (engine/fasteval, e.g. 0.90) are unrelated and MUST NOT be changed.
from training.version_policy import (
    PROMOTION_WIN_RATE_THRESHOLD,
    STAGES as _VP_STAGES,
    STAGE_A_MIN_GAMES,
    STAGE_B_MIN_GAMES,
    STAGE_C_MIN_GAMES,
    STAGE_FINAL_MIN_GAMES,
    version_verdict,
)

WIN_RATE_THRESHOLD = PROMOTION_WIN_RATE_THRESHOLD
# Legacy alias: some tools import WIN_RATE_THRESHOLD meaning "promotion wins".
VERSION_WIN_RATE_THRESHOLD = PROMOTION_WIN_RATE_THRESHOLD
STAGES: dict = dict(_VP_STAGES)


def stage_for(games_done: int) -> str:
    """Highest stage whose requirement is met by `games_done`."""
    cur = "A"
    for name in ("A", "B", "C", "FINAL"):
        if games_done >= STAGES[name]:
            cur = name
    return cur


def required_wins(min_games: int, threshold: float = WIN_RATE_THRESHOLD) -> int:
    import math as _m
    return int(_m.ceil(float(min_games) * float(threshold)))


@dataclass
class GateConfig:
    # Minimum decisive game count before a result is even considered.
    # Default None -> resolved from `stage` (single source of truth).
    min_games: int | None = None
    # Promotion stage this config enforces ("A"/"B"/"C"/"FINAL").
    stage: str = "A"
    # Extra match is forced when the score is inside this band around 0.5.
    equal_band: float = 0.03
    # Reject when the candidate's score interval is clearly below the
    # baseline's (upper bound still under `reject_ceiling`).
    reject_score: float = 0.50
    # How far below baseline a regression metric may fall before failing.
    regression_tol: float = 0.02
    # Composite weights (traffic §LII). Primary term is real game strength.
    weights: dict = field(default_factory=lambda: {
        "tournament": 0.50,
        "tactical": 0.20,
        "unseen": 0.10,
        "conversion": 0.10,
        "calibration": 0.10,
    })
    # Extra match size when the first result is inconclusive.
    tiebreak_games: int = 400

    def __post_init__(self):
        # Single source of truth: stage -> min_games. An explicit
        # min_games still wins (backwards compatible with callers that
        # pass min_games=200), but new code must pass stage=....
        if self.min_games is None:
            self.min_games = int(STAGES.get(str(self.stage).upper(),
                                            STAGE_A_MIN_GAMES))
        self.stage = stage_for(int(self.min_games))
        self.min_games = int(self.min_games)


def for_stage(stage: str, **overrides) -> GateConfig:
    """Build the canonical config for a promotion stage."""
    name = str(stage).upper()
    if name not in STAGES:
        raise ValueError(f"unknown gate stage: {stage!r} "
                         f"(expected one of {sorted(STAGES)})")
    cfg = GateConfig(stage=name, min_games=int(STAGES[name]))
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.__post_init__()
    return cfg


@dataclass
class GateDecision:
    promote: bool
    reason: str
    score: float
    elo: float
    elo_lo: float
    elo_hi: float
    games: int
    composite: float
    verdicts: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)


def composite_score(metrics: dict, weights: dict | None = None) -> float:
    """Weighted composite of 0..1 metrics (traffic §LII).

    Missing metrics contribute 0. The primary weight is always on real
    tournament strength, so a candidate cannot pass on secondary metrics
    while being weaker at chess.
    """
    w = weights or GateConfig().weights
    return round(sum(float(metrics.get(k, 0.0)) * float(w.get(k, 0.0))
                     for k in w), 6)


def evaluate_gate(match: dict, baseline_match: dict | None = None,
                  regressions: dict | None = None,
                  metrics: dict | None = None,
                  cfg: GateConfig | None = None) -> GateDecision:
    """Decide whether `match` (candidate vs best) justifies promotion.

    match: {"wins": int, "draws": int, "losses": int, ...}
    baseline_match: optional previous candidate-vs-best match for comparison
    regressions: {"tactical": delta, "unseen": delta, "conversion": delta}
                 (each in 0..1 score units; negative = regression)
    metrics: 0..1 composite inputs; defaults derived from `score` where absent
    """
    cfg = cfg or GateConfig()
    wins = int(match.get("wins", 0))
    draws = int(match.get("draws", 0))
    losses = int(match.get("losses", 0))
    n = wins + draws + losses
    verdicts = []

    if n < cfg.min_games:
        return GateDecision(
            False, f"insufficient evidence: {n} < {cfg.min_games} games",
            score_of(wins, draws, losses), 0.0, 0.0, 0.0, n, 0.0,
            ["INSUFFICIENT_SAMPLE"], {"required": cfg.min_games, "have": n})

    s = score_of(wins, draws, losses)
    ci = elo_ci(wins, draws, losses)
    wr_lo, wr_hi = wilson(wins + 0.5 * draws, n)

    # --- primary criterion: real game strength ---------------------------
    detail = {"score": round(s, 4), "win_rate": round(winrate_of(
        wins, draws, losses), 4), "score_ci": [round(wr_lo, 4),
                                               round(wr_hi, 4)]}

    if s < cfg.reject_score:
        verdicts.append("WEAKER_THAN_BEST")
        return GateDecision(False, f"lost/scores below {cfg.reject_score:.2f} "
                            f"(score {s:.3f}, elo {ci['elo']:+.0f})",
                            s, ci["elo"], ci["lo"], ci["hi"], n,
                            composite_score(metrics or {}), verdicts, detail)

    if abs(s - 0.5) <= cfg.equal_band:
        verdicts.append("PRACTICALLY_EQUAL")
        return GateDecision(False, f"practically equal (score {s:.3f} inside "
                            f"+-{cfg.equal_band:.2f}); run a tiebreak match",
                            s, ci["elo"], ci["lo"], ci["hi"], n,
                            composite_score(metrics or {}), verdicts, detail)

    # --- regression checks ------------------------------------------------
    regressions = regressions or {}
    for key, delta in regressions.items():
        if float(delta) < -cfg.regression_tol:
            verdicts.append(f"REGRESSION_{key.upper()}")
    if verdicts:
        return GateDecision(False, "regression in " + ", ".join(verdicts),
                            s, ci["elo"], ci["lo"], ci["hi"], n,
                            composite_score(metrics or {}), verdicts, detail)

    # --- baseline comparison (candidate must beat the previous decision) --
    if baseline_match:
        b = score_of(int(baseline_match.get("wins", 0)),
                     int(baseline_match.get("draws", 0)),
                     int(baseline_match.get("losses", 0)))
        if s < b - cfg.equal_band:
            verdicts.append("WORSE_THAN_PREVIOUS_CANDIDATE")
            return GateDecision(False, f"score {s:.3f} worse than previous "
                                f"candidate {b:.3f}", s, ci["elo"], ci["lo"],
                                ci["hi"], n, composite_score(metrics or {}),
                                verdicts, detail)

    metrics = dict(metrics or {})
    metrics.setdefault("tournament", s)
    comp = composite_score(metrics, cfg.weights)
    verdicts.append("STRONGER")
    return GateDecision(True, f"promoted: score {s:.3f} "
                        f"(CI [{wr_lo:.3f}, {wr_hi:.3f}]), elo {ci['elo']:+.0f} "
                        f"+/-{ci['hi'] - ci['elo']:.0f}, composite {comp:.3f}",
                        s, ci["elo"], ci["lo"], ci["hi"], n, comp, verdicts,
                        detail)


def evaluate_version_gate(match: dict, stage: str = "FINAL",
                          invalid: int = 0, errors: int = 0) -> GateDecision:
    """Version-promotion decision on RAW win rate (the official rule).

    match: {"wins": int, "draws": int, "losses": int}. Draws NEVER promote a
    sub-threshold winner: 69W/31D/0L (win_rate 0.69) is FAIL, while
    70W/20D/10L (win_rate 0.70) is PASS on a FINAL-size sample.
    Only stage == "FINAL" can promote; A/B/C are screening verdicts.
    """
    wins = int(match.get("wins", 0))
    draws = int(match.get("draws", 0))
    losses = int(match.get("losses", 0))
    n = wins + draws + losses
    v = version_verdict(wins, draws, losses, invalid=invalid,
                        errors=errors, stage=stage)
    s = score_of(wins, draws, losses)
    ci = elo_ci(wins, draws, losses)
    wr_lo, wr_hi = wilson(wins, n)
    comp = composite_score({"tournament": s})
    verdicts = []
    if v["promote"]:
        verdicts.append("VERSION_PASS")
    else:
        for r in v["reasons"]:
            verdicts.append(r.split(" ")[0])
        if not verdicts:
            verdicts.append("VERSION_FAIL")
    return GateDecision(
        bool(v["promote"]),
        f"{'PASS' if v['promote'] else 'FAIL'}: "
        f"W={wins} D={draws} L={losses} win_rate={v['win_rate']:.3f} "
        f"(need >={v['threshold']:.2f}) stage={v['stage']} "
        f"valid={v['valid']}/{v['stage_min_games']}; "
        f"chess_score={v['chess_score']:.3f} (info only)",
        s, ci["elo"], ci["lo"], ci["hi"], n, comp, verdicts, v)


# --------------------------------------------------------------------------
# Ledger / registry
# --------------------------------------------------------------------------

class PromotionLedger:
    """Append-only JSONL record of every promotion decision.

    Written by the training pipeline and readable by the launcher / UI so a
    user can always see *why* the current best model is the best.
    """

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def record(self, entry: dict) -> dict:
        entry = dict(entry)
        entry.setdefault("at", time.time())
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            try:
                f.flush()
                os.fsync(f.fileno())
            except Exception:
                pass
        return entry

    def history(self, limit: int = 50) -> list:
        if not os.path.isfile(self.path):
            return []
        rows = []
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        continue
        return rows[-limit:]

    def last_promotion(self) -> dict | None:
        for e in reversed(self.history(500)):
            if e.get("decision", {}).get("promote"):
                return e
        return None
