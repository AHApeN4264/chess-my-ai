"""Model Evaluation Lab — objective, evidence-only model ratings.

States: UNRATED -> BENCHMARKING -> PARTIALLY_RATED -> RATED.
Overall 0-10 is COMPUTED from measured sub-scores, never assigned:

    Playing Strength  40%   (arena win_rate/Elo vs a named baseline)
    Tactics/Mate      15%   (measurement suite: mate + tactical cats)
    Conversion        10%   (gate conversion_rate / endgame progress)
    Endgames          10%   (measurement endgame category)
    Speed             10%   (perf registry: pos/sec + p50 think latency)
    Stability         10%   (1 - crash/illegal-move rate)
    Draw Discipline    5%   (1 - bad_draw_rate from gate taxonomy)

Anti-fake rules: overall 10.0 is impossible without full samples in every
category; any critical crash/illegal caps overall at 4.0; the newest model
gets NO version bonus; thin samples show LOW confidence next to the score.
Model Lab rating NEVER replaces the promotion gate (>=70% RAW WINS).
"""

from __future__ import annotations

import json
import math
import os
import time

try:
    from config import DATA_DIR
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "data")

LAB_DIR = os.path.join(DATA_DIR, "model_lab")

WEIGHTS = {"strength": 0.40, "tactics_mate": 0.15, "conversion": 0.10,
           "endgames": 0.10, "speed": 0.10, "stability": 0.10,
           "draw_discipline": 0.05}

MIN_GAMES_RATED = 1000
MIN_GAMES_PARTIAL = 100


def _clamp(x, lo=0.0, hi=10.0):
    try:
        return max(lo, min(hi, float(x)))
    except Exception:
        return 0.0


def rate(evidence: dict) -> dict:
    """evidence keys (all optional; missing => category unscored):
    arena {games, wins, draws, losses, baseline, elo, elo_lo, elo_hi},
    measurement {scores: {cat: 0-100}, overall},
    perf {pos_per_sec, p50_think_ms},
    stability {moves, crashes, illegal_moves},
    draws {bad_draw_rate, games}.
    """
    ev = evidence or {}
    subs: dict = {}
    samples: dict = {}

    arena = ev.get("arena") or {}
    games = int(arena.get("games", 0) or 0)
    if games > 0:
        valid = (int(arena.get("wins", 0)) + int(arena.get("draws", 0))
                 + int(arena.get("losses", 0))) or games
        score = (int(arena.get("wins", 0)) + 0.5 * int(arena.get("draws", 0))) \
            / max(1, valid)
        subs["strength"] = _clamp(score * 10.0)
        samples["strength"] = games
    meas = (ev.get("measurement") or {}).get("scores", {}) or {}
    if meas:
        tm = [v for k, v in meas.items()
              if k in ("mate_detection", "tactical_correctness",
                       "forcing_move") and isinstance(v, (int, float))]
        if tm:
            subs["tactics_mate"] = _clamp(sum(tm) / len(tm) / 10.0)
            samples["tactics_mate"] = len(tm)
        if isinstance(meas.get("endgame"), (int, float)):
            subs["endgames"] = _clamp(meas["endgame"] / 10.0)
            samples["endgames"] = 1
    conv = ev.get("conversion") or {}
    if conv.get("conversion_rate") is not None:
        subs["conversion"] = _clamp(
            float(conv["conversion_rate"]) * 10.0)
        samples["conversion"] = int(conv.get("games", 0) or 0)
    perf = ev.get("perf") or {}
    if perf.get("pos_per_sec"):
        # 0-10 mapped on log scale: 1k/s -> ~3, 14k/s -> ~7, 200k/s -> 10
        import math as _m
        pps = max(1.0, float(perf["pos_per_sec"]))
        subs["speed"] = _clamp(10 * (_m.log10(pps) - 2.0) / 3.3)
        samples["speed"] = 1
    stab = ev.get("stability") or {}
    moves = int(stab.get("moves", 0) or 0)
    if moves > 0:
        bad = int(stab.get("crashes", 0) or 0) + int(
            stab.get("illegal_moves", 0) or 0)
        subs["stability"] = _clamp(10.0 * (1.0 - bad / max(1, moves)))
        samples["stability"] = moves
    draws = ev.get("draws") or {}
    if draws.get("bad_draw_rate") is not None:
        subs["draw_discipline"] = _clamp(
            10.0 * (1.0 - float(draws["bad_draw_rate"])))
        samples["draw_discipline"] = int(draws.get("games", 0) or 0)

    # state + confidence from the thinnest load-bearing evidence
    if games >= MIN_GAMES_RATED and len(subs) == len(WEIGHTS):
        state, confidence = "RATED", "HIGH"
    elif games >= MIN_GAMES_PARTIAL and len(subs) >= 4:
        state, confidence = "PARTIALLY_RATED", "MEDIUM"
    elif subs:
        state, confidence = "BENCHMARKING", "LOW"
    else:
        state, confidence = "UNRATED", "LOW"

    overall = None
    if subs:
        overall = round(sum(subs[k] * WEIGHTS[k] for k in subs
                            if k in WEIGHTS)
                        / sum(WEIGHTS[k] for k in subs if k in WEIGHTS), 2)
        # hard guards (fake-10/10 ban)
        critical = int(stab.get("crashes", 0) or 0) + int(
            stab.get("illegal_moves", 0) or 0)
        if critical > 0 and moves > 0 and critical / max(1, moves) > 0.001:
            overall = min(overall, 4.0)
        if state != "RATED":
            overall = min(overall, 9.0)  # 10.0 needs full samples
        if len(subs) < len(WEIGHTS):
            overall = min(overall, 8.0)  # missing categories cap the top

    elo = None
    try:
        if arena.get("elo") is not None:
            elo = {"estimate": float(arena["elo"]),
                   "ci_95": [float(arena.get("elo_lo", 0.0)),
                             float(arena.get("elo_hi", 0.0))],
                   "games": games,
                   "wld": [int(arena.get("wins", 0)),
                           int(arena.get("losses", 0)),
                           int(arena.get("draws", 0))]}
    except Exception:
        elo = None
    return {"state": state, "confidence": confidence,
            "overall": overall, "sub_scores": subs, "samples": samples,
            "weights": WEIGHTS, "elo": elo,
            "note": "Lab rating never replaces the >=70% promotion gate."}


def save_card(version: str, evidence: dict) -> dict:
    os.makedirs(LAB_DIR, exist_ok=True)
    card = {"version": str(version), "at": time.time(),
            "rating": rate(evidence), "evidence": evidence}
    with open(os.path.join(LAB_DIR, f"{version}.json"), "w",
              encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    return card


def load_card(version: str) -> dict | None:
    path = os.path.join(LAB_DIR, f"{version}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


IMPROVEMENT_INDEX_VERSION = "V1"


def compare(a: dict, b: dict) -> dict:
    """Category-by-category delta between two saved cards.

    Honesty rules (§22-25): head-to-head is reported as RAW WINS
    (wins/losses/draws + raw win rate), never as "X% stronger". Category
    moves are shown in percentage points (delta_pp) with the relative
    change (delta_rel, %) kept separate. Thin evidence yields
    data_status INSUFFICIENT DATA instead of a verdict.
    """
    ra, rb = (a or {}).get("rating", {}), (b or {}).get("rating", {})
    sa, sb = ra.get("sub_scores", {}), rb.get("sub_scores", {})
    sma, smb = ra.get("samples", {}), rb.get("samples", {})
    deltas = []
    for cat in WEIGHTS:
        if cat in sa and cat in sb:
            pp = round(sb[cat] - sa[cat], 2)
            try:
                rel = round(100.0 * (sb[cat] - sa[cat]) / sa[cat], 1) \
                    if sa[cat] else None
            except Exception:
                rel = None
            deltas.append({"category": cat, "a": sa[cat], "b": sb[cat],
                           "delta_pp": pp, "delta": pp, "delta_rel": rel,
                           "n_a": sma.get(cat), "n_b": smb.get(cat)})
    # head-to-head raw W/L/D from the stored Elo blocks (never "X% better")
    h2h = None
    try:
        ea, eb = ra.get("elo"), rb.get("elo")
        if ea and eb:
            h2h = {"a_wld": ea.get("wld"), "b_wld": eb.get("wld"),
                   "elo_delta": round(float(eb["estimate"])
                                      - float(ea["estimate"]), 1)}
    except Exception:
        h2h = None
    shared = len(deltas)
    data_status = "COMPLETE" if shared == len(WEIGHTS) else (
        "PARTIAL" if shared >= 4 else "INSUFFICIENT DATA")
    return {"a": (a or {}).get("version"), "b": (b or {}).get("version"),
            "a_state": ra.get("state"), "b_state": rb.get("state"),
            "a_overall": ra.get("overall"), "b_overall": rb.get("overall"),
            "deltas": deltas, "head_to_head": h2h,
            "data_status": data_status,
            "improvement_index": improvement_index(a, b)}


def improvement_index(a: dict, b: dict) -> dict:
    """Overall Improvement Index V1 (versioned, documented).

    Formula V1: weight-normalized mean of per-category RELATIVE changes
    over the categories measured for BOTH cards, i.e.
        sum(w_c * (b_c - a_c) / max(a_c, eps)) / sum(w_c).
    Reported as percent. Requires >= 4 shared categories INCLUDING
    strength; otherwise status is INSUFFICIENT DATA (never a fake 0).
    Categories listed so the reader sees exactly what moved and why.
    """
    ra, rb = (a or {}).get("rating", {}), (b or {}).get("rating", {})
    sa, sb = ra.get("sub_scores", {}), rb.get("sub_scores", {})
    shared = [c for c in WEIGHTS if c in sa and c in sb and sa[c]]
    if len(shared) < 4 or "strength" not in shared:
        return {"version": IMPROVEMENT_INDEX_VERSION, "status":
                "INSUFFICIENT DATA", "value_pct": None,
                "shared_categories": shared,
                "reason": "need >=4 shared categories incl. strength"}
    wsum = sum(WEIGHTS[c] for c in shared)
    try:
        val = 100.0 * sum(WEIGHTS[c] * (sb[c] - sa[c]) / abs(sa[c])
                          for c in shared) / wsum
    except Exception:
        return {"version": IMPROVEMENT_INDEX_VERSION, "status":
                "INSUFFICIENT DATA", "value_pct": None,
                "shared_categories": shared, "reason": "math error"}
    conf = "HIGH" if (ra.get("confidence") == "HIGH"
                      and rb.get("confidence") == "HIGH") else (
        "MEDIUM" if "MEDIUM" in (ra.get("confidence"),
                                 rb.get("confidence")) else "LOW")
    return {"version": IMPROVEMENT_INDEX_VERSION, "status": "RATED",
            "value_pct": round(val, 1), "confidence": conf,
            "shared_categories": shared}
