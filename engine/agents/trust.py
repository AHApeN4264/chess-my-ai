"""Formal agent trust system (§4-6): EXPERIMENTAL / PROBATION / TRUSTED /
RESTRICTED / DISABLED. Trust is EARNED from measured evidence only —
never assigned manually (§5).

Thresholds (TRUSTED): sample>=50 interventions, precision>=0.60,
false_veto_rate<=0.10, net_move_quality>0, latency within budget share.
Persisted to data/agent_trust.json. Council consults it to gate agents.
"""
import json
import os
import time

EXPERIMENTAL = "EXPERIMENTAL"
PROBATION = "PROBATION"
TRUSTED = "TRUSTED"
RESTRICTED = "RESTRICTED"
DISABLED = "DISABLED"

TRUSTED_MIN_SAMPLE = 50
TRUSTED_MIN_PRECISION = 0.60
TRUSTED_MAX_FALSE_VETO = 0.10

# §61-62 trust by agent type: high-impact veto agents need bigger samples
# and higher precision. Strategic/advisory agents can never hard-veto (§64).
TYPE_POLICY = {
    # agent: (min_sample, min_precision, max_false_veto, advisory_only)
    "mate": (100, 0.90, 0.05, False),
    "blunder": (100, 0.80, 0.08, False),
    "tactical": (100, 0.75, 0.10, False),
    "legality": (20, 0.95, 0.02, False),
    "opponent": (50, 0.60, 0.10, False),
    "draw_guard": (50, 0.60, 0.10, False),
    "conversion": (50, 0.60, 0.15, False),
    "defense": (50, 0.60, 0.15, False),
    "consistency": (50, 0.55, 0.20, False),
    "repetition": (50, 0.60, 0.10, False),
    "endgame": (50, 0.55, 0.20, False),
    "king_safety": (50, 0.60, 0.15, False),
    "strategic": (50, 0.55, 0.20, True),
    "pawn": (50, 0.55, 0.20, True),
    "consistency": (50, 0.55, 0.20, True),
    "time_manager": (10, 0.50, 0.50, True),
}

# §63 trusted hard veto categories: only proven critical veto reasons.
# Anything else vetoed is recorded but must not decide alone.
HARD_VETO_PREFIXES = ("legality:", "mate:allows_mate_in_1",
                      "blunder:forced_mate")

def _default_trust_path():
    try:
        from config import DATA_DIR
        return os.path.join(DATA_DIR, "agent_trust.json")
    except Exception:
        # engine/agents/trust.py -> project root is 3 levels up
        return os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))),
            "data", "agent_trust.json")


_TRUST_PATH = _default_trust_path()


def _load():
    try:
        with open(_TRUST_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"agents": {}, "updated_at": 0.0}


def _save(db):
    db["updated_at"] = time.time()
    tmp = _TRUST_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=1)
    os.replace(tmp, _TRUST_PATH)


def record(agent, correct, latency_ms=0.0, score_delta=0.0, veto=False,
           false_veto=False):
    """Record one verified intervention outcome."""
    db = _load()
    a = db["agents"].setdefault(agent, {
        "interventions": 0, "correct": 0, "incorrect": 0,
        "vetoes": 0, "false_vetoes": 0, "latency_ms_total": 0.0,
        "score_delta_total": 0.0, "state": EXPERIMENTAL,
        "transitions": []})
    a["interventions"] += 1
    a["correct"] += 1 if correct else 0
    a["incorrect"] += 0 if correct else 1
    a["vetoes"] += 1 if veto else 0
    a["false_vetoes"] += 1 if false_veto else 0
    a["latency_ms_total"] += float(latency_ms or 0.0)
    a["score_delta_total"] += float(score_delta or 0.0)
    _save(db)


def scorecard(agent):
    """§6 scorecard for one agent (zeros when no evidence)."""
    a = _load()["agents"].get(agent, {})
    n = int(a.get("interventions", 0) or 0)
    v = int(a.get("vetoes", 0) or 0)
    fv = int(a.get("false_vetoes", 0) or 0)
    cor = int(a.get("correct", 0) or 0)
    lat = float(a.get("latency_ms_total", 0.0) or 0.0)
    sd = float(a.get("score_delta_total", 0.0) or 0.0)
    return {
        "agent": agent, "state": a.get("state", EXPERIMENTAL),
        "sample": n, "interventions": n,
        "correct": cor, "incorrect": n - cor,
        "precision": round(cor / max(1, n), 3),
        "false_positive_rate": round(fv / max(1, v), 3) if v else 0.0,
        "vetoes": v, "false_vetoes": fv,
        "avg_score_improvement": round(sd / max(1, n), 1),
        "avg_latency_ms": round(lat / max(1, n), 2),
        "net_value": round(sd - lat * 0.1, 1),
    }


def all_scorecards():
    return {name: scorecard(name) for name in _load()["agents"]}


def type_policy(agent):
    return TYPE_POLICY.get(agent, (TRUSTED_MIN_SAMPLE,
                                   TRUSTED_MIN_PRECISION,
                                   TRUSTED_MAX_FALSE_VETO, False))


def transition(agent):
    """Recompute trust state from evidence. Returns (old, new)."""
    db = _load()
    a = db["agents"].get(agent)
    if a is None:
        return EXPERIMENTAL, EXPERIMENTAL
    old = a.get("state", EXPERIMENTAL)
    sc = scorecard(agent)
    min_n, min_p, max_fv, _adv = type_policy(agent)
    if old == DISABLED:
        new = DISABLED  # manual safety latch: never auto-leaves DISABLED
    elif sc["sample"] < min_n:
        new = EXPERIMENTAL if sc["sample"] < 10 else PROBATION
    elif sc["precision"] >= min_p \
            and sc["false_positive_rate"] <= max_fv \
            and sc["net_value"] > 0:
        new = TRUSTED
    elif sc["precision"] < 0.35 or sc["false_positive_rate"] > 0.30:
        new = RESTRICTED
    else:
        new = PROBATION
    if new != old:
        a["state"] = new
        a.setdefault("transitions", []).append(
            {"at": time.time(), "from": old, "to": new,
             "sample": sc["sample"], "precision": sc["precision"]})
        _save(db)
    return old, new


def get_state(agent):
    return _load()["agents"].get(agent, {}).get("state", EXPERIMENTAL)


def reset(agent=None):
    db = _load()
    if agent is None:
        db = {"agents": {}, "updated_at": time.time()}
    else:
        db["agents"].pop(agent, None)
    _save(db)
