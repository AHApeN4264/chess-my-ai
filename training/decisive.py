"""Decisive-play training helpers (§15-§19, §23-§25, §31-§35, §69-§73).

Library only — NOT a training script. Existing trainers (train_v8_*.py)
import from here; no new v9/v10 entrypoints are created.

Provides:
  * game outcome targets (1.0/0.5/0.0, STM POV) from fast-tournament rows,
  * temporal credit assignment (mate-distance progressive targets),
  * teacher top-k soft policy targets (mate-boosted),
  * contrastive pair rows (good move > tempting blunder),
  * CONVERSION_MIX sampling config with auto-boost + diversity cap.
"""
import math

# §69 minimal mix + conversion; sums to 1.0
CONVERSION_MIX = {
    "normal": 0.40, "hard": 0.15, "novel": 0.10, "gold": 0.10,
    "tactical": 0.10, "model_error": 0.10, "conversion": 0.05,
}

# §70 priority order (highest first)
PRIORITY_ORDER = ["repeated_error", "regression", "mate_miss",
                  "failed_conversion", "hard", "novel", "gold", "normal"]

PRIORITY_WEIGHT = {"repeated_error": 6.0, "regression": 5.0,
                   "mate_miss": 4.0, "failed_conversion": 3.5,
                   "hard": 3.0, "novel": 2.0, "gold": 2.0, "normal": 1.0}

# §70 diversity cap: max repeats of one position per epoch
DIVERSITY_CAP = 8


def outcome_target(result, pov_white):
    """Final-result target STM POV: 1.0 win / 0.5 draw / 0.0 loss (§16)."""
    try:
        if result == "1/2-1/2":
            return 0.5
        white_won = (result == "1-0")
        won = (white_won == bool(pov_white))
        return 1.0 if won else 0.0
    except Exception:
        return 0.5


def temporal_targets(moves_stm_values, result, pov_white, mate_plies=None):
    """Progressive winning targets along a trajectory (§17-§18).

    moves_stm_values: list of STM-POV tanh values, oldest first.
    Returns list of targets in [-1, 1]: outcome-anchored, ramping toward
    the final result; mate distance shortens the ramp (closer -> stronger).
    """
    try:
        final = outcome_target(result, pov_white) * 2.0 - 1.0
        n = len(moves_stm_values)
        if n == 0:
            return []
        span = int(mate_plies) if mate_plies else n
        span = max(1, min(n, span))
        out = []
        for i in range(n):
            ahead = n - 1 - i  # plies remaining after this position
            w = max(0.0, 1.0 - ahead / span)  # 0 far .. 1 at the end
            base = float(moves_stm_values[i])
            # blend trajectory value toward the proven outcome
            out.append((1.0 - 0.7 * w) * base + 0.7 * w * final)
        return out
    except Exception:
        return [0.0] * len(moves_stm_values or [])


def soft_topk_target(legal_flat, teacher_scores, top_k=3, mate_boost=False):
    """Soft policy distribution over legal moves (§25).

    teacher_scores: {flat_idx: score} (higher = better). Default weights
    best 0.60 / second 0.20 / third 0.10 / rest split. Forced mate gets
    a near-one-hot weight on the mating move.
    """
    try:
        flats = list(legal_flat)
        if not flats:
            return {}
        ranked = sorted(flats, key=lambda f: teacher_scores.get(f, 0.0),
                        reverse=True)
        if mate_boost and ranked:
            w = {ranked[0]: 0.92}
            rest = 0.08 / max(1, len(ranked) - 1)
            for f in ranked[1:]:
                w[f] = rest
            return w
        weights = [0.60, 0.20, 0.10]
        out = {}
        rest_n = max(0, len(ranked) - len(weights))
        assigned = weights[:len(ranked)]
        remainder = 1.0 - sum(assigned)
        if rest_n:
            rest_w = remainder / rest_n
            for i, f in enumerate(ranked):
                out[f] = weights[i] if i < len(weights) else rest_w
        else:
            # fewer moves than weights: spread the remainder uniformly
            share = remainder / max(1, len(ranked))
            for i, f in enumerate(ranked):
                out[f] = assigned[i] + share
        return out
    except Exception:
        return {}


def contrastive_rows(good_fen, good_move, bad_move, teacher_cp_good,
                     teacher_cp_bad, kind="tactic"):
    """Positive/negative pair rows for contrastive replay (§23-§24).

    Returns two dicts consumable by exporters: winner row (positive) and
    loser row (negative, same-looking idea that fails).
    """
    try:
        gap = float(teacher_cp_good) - float(teacher_cp_bad)
        return [
            {"fen": good_fen, "move": good_move, "label": 1.0,
             "kind": f"contrastive_pos_{kind}", "margin": gap},
            {"fen": good_fen, "move": bad_move, "label": 0.0,
             "kind": f"contrastive_neg_{kind}", "margin": gap},
        ]
    except Exception:
        return []


def mix_with_autoboost(base_mix=None, weakness=None, max_share=0.30):
    """§69 auto-boost: raise conversion/king_attack/sacrifice/mate shares
    where the model is weak. weakness: {category: error_rate 0..1}."""
    mix = dict(base_mix or CONVERSION_MIX)
    weakness = weakness or {}
    boost_map = {"conversion": ("conversion",),
                 "king_attack": ("tactical",), "sacrifice": ("tactical",),
                 "mate": ("gold",)}
    for cat, targets in boost_map.items():
        err = float(weakness.get(cat, 0) or 0)
        if err > 0.5:
            for t in targets:
                mix[t] = min(max_share, mix.get(t, 0.0) * (1.0 + err))
    tot = sum(mix.values()) or 1.0
    return {k: round(v / tot, 4) for k, v in mix.items()}


def capped_sample(items, cap=DIVERSITY_CAP):
    """Diversity cap (§70): same position at most `cap` times per epoch."""
    seen = {}
    out = []
    for it in items:
        key = it.get("fen", it) if isinstance(it, dict) else it
        c = seen.get(key, 0)
        if c >= cap:
            continue
        seen[key] = c + 1
        out.append(it)
    return out
