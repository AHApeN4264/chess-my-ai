"""Scoring: hard / surprise / teaching-value / gold / win-probability (§8, §12-13, §22)."""
import math


def _clamp01(x) -> float:
    try:
        return min(1.0, max(0.0, float(x)))
    except Exception:
        return 0.0


def _norm_cp(cp: float, scale: float = 600.0) -> float:
    try:
        return min(1.0, abs(float(cp)) / float(scale))
    except Exception:
        return 0.0


def hard_score(cp_error: float = 0.0, policy_error: float = 0.0,
               value_error: float = 0.0, novelty: float = 0.0,
               tactical: float = 0.0, king_attack: float = 0.0,
               rarity: float = 0.0, cfg=None) -> float:
    """Weighted hard-example score (§8). All inputs ~[0,1] except cp_error (cp)."""
    c = cfg
    w = (getattr(c, "w_cp_error", 0.30), getattr(c, "w_policy_error", 0.20),
         getattr(c, "w_value_error", 0.15), getattr(c, "w_novelty", 0.10),
         getattr(c, "w_tactical", 0.10), getattr(c, "w_king_attack", 0.10),
         getattr(c, "w_rarity", 0.05))
    parts = (_norm_cp(cp_error), _clamp01(policy_error), _clamp01(value_error),
             _clamp01(novelty), _clamp01(tactical), _clamp01(king_attack),
             _clamp01(rarity))
    s = sum(a * b for a, b in zip(w, parts))
    denom = sum(w) or 1.0
    return _clamp01(s / denom)


def surprise_score(model_cp: float, teacher_cp: float) -> float:
    """|model - teacher| surprise in pseudo-sigma units (§22)."""
    try:
        return abs(float(teacher_cp) - float(model_cp)) / 300.0
    except Exception:
        return 0.0


def teaching_value(tags: list, tier: str, swing_cp: float = 0.0,
                   pv_len: int = 0, mistake_fixed: bool = False) -> float:
    """How well does this sample teach a chess principle? (§13)."""
    try:
        s = 0.2
        t = set(tags or [])
        if tier in ("MATE", "MATE_IN_N", "FORCED_WIN"):
            s += 0.35
        if "SACRIFICE" in t:
            s += 0.20
        if "KING_ATTACK" in t:
            s += 0.12
        if t & {"FORK", "PIN", "SKEWER", "DISCOVERY", "DOUBLE_ATTACK"}:
            s += 0.15
        if "PROMOTION" in t:
            s += 0.10
        if abs(float(swing_cp or 0.0)) >= 200:
            s += 0.12
        if int(pv_len or 0) >= 6:
            s += 0.08
        if mistake_fixed:
            s += 0.10
        return _clamp01(s)
    except Exception:
        return 0.0


def gold_score(quality: float, rarity: float, novelty: float,
               difficulty: float, teaching: float, diversity: float) -> float:
    """Eviction-resistant gold score: quality*rarity*novelty*difficulty*... (§12)."""
    try:
        parts = [_clamp01(quality), _clamp01(rarity), _clamp01(novelty),
                 _clamp01(difficulty), _clamp01(teaching),
                 _clamp01(diversity)]
        # geometric-ish mean keeps strong+rare samples longer (§12)
        prod = 1.0
        for p in parts:
            prod *= (0.15 + 0.85 * p)
        return _clamp01(prod ** (1.0 / len(parts)) * 1.35)
    except Exception:
        return 0.0


def eval_swing(before_cp: float, after_cp: float) -> float:
    """Signed evaluation swing in cp (STM-relative delta)."""
    try:
        return float(after_cp) - float(before_cp)
    except Exception:
        return 0.0


def knowledge_score(recognition: float, accuracy: float, generalization: float,
                    conversion: float, stability: float, cfg=None) -> float:
    """Per-pattern knowledge score (§32)."""
    c = cfg
    w = (getattr(c, "w_recognition", 0.30), getattr(c, "w_accuracy", 0.25),
         getattr(c, "w_generalization", 0.20),
         getattr(c, "w_conversion", 0.15), getattr(c, "w_stability", 0.10))
    parts = (_clamp01(recognition), _clamp01(accuracy),
             _clamp01(generalization), _clamp01(conversion),
             _clamp01(stability))
    denom = sum(w) or 1.0
    return _clamp01(sum(a * b for a, b in zip(w, parts)) / denom)
