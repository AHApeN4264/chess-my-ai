"""Evaluation metrics: Elo/CI, calibration, gaps, categories, regression (§13-§18, §23-§28, §31-§32)."""
import math

Z95 = 1.96


def elo_from_score(score, floor=-4000.0, cap=4000.0):
    s = min(0.999999, max(0.000001, float(score)))
    return max(floor, min(cap, 400.0 * math.log10(s / (1.0 - s))))


def elo_duel(wins, draws, losses):
    """Elo estimate of A vs B + 95% CI via score SE. Returns dict."""
    n = wins + draws + losses
    if n == 0:
        return {"elo": 0.0, "lo": 0.0, "hi": 0.0, "score": 0.5, "n": 0}
    score = (wins + 0.5 * draws) / n
    elo = elo_from_score(score)
    # delta method: dElo/dscore = 400 / (ln10 * s * (1-s))
    s = min(0.999999, max(0.000001, score))
    deriv = 400.0 / (math.log(10) * s * (1.0 - s))
    se_score = math.sqrt(max(1e-12, s * (1.0 - s) / n))
    half = Z95 * deriv * se_score
    return {"elo": round(elo, 1), "lo": round(elo - half, 1),
            "hi": round(elo + half, 1), "score": round(score, 4), "n": n,
            "wins": wins, "draws": draws, "losses": losses}


def wilson(score_num, n, z=Z95):
    """Wilson 95% interval for a rate. Returns (lo, hi)."""
    if n <= 0:
        return 0.0, 0.0
    p = score_num / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - m) / d), min(1.0, (c + m) / d)


def winrate_stats(wins, draws, losses):
    n = wins + draws + losses
    wr = (wins + 0.5 * draws) / n if n else 0.0
    lo, hi = wilson(wins + 0.5 * draws, n)
    return {"win_rate": round(wr * 100, 2),
            "win_rate_ci": [round(lo * 100, 2), round(hi * 100, 2)],
            "loss_rate": round(losses / n * 100, 2) if n else 0.0,
            "draw_rate": round(draws / n * 100, 2) if n else 0.0, "n": n}


def accuracy_stats(correct, total):
    lo, hi = wilson(correct, total)
    return {"acc": round(correct / total * 100, 2) if total else 0.0,
            "ci": [round(lo * 100, 2), round(hi * 100, 2)], "n": total}


def ece_brier(confidences, correctness):
    """Expected Calibration Error + Brier score (§27)."""
    pairs = [(float(c), 1.0 if ok else 0.0) for c, ok in
             zip(confidences, correctness)]
    if not pairs:
        return {"ece": 0.0, "brier": 0.0, "n": 0}
    brier = sum((c - y) ** 2 for c, y in pairs) / len(pairs)
    buckets = [[] for _ in range(5)]
    for c, y in pairs:
        buckets[min(4, int(c * 5))].append((c, y))
    ece = 0.0
    for b in buckets:
        if b:
            mc = sum(c for c, _ in b) / len(b)
            my = sum(y for _, y in b) / len(b)
            ece += len(b) / len(pairs) * abs(mc - my)
    return {"ece": round(ece, 4), "brier": round(brier, 4), "n": len(pairs)}


def confidence_buckets(confidences, correctness):
    """Per-bucket accuracy for 0-20/.../80-100 (§28)."""
    names = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    out = []
    for i, name in enumerate(names):
        idx = [j for j, c in enumerate(confidences)
               if min(4, int(float(c) * 5)) == i]
        acc = (sum(1 for j in idx if correctness[j]) / len(idx)
               if idx else 0.0)
        out.append({"bucket": name, "n": len(idx),
                    "accuracy": round(acc * 100, 2)})
    return out


def generalization_gap(known_score, unknown_score):
    return round(float(known_score) - float(unknown_score), 2)


def classify_regression(old, new):
    """§31 verdict from old/new tier dicts with win_rate keys."""
    msgs = []
    d_all = new.get("overall", 0) - old.get("overall", 0)
    d_k = new.get("known", 0) - old.get("known", 0)
    d_u = new.get("unknown", 0) - old.get("unknown", 0)
    d_h = new.get("unknown_hard", 0) - old.get("unknown_hard", 0)
    if d_all > 0 and d_u >= 0 and d_h >= 0 and d_k >= 0:
        msgs.append("GLOBAL_IMPROVEMENT")
    if d_all > 0 and d_u < -1.0:
        msgs.append("GENERALIZATION_REGRESSION")
    if d_k > 1.0 and d_u < -2.0 and d_h < -2.0:
        msgs.append("POSSIBLE_OVERFITTING")
    if d_k < -1.0 and d_u > 1.0:
        msgs.append("POSSIBLE_DISTRIBUTION_SHIFT_OR_TRAINING_REGRESSION")
    if not msgs:
        msgs.append("NONE")
    return {"verdicts": msgs,
            "delta": {"overall": round(d_all, 2), "known": round(d_k, 2),
                      "unknown": round(d_u, 2), "unknown_hard": round(d_h, 2)}}


# acceptance gate weights (§32): overall/known/unknown/unknown_hard
GATE_WEIGHTS = {"overall": 0.25, "known": 0.20, "unknown": 0.30,
                "unknown_hard": 0.25}


def decisive_play_score(decisive_rate, conversion_rate, mate_acc,
                        bad_draw_rate, loop_rate):
    """Decisive-play score 0..100 (§27). Rewards finishing + conversion,
    penalizes bad draws and loops. Does NOT reward mere risk-taking:
    losses lower decisive_rate itself."""
    try:
        s = (0.35 * float(decisive_rate)
             + 0.30 * float(conversion_rate)
             + 0.20 * float(mate_acc)
             - 0.10 * float(bad_draw_rate)
             - 0.05 * float(loop_rate))
        return round(max(0.0, min(100.0, s)), 2)
    except Exception:
        return 0.0


def win_before_buckets(wins_by_plies):
    """Share of wins finished before 40/60/80/120/max plies (§11).

    wins_by_plies: iterable of plies for decisive WON games (A wins)."""
    try:
        xs = sorted(int(p) for p in wins_by_plies)
        n = len(xs)
        if not n:
            return {"n": 0, "before_40": 0.0, "before_60": 0.0,
                    "before_80": 0.0, "before_120": 0.0,
                    "before_max": 100.0}
        import bisect
        return {"n": n,
                "before_40": round(bisect.bisect_left(xs, 40) / n * 100, 2),
                "before_60": round(bisect.bisect_left(xs, 60) / n * 100, 2),
                "before_80": round(bisect.bisect_left(xs, 80) / n * 100, 2),
                "before_120": round(bisect.bisect_left(xs, 120) / n * 100,
                                    2),
                "before_max": 100.0}
    except Exception:
        return {"n": 0, "before_40": 0.0, "before_60": 0.0,
                "before_80": 0.0, "before_120": 0.0, "before_max": 100.0}


def promotion_gate(new, old, tol=1.0):
    """v2 gate (§50): overall/unknown/unknown-hard/conversion/mate must not
    drop beyond tol. Returns (pass: bool, failures: list)."""
    keys = ("overall", "unknown", "unknown-hard", "conversion", "mate")
    fails = []
    try:
        for k in keys:
            if float(new.get(k, 0)) < float(old.get(k, 0)) - float(tol):
                fails.append(k)
    except Exception:
        pass
    return (len(fails) == 0), fails


def acceptance_score(tier_winrates, weights=None):
    w = weights or GATE_WEIGHTS
    return round(sum(tier_winrates.get(k, 0) * w.get(k, 0) for k in w), 2)


def understanding_score(comp):
    """Chess Understanding Score + components (§42). comp: dict of 0-100."""
    keys = ["recognition", "generalization", "reasoning", "tactics",
            "king_attack", "conversion", "endgame", "mate", "calibration"]
    vals = [max(0.0, min(100.0, float(comp.get(k, 0)))) for k in keys]
    return {"components": dict(zip(keys, [round(v, 2) for v in vals])),
            "score": round(sum(vals) / len(vals), 2)}
