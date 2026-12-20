"""Internal ELO rating + opponent calibration ledger for screen autoplay.

Tracks our own rating across series games, estimates each opponent's ELO
from the in-game strength model, applies standard ELO updates, and keeps
misclassification counters (predicted-weak-but-lost upsets vs predicted-
strong-but-actually-weak overestimates) with penalties. The penalties feed
an auto-tuned fast-lane threshold so difficulty calibration improves itself.

File: data/autoplay/inner_elo.json (atomic tmp+replace writes; the GUI
polls it, the player updates it live + at game end).
"""
from __future__ import annotations

import json
import functools
import threading
import math
import os
import tempfile
import time
from pathlib import Path

START_RATING = 1500.0
K_PROVISIONAL = 40  # first 30 games
K_ESTABLISHED = 24
K_MIN = 12  # floor for dynamic K when confidence is high
WEAK_LABEL_MAX_S = 0.40
DEFAULT_FAST_THRESHOLD = 0.65
ELO_LEDGER_NAME = "inner_elo.log"
ELO_LEDGER_MAX_BYTES = 2_000_000
ELO_LEDGER_KEEP_LINES = 20000
# Whole-game estimator tuning (all in ELO units unless noted).
PRIOR_STRENGTH = 0.35  # shrinkage target when a game has few samples
PRIOR_WEIGHT = 0.30  # weight of the prior vs game signals (before sample scaling)
MAX_HISTORY = 50
ELO_MIN = 300.0
ELO_MAX = 2900.0


_STATE_UPDATE_LOCK = threading.RLock()


def _serialized_state_update(function):
    @functools.wraps(function)
    def serialized(*args, **kwargs):
        with _STATE_UPDATE_LOCK:
            return function(*args, **kwargs)
    return serialized


def _path(data_dir=None) -> Path:
    if data_dir is not None:
        return Path(data_dir) / "inner_elo.json"
    try:
        base = Path(__file__).resolve().parent / "data" / "autoplay"
    except Exception:
        base = Path("data") / "autoplay"
    base = Path(os.environ.get("CHESS_ELO_DIR") or base)
    return base / "inner_elo.json"


def elo_log_path(data_dir=None) -> Path:
    return _path(data_dir).parent / ELO_LEDGER_NAME


def _rotate_ledger(path: Path) -> None:
    try:
        if not path.exists() or path.stat().st_size <= ELO_LEDGER_MAX_BYTES:
            return
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = lines[-ELO_LEDGER_KEEP_LINES:]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(tail) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def _append_ledger(block: str, data_dir=None) -> None:
    try:
        path = (elo_log_path(data_dir) if data_dir is not None
                else elo_log_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        _rotate_ledger(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(block + "\n")
    except Exception:
        pass


def _defaults() -> dict:
    return {
        "rating": float(START_RATING),
        "games": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "last_delta": 0.0,
        "last_opp_elo": None,
        "last_result": None,
        "last_score": None,
        "last_confidence": None,
        "upsets": 0,
        "upset_penalties": 0,
        "overestimates": 0,
        "over_penalties": 0,
        "fast_threshold": float(DEFAULT_FAST_THRESHOLD),
        "opp_elo_ema": None,
        "opp_elo_samples": 0,
        "rd": 350.0,
        "history": [],
        "processed_game_keys": [],
        "live": {"S": 0.35, "opp_elo": None, "seen": 0},
    }


def load_state(data_dir=None) -> dict:
    st = _defaults()
    try:
        p = _path(data_dir) if data_dir is not None else _path()
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                for k, v in d.items():
                    if k in st:
                        st[k] = v
                if not isinstance(st.get("history"), list):
                    st["history"] = []
                if not isinstance(st.get("live"), dict):
                    st["live"] = {"S": 0.35, "opp_elo": None, "seen": 0}
    except Exception:
        pass
    return st


def _save(st: dict, data_dir=None) -> bool:
    temporary_path = None
    try:
        destination = _path(data_dir) if data_dir is not None else _path()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=destination.name + ".", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(st, stream, ensure_ascii=False)
        for attempt in range(4):
            try:
                os.replace(temporary_path, destination)
                temporary_path = None
                return True
            except OSError:
                time.sleep(0.01 * (2 ** attempt))
    except Exception:
        pass
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    return False


def aggregate_game_signals(*, seen: int = 0,
                           swings: "list | tuple | None" = None,
                           ponder_hits: float = 0.0,
                           reply_times: "list | tuple | None" = None,
                           plies: int = 0,
                           ema_gift: float = 0.0,
                           gift_samples: int = 0,
                           ponder_samples: int | None = None) -> dict:








    try:
        sw = [float(x) for x in (swings or [])]
    except Exception:
        sw = []
    try:
        times = [float(x) for x in (reply_times or []) if float(x) > 0]
    except Exception:
        times = []
    n = len(sw)
    try:
        seen_n = max(int(seen or 0), n)
    except Exception:
        seen_n = n
                                                                              
    pos = [x for x in sw if x > 0]
    neg = [x for x in sw if x < 0]
    avg_swing = (sum(sw) / len(sw)) if sw else 0.0
    avg_pos = (sum(pos) / len(pos)) if pos else 0.0
                                                                    
    blunders = sum(1 for x in sw if x >= 150.0)
    howlers = sum(1 for x in sw if x >= 300.0)
    blunder_rate = (blunders / len(sw)) if sw else 0.0
                                                                     
    finds = sum(1 for x in sw if x <= -80.0)
    find_rate = (finds / len(sw)) if sw else 0.0
                                                                          
    try:
        mean = avg_swing
        var = sum((x - mean) ** 2 for x in sw) / len(sw) if sw else 0.0
        swing_std = var ** 0.5
    except Exception:
        swing_std = 0.0
                                                                              
    worst_gift = max(sw) if sw else 0.0
                     
    time_avg = (sum(times) / len(times)) if times else 0.0
    try:
        tmean = time_avg
        tvar = sum((x - tmean) ** 2 for x in times) / len(times) if times else 0.0
        time_std = tvar ** 0.5
    except Exception:
        time_std = 0.0
    time_cv = (time_std / time_avg) if time_avg > 0.05 else 0.0
    try:
        prediction_count = seen_n if ponder_samples is None else max(0, int(ponder_samples))
        ponder_rate = float(ponder_hits or 0.0) / max(1, prediction_count)
    except Exception:
        ponder_rate = 0.0
    ponder_rate = min(1.0, max(0.0, ponder_rate))
                                                                   
                                                             
    acc = 1.0 - min(1.0, blunder_rate * 2.2 + max(0.0, avg_pos) / 220.0)
    acc = min(1.0, max(0.0, acc + min(0.15, find_rate * 0.5)))
    return {
        "seen": int(seen_n),
        "plies": int(plies or 0),
        "moves": len(sw),
        "avg_swing": round(avg_swing, 1),
        "avg_pos_gift": round(avg_pos, 1),
        "blunders": int(blunders),
        "howlers": int(howlers),
        "blunder_rate": round(blunder_rate, 3),
        "find_rate": round(find_rate, 3),
        "swing_std": round(swing_std, 1),
        "worst_gift": round(worst_gift, 1),
        "accuracy": round(acc, 3),
        "time_avg": round(time_avg, 3),
        "time_cv": round(time_cv, 3),
        "ponder_rate": round(ponder_rate, 3),
        "ponder_hits": round(float(ponder_hits or 0.0), 2),
        "ema_gift": round(float(ema_gift or 0.0), 1),
        "gift_samples": int(gift_samples or 0),
    }


def _signal_sub_elos(sig: dict) -> dict:
    """Three independent ELO reads: engine-likeness, accuracy, time-play."""
    def _f(key, default):
        try:
            v = sig.get(key, default)
            return float(default if v is None else v)
        except Exception:
            return float(default)
    ponder_rate = min(1.0, max(0.0, _f("ponder_rate", 0.0)))
    blunder_rate = min(1.0, max(0.0, _f("blunder_rate", 0.0)))
    acc = min(1.0, max(0.0, _f("accuracy", 0.5)))
    avg_pos = max(0.0, _f("avg_pos_gift", 0.0))
    worst = max(0.0, _f("worst_gift", 0.0))
    find_rate = min(1.0, max(0.0, _f("find_rate", 0.0)))
    tavg = max(0.0, _f("time_avg", 0.0))
    # 1) Engine-likeness: top-3 ponder hit rate 0..1 -> ~600..2500.
    elo_ponder = 600.0 + min(1.0, ponder_rate * 1.6) * 1900.0
    # 2) Accuracy: clean accurate play reads strong; drip of gifts reads weak.
    #    accuracy 0..1 -> ~500..2400, penalised by worst single howler.
    elo_acc = 500.0 + acc * 1900.0 - min(350.0, max(0.0, worst - 150.0) * 0.6)
    # 3) Move quality balance: finds lift, blunders drag.
    elo_quality = 400.0 + (0.55 + find_rate * 1.4 - blunder_rate * 2.4) * 1100.0
    elo_quality = min(2600.0, max(350.0, elo_quality))
    # Time modifier: instant+clean = engine-like (+), instant+sloppy = weak (-),
    # long thinks with accuracy = strong human (+).
    time_mod = 0.0
    if tavg > 0.05:
        if tavg < 1.2 and blunder_rate < 0.15 and ponder_rate > 0.35:
            time_mod = 120.0
        elif tavg < 1.2 and blunder_rate > 0.30:
            time_mod = -120.0
        elif tavg > 4.0 and acc > 0.6:
            time_mod = 80.0
    # Drip penalty: steady small gifts (avg_pos) drag more than one spike.
    drip = min(300.0, max(0.0, avg_pos) * 1.4)
    return {
        "ponder": elo_ponder,
        "accuracy": elo_acc,
        "quality": elo_quality,
        "time_mod": time_mod,
        "drip": drip,
    }


def estimate_opp_elo_full(signals: "dict | None" = None, **kw) -> dict:
    sig = dict(signals or {})
    for key, value in kw.items():
        if key not in sig or sig[key] is None:
            sig[key] = value
    if "swings" in sig or "reply_times" in sig:
        aggregated = aggregate_game_signals(
            seen=int(sig.get("seen", 0) or 0), swings=sig.get("swings"),
            ponder_hits=float(sig.get("ponder_hits", 0) or 0),
            reply_times=sig.get("reply_times"), plies=int(sig.get("plies", 0) or 0),
            ema_gift=float(sig.get("ema_gift", 0) or 0),
            gift_samples=int(sig.get("gift_samples", 0) or 0),
            ponder_samples=sig.get("ponder_samples"))
        for key, value in aggregated.items():
            sig.setdefault(key, value)
    seen = max(0, int(sig.get("seen", 0) or 0))
    moves = max(0, int(sig.get("moves", 0) or 0))
    plies = max(0, int(sig.get("plies", 0) or 0))
    meaningful = max(0, int(sig.get("meaningful_moves", 0) or 0))
    ponder_samples = max(0, int(sig.get("ponder_samples", seen) or 0))
    gift_samples = max(moves, int(sig.get("gift_samples", 0) or 0))
    sub = _signal_sub_elos(sig)
    prior = 400.0 + float(PRIOR_STRENGTH) * 2200.0
    w_prior = float(PRIOR_WEIGHT)
    w_ponder = .15 * min(1.0, ponder_samples / 16.0)
    w_acc = .20 * min(1.0, gift_samples / 12.0)
    w_quality = .15 * min(1.0, gift_samples / 12.0)
    moves_elo, w_moves = None, 0.0
    acpl = sig.get("acpl")
    if meaningful >= 6 and acpl is not None and math.isfinite(float(acpl)):
        moves_elo = 400.0 + 2200.0 / (1.0 + max(0.0, float(acpl)) / 60.0)
        w_moves = 1.5 * min(1.0, meaningful / 16.0)
    channels = [(prior, w_prior), (sub["ponder"], w_ponder),
                (sub["accuracy"], w_acc), (sub["quality"], w_quality)]
    if w_moves:
        channels.append((moves_elo, w_moves))
    total = sum(weight for _, weight in channels)
    fused = sum(value * weight for value, weight in channels) / total
    if not w_moves and gift_samples:
        fused -= sub["drip"] * min(1.0, gift_samples / 16.0)
    elo = min(float(ELO_MAX), max(float(ELO_MIN), fused))
    observed = [(value, weight) for value, weight in channels[1:] if weight > 0]
    samples = max(ponder_samples, gift_samples, meaningful)
    agreement = .5
    if len(observed) > 1:
        obs_total = sum(weight for _, weight in observed)
        mean = sum(value * weight for value, weight in observed) / obs_total
        deviation = math.sqrt(sum(weight * (value - mean) ** 2 for value, weight in observed) / obs_total)
        agreement = max(0.0, 1.0 - deviation / 600.0)
    volume = min(1.0, samples / 24.0)
    confidence = min(.90, .10 + .55 * volume + .20 * agreement * volume)
    half_width = round(520.0 * (1.0 - confidence) + 70.0)
    return {
        "elo": round(elo), "lo": round(max(ELO_MIN, elo - half_width)),
        "hi": round(min(ELO_MAX, elo + half_width)),
        "confidence": round(confidence, 3), "strength": round(max(0.0, min(1.0, (elo - 400.0) / 2200.0)), 3),
        "provisional": samples < 12, "seen": seen, "plies": plies,
        "calibrated": False,
        "breakdown": {"ponder": round(sub["ponder"]), "accuracy": round(sub["accuracy"]),
                      "quality": round(sub["quality"]),
                      "moves_elo": round(moves_elo) if moves_elo is not None else None,
                      "time_mod": 0, "drip": round(sub["drip"]),
                      "w_ponder": round(w_ponder, 3), "w_acc": round(w_acc, 3),
                      "w_quality": round(w_quality, 3), "w_moves": round(w_moves, 3),
                      "w_prior": w_prior, "agreement": round(agreement, 3)}
    }


def estimate_opp_elo(strength: float, ema_gift: float = 0.0,
                     ponder_rate: float = 0.0) -> int:
    """Legacy single-point API (kept for compat). Now routes through the
    whole-game fuser with prior shrinkage so early/low-sample calls no
    longer swing +-500 ELO between games."""
    try:
        full = estimate_opp_elo_full({
            "seen": 0,
            "moves": 0,
            "plies": 0,
            "ponder_rate": float(ponder_rate or 0.0),
            "ponder_hits": 0.0,
            "ema_gift": float(ema_gift or 0.0),
            "gift_samples": 0,
            "blunder_rate": max(0.0, min(1.0, 1.0 - float(strength or 0.0))),
            "accuracy": min(1.0, max(0.0, float(strength or 0.0))),
            "avg_pos_gift": max(0.0, float(ema_gift or 0.0)),
            "worst_gift": max(0.0, float(ema_gift or 0.0)),
            "find_rate": 0.0,
            "time_avg": 0.0,
        })
        # Blend legacy linear read with the fuser so existing call sites see
        # smoother but recognisable numbers.
        try:
            s = min(1.0, max(0.0, float(strength)))
        except Exception:
            s = 0.35
        legacy = 400.0 + s * 2200.0
        elo = int(round(0.5 * legacy + 0.5 * float(full["elo"])))
        return int(round(min(2900.0, max(300.0, elo))))
    except Exception:
        try:
            s = min(1.0, max(0.0, float(strength)))
        except Exception:
            s = 0.35
        return int(round(min(2900.0, max(300.0, 400.0 + s * 2200.0))))


def expected_score(rating: float, opp_elo: float) -> float:
    try:
        return 1.0 / (1.0 + 10.0 ** ((float(opp_elo) - float(rating)) / 400.0))
    except Exception:
        return 0.5


def k_factor(games: int) -> int:
    try:
        return K_PROVISIONAL if int(games) < 30 else K_ESTABLISHED
    except Exception:
        return K_ESTABLISHED


def rating_deviation(games: int) -> float:
    """Glicko-lite uncertainty: 350 for a fresh bot, -> ~55 established."""
    try:
        g = max(0, int(games or 0))
    except Exception:
        g = 0
    try:
        rd = 350.0 / ((1.0 + g / 4.0) ** 0.5)
    except Exception:
        rd = 350.0
    return round(min(350.0, max(55.0, rd)), 1)


def k_factor_dynamic(games: int, confidence: float = 0.5,
                     plies: int = 0) -> float:
    """K scaled by our own RD and by opponent-estimate confidence.

    Low confidence in the opponent read -> smaller step (don't chase noise).
    Very short games (<12 plies, e.g. instant mate vs a blunder) also count
    slightly less than a full grind.
    """
    try:
        base = float(k_factor(games))
    except Exception:
        base = float(K_ESTABLISHED)
    try:
        conf = min(1.0, max(0.0, float(confidence)))
    except Exception:
        conf = 0.5
    try:
        plen = max(0, int(plies or 0))
    except Exception:
        plen = 0
    length_f = 0.75 if plen < 12 else (0.9 if plen < 24 else 1.0)
    k = base * (0.55 + 0.65 * conf) * length_f
    return round(min(float(base), max(float(K_MIN), k)), 1)


def predict_label(strength: float, fast_threshold: float) -> str:
    try:
        s = float(strength)
    except Exception:
        return "even"
    if s < WEAK_LABEL_MAX_S:
        return "weak"
    try:
        if s >= float(fast_threshold):
            return "strong"
    except Exception:
        if s >= DEFAULT_FAST_THRESHOLD:
            return "strong"
    return "even"


def _reason_text(*, score: float, delta: float, exp: float, opp_elo: int,
                 pred: str, note: str, thr_before: float, thr_after: float,
                 ema_gift: float, ponder_rate: float, seen_note: str = "") -> str:
    if score == 1.0:
        base = (f"Win vs opp~{opp_elo} (expected {exp:.2f}): "
                f"{delta:+.0f} points. ")
        if delta <= 4:
            base += "Small reward: opponent rated much lower, win was expected."
        else:
            base += "Full reward: beat expectation."
    elif score == 0.0:
        base = (f"Loss vs opp~{opp_elo} (expected {exp:.2f}): "
                f"{delta:+.0f} points. ")
        base += ("Upset loss as favorite: heavy -" if exp > 0.6
                 else "Loss as underdog: limited damage.")
    else:
        base = (f"Draw vs opp~{opp_elo} (expected {exp:.2f}): "
                f"{delta:+.0f} points. ")
        base += ("Draw as favorite: small minus." if exp > 0.6
                 else "Draw as underdog: small plus.")
    cal = ""
    if "UPSET" in note:
        cal = (f"Calibration: predicted '{pred}' but lost. Miscalibration "
               f"penalty +3. Opponent gifts EMA {ema_gift:+.0f}cp misled the "
               f"model. Fast-lane threshold {thr_before:.2f} -> {thr_after:.2f} "
               f"(bot will think longer vs 'weak-looking' opponents).")
    elif "OVERESTIMATE" in note:
        cal = (f"Calibration: predicted '{pred}' (S high) but crushed a weak "
               f"opponent (gifts {ema_gift:+.0f}cp, ponder {ponder_rate:.2f}). "
               f"Miscalibration penalty +1. Fast-lane threshold "
               f"{thr_before:.2f} -> {thr_after:.2f} (bot will stay fast vs "
               f"such opponents).")
    else:
        cal = (f"Calibration: prediction '{pred}' consistent with result. "
               f"No penalty. Fast-lane threshold unchanged at {thr_after:.2f}.")
    return base + " " + cal + (f" {seen_note}" if seen_note else "")


def _ledger_block(*, game_no: int, result: str, side: str, score: float,
                   rating_before: float, rating_after: float, delta: float,
                   k: float, exp: float, opp_elo: int, opp_s: float, pred: str,
                   ema_gift: float, ponder_rate: float,
                   wins: int, draws: int, losses: int,
                   upsets: int, upset_pen: int, overest: int, over_pen: int,
                   thr_before: float, thr_after: float, note: str,
                   opp_lo: "int | None" = None, opp_hi: "int | None" = None,
                   confidence: "float | None" = None,
                   game_note: str = "") -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    outcome = {1.0: "win", 0.0: "loss"}.get(score, "draw")
    opp_band = ""
    try:
        if opp_lo is not None and opp_hi is not None:
            opp_band = f" [{int(opp_lo)}-{int(opp_hi)}]"
        elif opp_lo is not None:
            opp_band = f" [>={int(opp_lo)}]"
    except Exception:
        opp_band = ""
    conf_txt = ""
    try:
        if confidence is not None:
            conf_txt = f", conf {float(confidence):.2f}"
    except Exception:
        conf_txt = ""
    lines = [
        "=" * 78,
        f"[{ts}] Game #{game_no} | result {result} ({outcome} as {side})",
        f"Our ELO: {rating_before:.0f} -> {rating_after:.0f} "
        f"({delta:+.1f}, K={k}, expected score {exp:.2f})",
        f"Opponent: ~{opp_elo} ELO{opp_band} (strength S={opp_s:.2f}, "
        f"pred={pred}, gifts EMA {ema_gift:+.0f}cp, ponder rate "
        f"{ponder_rate:.2f}{conf_txt})",
        f"Record: {wins}W-{draws}D-{losses}L",
        f"Miscalibrations: predicted-weak-but-lost {upsets} "
        f"(penalties {upset_pen}) | predicted-strong-but-weak {overest} "
        f"(penalties {over_pen})",
        f"Difficulty: fast-lane threshold {thr_before:.2f} -> {thr_after:.2f}",
        "Why: " + _reason_text(score=score, delta=delta, exp=exp,
                               opp_elo=opp_elo, pred=pred, note=note,
                               thr_before=thr_before, thr_after=thr_after,
                               ema_gift=ema_gift, ponder_rate=ponder_rate),
        "=" * 78,
    ]
    if game_note:
        lines.insert(-1, f"Game: {game_note}")
    return "\n".join(lines)


@_serialized_state_update
def record_game_result_full(*, result: str, side: str,
                             signals: "dict | None" = None,
                             opp_strength: float = 0.35,
                             ema_gift: float = 0.0,
                             ponder_rate: float = 0.0,
                             ponder_hits: float = 0.0,
                             seen: int = 0,
                             swings: "list | None" = None,
                             reply_times: "list | None" = None,
                             plies: int = 0,
                             game_key: str | None = None,
                             data_dir=None) -> str:



    thr_before = float(DEFAULT_FAST_THRESHOLD)
    try:
        res = str(result or "").strip()
        sd = str(side or "").strip().lower()
        if res == "1-0":
            score = 1.0 if sd == "white" else (0.0 if sd == "black" else None)
        elif res == "0-1":
            score = 0.0 if sd == "white" else (1.0 if sd == "black" else None)
        elif res in ("1/2-1/2", "1/2", "draw"):
            score = 0.5
        else:
            return ""
        if score is None:
            return ""
        st = load_state(data_dir=data_dir) if data_dir is not None else load_state()
        key = str(game_key or "").strip()
        processed = list(st.get("processed_game_keys") or [])
        if key and key in processed:
            return ""
        rating = float(st.get("rating", START_RATING))
        games = int(st.get("games", 0) or 0)
        thr = float(st.get("fast_threshold", DEFAULT_FAST_THRESHOLD) or
                    DEFAULT_FAST_THRESHOLD)
        thr_before = thr
        
        sig = dict(signals or {})
        sig.setdefault("seen", int(seen or 0))
        if swings is not None:
            sig.setdefault("swings", list(swings or []))
        if reply_times is not None:
            sig.setdefault("reply_times", list(reply_times or []))
        sig.setdefault("plies", int(plies or 0))
        sig.setdefault("ponder_hits", float(ponder_hits or 0.0))
        sig.setdefault("ponder_rate", float(ponder_rate or 0.0))
        sig.setdefault("ema_gift", float(ema_gift or 0.0))
        try:
            full = estimate_opp_elo_full(sig)
        except Exception:
            full = {"elo": estimate_opp_elo(opp_strength, ema_gift, ponder_rate),
                    "lo": None, "hi": None, "confidence": 0.4,
                    "strength": float(opp_strength or 0.35), "breakdown": {}}
        opp_elo = int(full["elo"])
        conf = float(full.get("confidence", 0.4) or 0.4)
        opp_s = float(full.get("strength", opp_strength) or opp_strength)
        n_plies = int(full.get("plies", 0) or plies or 0)
        exp = expected_score(rating, opp_elo)
        k = k_factor_dynamic(games, conf, n_plies)
        delta = round(float(k) * (float(score) - exp), 1)
        st["rating"] = round(rating + delta, 1)
        st["games"] = games + 1
        if score == 1.0:
            st["wins"] = int(st.get("wins", 0) or 0) + 1
        elif score == 0.0:
            st["losses"] = int(st.get("losses", 0) or 0) + 1
        else:
            st["draws"] = int(st.get("draws", 0) or 0) + 1
        st["last_delta"] = delta
        st["last_opp_elo"] = opp_elo
        st["last_result"] = res
        st["last_score"] = score
        st["last_confidence"] = round(conf, 3)
        st["rd"] = rating_deviation(int(st.get("games", 0) or 0))
        
        try:
            prev_ema = st.get("opp_elo_ema")
            prev_n = int(st.get("opp_elo_samples", 0) or 0)
            a = 0.35 if conf >= 0.5 else 0.20
            if prev_ema is None:
                st["opp_elo_ema"] = float(opp_elo)
            else:
                st["opp_elo_ema"] = round((1.0 - a) * float(prev_ema) + a * float(opp_elo), 1)
            st["opp_elo_samples"] = prev_n + 1
        except Exception:
            pass
        
        pred = predict_label(opp_s, thr)
        note = ""
        if pred == "weak" and score == 0.0:
            st["upsets"] = int(st.get("upsets", 0) or 0) + 1
            st["upset_penalties"] = int(st.get("upset_penalties", 0) or 0) + 3
            step = 0.03 if conf >= 0.5 else 0.01
            thr = max(0.45, round(thr - step, 3))
            st["fast_threshold"] = thr
            note = (f" | UPSET #{st['upsets']}: counted weak but lost "
                    f"(penalty +3, fast_thr -> {thr:.2f})")
        elif pred == "strong" and score == 1.0 \
                and float(ema_gift or 0.0) > 80.0:
            st["overestimates"] = int(st.get("overestimates", 0) or 0) + 1
            st["over_penalties"] = int(st.get("over_penalties", 0) or 0) + 1
            step = 0.015 if conf >= 0.5 else 0.005
            thr = min(0.80, round(thr + step, 3))
            st["fast_threshold"] = thr
            note = (f" | OVERESTIMATE #{st['overestimates']}: counted strong "
                    f"but crushed weak (penalty +1, fast_thr -> {thr:.2f})")
        try:
            seen_n = int(full.get("seen", 0) or 0)
            hist = st.get("history") or []
            hist.append({
                "ts": int(time.time()),
                "result": res,
                "score": score,
                "opp_elo": opp_elo,
                "opp_lo": full.get("lo"),
                "opp_hi": full.get("hi"),
                "opp_conf": round(conf, 3),
                "opp_S": round(float(opp_s), 3),
                "pred": pred,
                "delta": delta,
                "rating_after": st["rating"],
                "plies": n_plies,
                "seen": seen_n,
                "ponder_rate": round(float(sig.get("ponder_rate", ponder_rate) or 0.0), 3),
            })
            st["history"] = hist[-MAX_HISTORY:]
        except Exception:
            pass
        st["live"] = {"S": round(float(opp_s), 3),
                      "opp_elo": opp_elo,
                      "seen": 0}
        try:
            br = full.get("breakdown", {}) or {}
            try:
                _wm = float(br.get("w_moves", 0.0) or 0.0)
            except Exception:
                _wm = 0.0
            _src = f"moves(w={_wm:.2f})" if _wm > 0 else "prior-default"
            game_note = (
                f"whole-game: {int(full.get('seen', 0) or 0)} opp moves, "
                f"{n_plies} plies, ponder~{br.get('ponder', '?')}, "
                f"acc~{br.get('accuracy', '?')}, qual~{br.get('quality', '?')}, "
                f"movequal~{br.get('moves_elo', '?')} "
                f"(band {full.get('lo', '?')}-{full.get('hi', '?')}, "
                f"conf {conf:.2f}, src={_src})"
            )
        except Exception:
            game_note = ""
        if key:
            st["processed_game_keys"] = (processed + [key])[-2048:]
        saved = (_save(st, data_dir=data_dir) if data_dir is not None
                 else _save(st))
        if not saved:
            return ""
        try:
            block = _ledger_block(
                game_no=int(st.get("games", 0) or 0),
                result=res, side=sd, score=float(score),
                rating_before=rating, rating_after=float(st["rating"]),
                delta=float(delta), k=float(k), exp=float(exp),
                opp_elo=int(opp_elo), opp_s=float(opp_s), pred=pred,
                ema_gift=float(ema_gift or 0.0),
                ponder_rate=float(sig.get("ponder_rate", ponder_rate) or 0.0),
                wins=int(st.get("wins", 0) or 0),
                draws=int(st.get("draws", 0) or 0),
                losses=int(st.get("losses", 0) or 0),
                upsets=int(st.get("upsets", 0) or 0),
                upset_pen=int(st.get("upset_penalties", 0) or 0),
                overest=int(st.get("overestimates", 0) or 0),
                over_pen=int(st.get("over_penalties", 0) or 0),
                thr_before=float(thr_before), thr_after=float(thr),
                note=note,
                opp_lo=full.get("lo"), opp_hi=full.get("hi"),
                confidence=conf, game_note=game_note,
            )
            if data_dir is not None:
                _append_ledger(block, data_dir=data_dir)
            else:
                _append_ledger(block)
        except Exception:
            pass
        sign = "+" if delta >= 0 else ""
        band = ""
        try:
            band = f" [{full.get('lo')}-{full.get('hi')}]"
        except Exception:
            band = ""
        try:
            _wm2 = float((full.get("breakdown", {}) or {}).get("w_moves", 0.0) or 0.0)
        except Exception:
            _wm2 = 0.0
        _src2 = f"src=moves(w={_wm2:.2f})" if _wm2 > 0 else "src=prior-default"
        return (
            f"[elo] {rating:.1f} -> {st['rating']:.1f} ({sign}{delta:.1f}, "
            f"K={float(k):.0f}) vs opp~{opp_elo}{band} (S={float(opp_s):.2f}, "
            f"conf={conf:.2f}, pred={pred}, {_src2}) | W-D-L {st['wins']}-{st['draws']}-"
            f"{st['losses']} | upsets {st['upsets']} (pen "
            f"{st['upset_penalties']}) | overest {st['overestimates']} (pen "
            f"{st['over_penalties']}) | fast_thr {thr:.2f}{note}"
        )
    except Exception:
        return ""


def record_game_result(*, result: str, side: str,
                       opp_strength: float = 0.35,
                       ema_gift: float = 0.0,
                       ponder_rate: float = 0.0,
                       data_dir=None) -> str:
    """Legacy single-point API -> whole-game fuser (few-sample path)."""
    try:
        return record_game_result_full(
            result=result, side=side,
            opp_strength=float(opp_strength or 0.35),
            ema_gift=float(ema_gift or 0.0),
            ponder_rate=float(ponder_rate or 0.0),
            ponder_hits=0.0, seen=0, swings=None, reply_times=None, plies=0,
            data_dir=data_dir,
        )
    except Exception:
        return ""


@_serialized_state_update
def update_live(strength: float, seen: int = 0,
                ema_gift: float = 0.0, ponder_rate: float = 0.0,
                signals: "dict | None" = None,
                extra: "dict | None" = None,
                data_dir=None) -> None:
    try:
        st = load_state(data_dir=data_dir) if data_dir is not None else load_state()
        live = st.get("live") or {}
        live["S"] = round(float(strength), 3)
        live["seen"] = int(seen or 0)
        try:
            if signals:
                full = estimate_opp_elo_full(dict(signals))
                live["opp_elo"] = int(full["elo"])
                live["opp_lo"] = int(full["lo"])
                live["opp_hi"] = int(full["hi"])
                live["conf"] = float(full["confidence"])
                live["provisional"] = bool(full.get("provisional", False))
            else:
                live["opp_elo"] = estimate_opp_elo(strength, ema_gift, ponder_rate)
                live["provisional"] = True
        except Exception:
            pass
        try:
            if isinstance(extra, dict):
                for k, v in extra.items():
                    try:
                        live[str(k)] = v
                    except Exception:
                        continue
        except Exception:
            pass
        st["live"] = live
        if data_dir is not None:
            _save(st, data_dir=data_dir)
        else:
            _save(st)
    except Exception:
        pass


# ===========================================================================
# Normalized per-move quality + OpponentProfiler (§13-17).
#
# POV CONVENTION (critical, tested): every *_cp argument is from the
# MOVER's point of view (positive = good for the side that just moved).
# The caller negates engine evals (which are usually OUR POV) before
# passing opponent numbers in. Centipawn loss is always >= 0:
#   loss = max(0, best_cp - played_cp)   (mover POV, no-mate case)
# ===========================================================================

def move_quality(*, played_cp=None, best_cp=None, legal_count=20,
                 forced=False, is_book=False, mate_played=None,
                 mate_best=None):
    """Normalized quality of one move. Returns a dict with loss,
    norm_loss, label, counts_as_blunder/mistake.

    Labels: excellent / good / inaccuracy / mistake / blunder / forced.
    Forced (single legal) moves never affect skill either way. Book
    moves are capped at "good" (no free 2500). Mate scores never enter
    centipawn arithmetic.
    """
    try:
        if bool(forced):
            return {"loss": 0, "norm_loss": 0, "label": "forced",
                    "counts_as_blunder": False, "counts_as_mistake": False,
                    "forced": True}
        # Mate handling first: mates are not centipawns.
        if mate_best is not None or mate_played is not None:
            try:
                mb = None if mate_best is None else int(mate_best)
                mp = None if mate_played is None else int(mate_played)
            except Exception:
                mb, mp = None, None
            if mb is not None and mp is not None:
                if mb > 0 and mp > 0:
                    loss = min(300, 50 * abs(mb - mp))
                elif (mb > 0) != (mp > 0):
                    loss = 400
                else:
                    loss = 0
            elif mb is not None and mb > 0:
                loss = 400  # missed own mate
            elif mb is not None and mb < 0:
                loss = 0 if mp is not None and mp < 0 else 400
            else:
                loss = 0
            label = ("blunder" if loss >= 250 else
                     "mistake" if loss >= 100 else
                     "inaccuracy" if loss >= 40 else "good")
            return {"loss": int(loss), "norm_loss": int(loss),
                    "label": label,
                    "counts_as_blunder": bool(loss >= 250),
                    "counts_as_mistake": bool(loss >= 100),
                    "forced": False}
        try:
            played = float(played_cp) if played_cp is not None else None
            best = float(best_cp) if best_cp is not None else None
        except Exception:
            played, best = None, None
        if played is None or best is None:
            return {"loss": 0, "norm_loss": 0, "label": "unknown",
                    "counts_as_blunder": False,
                    "counts_as_mistake": False, "forced": False}
        loss = max(0.0, best - played)
        # Normalized: the same +20cp means less in a decisive position.
        # Blunders (>=150 raw) always count in full.
        if loss >= 150.0:
            norm = loss
        else:
            norm = loss / (1.0 + max(0.0, best) / 500.0)
        if bool(is_book):
            label = "good" if norm <= 45.0 else (
                "inaccuracy" if norm <= 100.0 else "mistake")
        else:
            label = ("excellent" if norm <= 15.0 else
                     "good" if norm <= 45.0 else
                     "inaccuracy" if norm <= 100.0 else
                     "mistake" if norm <= 250.0 else "blunder")
        return {"loss": int(round(loss)), "norm_loss": int(round(norm)),
                "label": label,
                "counts_as_blunder": bool(norm >= 250.0),
                "counts_as_mistake": bool(norm >= 100.0),
                "forced": False}
    except Exception:
        return {"loss": 0, "norm_loss": 0, "label": "unknown",
                "counts_as_blunder": False, "counts_as_mistake": False,
                "forced": False}


def _winsorized_mean(vals, lo=0.05, hi=0.95):
    try:
        vs = sorted(float(v) for v in (vals or []))
        if not vs:
            return 0.0
        import math as _m
        a = vs[max(0, min(len(vs) - 1, int(_m.floor(lo * len(vs)))))]
        b = vs[max(0, min(len(vs) - 1, int(_m.ceil(hi * len(vs))) - 1))]
        clipped = [min(b, max(a, v)) for v in vs]
        return sum(clipped) / len(clipped)
    except Exception:
        return 0.0


def _trimmed_mean(vals, frac=0.10):
    try:
        vs = sorted(float(v) for v in (vals or []))
        if not vs:
            return 0.0
        import math as _m
        k = int(_m.floor(frac * len(vs)))
        core = vs[k:len(vs) - k] or vs
        return sum(core) / len(core)
    except Exception:
        return 0.0


def _median(vals):
    try:
        vs = sorted(float(v) for v in (vals or []))
        if not vs:
            return 0.0
        n = len(vs)
        if n % 2:
            return vs[n // 2]
        return (vs[n // 2 - 1] + vs[n // 2]) / 2.0
    except Exception:
        return 0.0


def summarize_moves(moves):





    try:
        rows = [dict(m or {}) for m in (moves or [])]
        meaning = [r for r in rows if not r.get("forced") and r.get("label") != "unknown"]
        losses = [float(r.get("norm_loss", r.get("loss", 0)) or 0)
                  for r in meaning]
        n = len(meaning)
        if not n:
            return {"moves": 0, "meaningful": 0, "acpl": 0.0,
                    "median_cpl": 0.0, "trimmed_cpl": 0.0,
                    "winsorized_cpl": 0.0, "top1_rate": 0.0,
                    "top3_rate": 0.0, "blunder_rate": 0.0,
                    "mistake_rate": 0.0}
        top1 = sum(1 for r in meaning if r.get("top1"))
        top3 = sum(1 for r in meaning if r.get("top1") or r.get("top3"))
        bl = sum(1 for r in meaning if r.get("counts_as_blunder"))
        mi = sum(1 for r in meaning if r.get("counts_as_mistake"))
        return {
            "moves": len(rows),
            "meaningful": n,
            "acpl": round(sum(losses) / n, 1),
            "median_cpl": round(_median(losses), 1),
            "trimmed_cpl": round(_trimmed_mean(losses), 1),
            "winsorized_cpl": round(_winsorized_mean(losses), 1),
            "top1_rate": round(top1 / n, 3),
            "top3_rate": round(top3 / n, 3),
            "blunder_rate": round(bl / n, 3),
            "mistake_rate": round(mi / n, 3),
        }
    except Exception:
        return {"moves": 0, "meaningful": 0}


class OpponentProfiler:
    """Per-opponent move trail with style + quality + Elo range.

    Fed by the player: record_start() at move adoption (eval before,
    ponder rank, flags), record_eval_after() when the next own engine
    eval arrives. summarize() fuses everything through
    estimate_opp_elo_full, so the band/confidence semantics match the
    rest of the project. Style is used ONLY for ponder branch
    priority, never instead of engine evaluation.
    """

    def __init__(self):
        self.moves = []
        self._pending = None
        self.style = {"capture_heavy": 0, "check_heavy": 0,
                      "fast": 0, "theory": 0, "total": 0}

    def record_start(self, *, eval_before_our=None, ponder_rank=None,
                     legal_count=20, was_capture=False, opening=False,
                     reply_time=None):
        try:
            self._pending = {
                "eval_before_our": (
                    None if eval_before_our is None
                    else float(eval_before_our)),
                "ponder_rank": ponder_rank,
                "legal_count": int(legal_count or 20),
                "was_capture": bool(was_capture),
                "opening": bool(opening),
                "reply_time": reply_time,
                "forced": bool(int(legal_count or 20) <= 1),
            }
            return True
        except Exception:
            self._pending = None
            return False

    def record_eval_after(self, eval_after_our):
        try:
            p = self._pending
            self._pending = None
            if not isinstance(p, dict):
                return None
            try:
                after = float(eval_after_our)
                before = p.get("eval_before_our")
                before = float(before) if before is not None else None
            except Exception:
                return None
            if before is None:
                return None
            # Mover (opponent) POV: negate our evals. Positive swing
            # from OUR side view = opponent gift = opponent loss.
            swing = after - before
            loss = max(0.0, swing)
            top1 = bool(p.get("ponder_rank") == 1)
            top3 = bool(p.get("ponder_rank") in (1, 2, 3))
            q = move_quality(
                played_cp=-loss, best_cp=0.0,
                legal_count=p.get("legal_count", 20),
                forced=bool(p.get("forced")),
                is_book=bool(p.get("opening")))
            rec = {
                "loss": q["loss"], "norm_loss": q["norm_loss"],
                "label": q["label"],
                "counts_as_blunder": q["counts_as_blunder"],
                "counts_as_mistake": q["counts_as_mistake"],
                "forced": q["forced"], "top1": top1, "top3": top3,
                "was_capture": bool(p.get("was_capture")),
                "opening": bool(p.get("opening")),
                "reply_time": p.get("reply_time"),
            }
            self.moves.append(rec)
            try:
                self.style["total"] = int(self.style.get("total", 0)) + 1
                if rec["was_capture"]:
                    self.style["capture_heavy"] = int(
                        self.style.get("capture_heavy", 0)) + 1
                try:
                    if (rec.get("reply_time") is not None
                            and float(rec["reply_time"]) < 1.0):
                        self.style["fast"] = int(
                            self.style.get("fast", 0)) + 1
                except Exception:
                    pass
                if rec["opening"]:
                    self.style["theory"] = int(
                        self.style.get("theory", 0)) + 1
            except Exception:
                pass
            return rec
        except Exception:
            return None

    def summarize(self):
        try:
            agg = summarize_moves(self.moves)
            swings = []
            for m in self.moves:
                try:
                    # Rebuild OUR-POV swings for the fuser: a loss for
                    # the mover is a positive gift for us.
                    swings.append(float(m.get("loss", 0) or 0))
                except Exception:
                    pass
            top1n = sum(1 for m in self.moves if m.get("top1"))
            seen = len(self.moves)
            band = estimate_opp_elo_full({
                "seen": seen,
                "moves": seen,
                "swings": swings,
                "ponder_hits": float(top1n),
                "ponder_rate": (float(top1n) / max(1, seen)),
                "reply_times": [],
                "plies": 0,
                "ema_gift": 0.0,
                "gift_samples": 0,
            })
            out = dict(agg)
            out["style"] = dict(self.style)
            out["elo"] = band.get("elo")
            out["elo_low"] = band.get("lo")
            out["elo_high"] = band.get("hi")
            out["confidence"] = band.get("confidence")
            out["provisional"] = bool(band.get("provisional", False))
            return out
        except Exception:
            return {"moves": len(self.moves or [])}


def accuracy_exp(acpl, method="exp-acpl-v1"):
    try:
        import math as _m
        acpl = max(0.0, float(acpl))
        return round(100.0 * _m.exp(-acpl / 350.0), 1), method
    except Exception:
        return 0.0, method


def performance_band(acpl, n_moves=0, n_games=0):
    try:
        acpl = max(0.0, float(acpl))
        n_moves = max(0, int(n_moves or 0))
        n_games = max(0, int(n_games or 0))
        if acpl < 30:
            lo, hi = 1800, 2400
        elif acpl < 60:
            lo, hi = 1500, 1800
        elif acpl < 120:
            lo, hi = 1100, 1500
        elif acpl < 250:
            lo, hi = 700, 1100
        else:
            lo, hi = 300, 700
        import math as _m
        conf = min(0.85, 0.15 + 0.05 * _m.sqrt(n_moves) + 0.10 * min(3, n_games))
        conf = round(max(0.10, conf), 2)
        return {"band_lo": lo, "band_hi": hi, "confidence": conf,
                "calibrated": False,
                "warning": "uncalibrated-provisional-band: no rated calibration sample"}
    except Exception:
        return {"band_lo": 300, "band_hi": 2900, "confidence": 0.10,
                "calibrated": False, "warning": "estimator-error"}


class OpponentStrengthAnalyzer:
    def __init__(self, store_path=None):
        try:
            base = Path(__file__).resolve().parent / "data" / "autoplay"
        except Exception:
            base = Path("data") / "autoplay"
        try:
            base = Path(os.environ.get("CHESS_ELO_DIR") or base)
            self.store_path = Path(store_path) if store_path else base / "opponent_strength.json"
        except Exception:
            self.store_path = base / "opponent_strength.json"
        self.opponents = {}
        self.load()

    def load(self):
        try:
            if self.store_path.exists():
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.opponents = {str(k): v for k, v in (data.get("opponents", {}) or {}).items()}
        except Exception:
            pass
        return self

    def save(self):
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.store_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"opponents": self.opponents}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.store_path)
            return True
        except Exception:
            return False

    def record_move(self, opponent_id, ply=0, uci="", best_uci="", loss=0.0,
                    norm_loss=0.0, label="unknown", top1=False, top3=False,
                    forced=False, phase="middlegame", wdl_before=None, wdl_after=None):
        try:
            key = str(opponent_id or "unknown")
            rec = self.opponents.get(key)
            if not isinstance(rec, dict):
                rec = {"moves": [], "games": 0, "created_at": time.time()}
                self.opponents[key] = rec
            moves = rec.get("moves")
            if not isinstance(moves, list):
                moves = []
                rec["moves"] = moves
            moves.append({"ply": int(ply or 0), "uci": str(uci or ""),
                          "best_uci": str(best_uci or ""), "loss": float(loss or 0.0),
                          "norm_loss": float(norm_loss or 0.0), "label": str(label or "unknown"),
                          "top1": bool(top1), "top3": bool(top3), "forced": bool(forced),
                          "phase": str(phase or "middlegame"),
                          "wdl_before": wdl_before, "wdl_after": wdl_after,
                          "counts_as_blunder": bool(float(norm_loss or 0.0) >= 250.0),
                          "counts_as_mistake": bool(float(norm_loss or 0.0) >= 100.0)})
            rec["moves"] = moves[-500:]
            return True
        except Exception:
            return False

    def record_game(self, opponent_id):
        try:
            key = str(opponent_id or "unknown")
            rec = self.opponents.get(key)
            if not isinstance(rec, dict):
                rec = {"moves": [], "games": 0, "created_at": time.time()}
                self.opponents[key] = rec
            rec["games"] = int(rec.get("games", 0) or 0) + 1
            return True
        except Exception:
            return False

    def summarize(self, opponent_id):
        try:
            key = str(opponent_id or "unknown")
            rec = self.opponents.get(key, {}) or {}
            moves = rec.get("moves", []) or []
            agg = summarize_moves(moves)
            n = int(agg.get("meaningful", 0) or 0)
            games = int(rec.get("games", 0) or 0)
            acc, method = accuracy_exp(agg.get("acpl", 0.0))
            band = performance_band(agg.get("acpl", 0.0), n, games)
            phases = {}
            try:
                for m in moves:
                    ph = str((m or {}).get("phase", "middlegame"))
                    bucket = phases.setdefault(ph, [])
                    bucket.append(float((m or {}).get("norm_loss", 0.0) or 0.0))
                phase_acpl = {k: round(sum(v) / len(v), 1) for k, v in phases.items() if v}
            except Exception:
                phase_acpl = {}
            return {"opponent_id": key, "games": games, "moves": len(moves),
                    "meaningful": n, "acpl": agg.get("acpl", 0.0),
                    "median_cpl": agg.get("median_cpl", 0.0),
                    "top1_rate": agg.get("top1_rate", 0.0),
                    "top3_rate": agg.get("top3_rate", 0.0),
                    "blunder_rate": agg.get("blunder_rate", 0.0),
                    "mistake_rate": agg.get("mistake_rate", 0.0),
                    "accuracy": acc, "accuracy_method": method,
                    "phase_acpl": phase_acpl, "band_lo": band.get("band_lo"),
                    "band_hi": band.get("band_hi"), "confidence": band.get("confidence"),
                    "calibrated": band.get("calibrated"),
                    "warning": band.get("warning")}
        except Exception:
            return {"opponent_id": str(opponent_id or "unknown"), "moves": 0}
