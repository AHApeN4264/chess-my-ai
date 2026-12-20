"""Game-level knowledge (§25-26, §41): archive, turning points, conversion."""
import time
import uuid

import chess

from . import scoring as S


def new_game_id(source: str = "selfplay") -> str:
    return f"{source}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def detect_turning_points(cps: list) -> dict:
    """From a STM-relative cp list (after each ply): swings, blunders, wins.

    Returns dict with biggest_swing, first_blunder_ply, first_winning_ply,
    conversion_point, missed_mate flag, decisive_plies.
    """
    out = {"biggest_swing": 0.0, "biggest_swing_ply": -1,
           "first_blunder_ply": -1, "first_winning_ply": -1,
           "conversion_point": -1, "missed_mate": False, "decisive": []}
    try:
        prev = None
        for ply, cp in enumerate(cps):
            if cp is None:
                continue
            if prev is not None:
                # swing from side-to-move perspective flips each ply; use
                # absolute change of the mover's fortune
                swing = abs(float(cp) + float(prev))
                if swing > abs(out["biggest_swing"]):
                    out["biggest_swing"] = swing if ply % 2 == 0 else -swing
                    out["biggest_swing_ply"] = ply
                if swing >= 250 and out["first_blunder_ply"] < 0:
                    out["first_blunder_ply"] = ply
                if swing >= 150:
                    out["decisive"].append(ply)
            if abs(float(cp)) >= 600 and out["first_winning_ply"] < 0:
                out["first_winning_ply"] = ply
            prev = cp
        # conversion: last ply where |cp| crossed 250 and stayed decisive
        for ply in range(len(cps) - 1, -1, -1):
            cp = cps[ply]
            if cp is not None and abs(float(cp)) >= 250:
                out["conversion_point"] = ply
                break
    except Exception:
        pass
    return out


def conversion_failed(cps: list, result: str, threshold: float = 400.0) -> bool:
    """Had a clearly winning eval but failed to convert (§41)?"""
    try:
        peak = max((abs(float(c)) for c in cps if c is not None), default=0.0)
        if peak < threshold:
            return False
        r = (result or "").strip()
        # winner is the side that peaked: approximate via last cp sign
        last = next((float(c) for c in reversed(cps) if c is not None), 0.0)
        if r == "1-0":
            return last < -100  # white won but final eval favors black?
        if r == "0-1":
            return last > 100
        if r in ("1/2-1/2", "*"):
            return True  # decisive peak but draw/unfinished
        return False
    except Exception:
        return False


def summarize_game(moves: list, result: str, termination: str = "",
                   source: str = "selfplay") -> dict:
    """moves: list of dicts {fen, move, cp_before, cp_after}. Game record."""
    cps = [m.get("cp_after") for m in moves]
    tp = detect_turning_points(cps)
    failed = conversion_failed(cps, result)
    plies = len(moves)
    return {"game_id": new_game_id(source), "result": result,
            "termination": termination, "plies": plies, "source": source,
            "turning": tp, "conversion_failed": failed,
            "decisive_plies": tp.get("decisive", [])[:16]}
