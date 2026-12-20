"""Hard-position mining, failure classification, conversion training support.

Reads arena game records (store games / gate report JSON / games/*.pgn-ish
jsonl) and produces:

  data/hard/<match_tag>/hard.jsonl        — classified failure positions
  data/hard/<match_tag>/conversion.jsonl  — winning-advantage -> draw cases
  data/hard/<match_tag>/summary.json      — failure histogram + conversion stats

Dedup is by canonical FEN (first 4 fields). Train/val/holdout leakage is
avoided downstream by family_split (same key), but this module ALSO emits
family keys so callers can enforce it.

Failure reasons: tactical_blunder, mate_miss, bad_draw, conversion_failure,
repetition_loop, threefold, fivefold, max_length_draw, endgame_failure,
bad_exchange, king_safety, promotion_miss, passed_pawn_misplay, fortress,
rook_ending, queen_ending, minor_ending, unknown_opening, teacher_disagreement.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR

FAILURE_REASONS = (
    "tactical_blunder", "mate_miss", "bad_draw", "conversion_failure",
    "repetition_loop", "threefold", "fivefold", "max_length_draw",
    "endgame_failure", "bad_exchange", "king_safety", "promotion_miss",
    "passed_pawn_misplay", "fortress", "rook_ending", "queen_ending",
    "minor_ending", "unknown_opening", "teacher_disagreement", "loss",
)


def canonical_fen(fen: str) -> str:
    try:
        return " ".join(str(fen).split()[:4])
    except Exception:
        return str(fen)


def classify_game(game: dict, candidate_name: str = "") -> list[str]:
    """Classify ONE finished game into failure reasons (candidate view)."""
    reasons: list[str] = []
    res = str(game.get("result", "")).upper()
    term = str(game.get("termination", "") or game.get("result_detail", "")).upper()
    cand_won = res == "WIN"
    cand_lost = res == "LOST" or res == "LOSS"
    is_draw = res == "DRAW"
    max_len = bool(game.get("max_plies") or game.get("max_length_game"))
    rep = int(game.get("repetition_events", 0) or 0)
    three = int(game.get("threefold_events", 0) or 0)
    five = int(game.get("fivefold_events", 0) or 0)
    if cand_lost:
        reasons.append("loss")
    if is_draw and max_len:
        reasons.append("max_length_draw")
        reasons.append("bad_draw")
    if rep >= 3:
        reasons.append("repetition_loop")
    if three >= 1:
        reasons.append("threefold")
    if five >= 1:
        reasons.append("fivefold")
    if is_draw and (rep >= 2 or three >= 1 or max_len):
        reasons.append("conversion_failure")
    if "MATE" in term and (cand_lost or is_draw):
        reasons.append("mate_miss")
    if "STALEMATE" in term and (cand_lost or is_draw):
        reasons.append("conversion_failure")
    # endgame family guess from piece count in final FEN
    try:
        import chess
        b = chess.Board(game.get("current_fen") or game.get("initial_fen")
                        or chess.STARTING_FEN)
        for mv in (game.get("moves_uci") or [])[-40:]:
            try:
                b.push_uci(mv)
            except Exception:
                break
        n = len(b.piece_map())
        if n <= 12 and (cand_lost or is_draw):
            reasons.append("endgame_failure")
            if b.pieces(chess.ROOK, chess.WHITE) or b.pieces(chess.ROOK, chess.BLACK):
                reasons.append("rook_ending")
            if b.pieces(chess.QUEEN, chess.WHITE) or b.pieces(chess.QUEEN, chess.BLACK):
                reasons.append("queen_ending")
    except Exception:
        pass
    if not reasons and cand_lost:
        reasons.append("tactical_blunder")
    return sorted(set(reasons))


def conversion_stats(games: list[dict]) -> dict:
    """Advantage-conversion diagnostics (needs per-game eval annotations when
    present; falls back to outcome taxonomy otherwise)."""
    total = len(games)
    draws = [g for g in games if str(g.get("result", "")).upper() == "DRAW"]
    bad = [g for g in games
           if "conversion_failure" in classify_game(g)
           or "bad_draw" in classify_game(g)]
    win_conv = sum(1 for g in games
                   if str(g.get("result", "")).upper() == "WIN")
    return {
        "games": total,
        "draws": len(draws),
        "draw_rate": round(len(draws) / total, 4) if total else 0.0,
        "bad_draws": len(bad),
        "bad_draw_rate": round(len(bad) / total, 4) if total else 0.0,
        "winning_conversions": win_conv,
        "conversion_rate": round(win_conv / total, 4) if total else 0.0,
        "repetition_while_drawing": sum(
            1 for g in draws if int(g.get("repetition_events", 0) or 0) >= 2),
        "max_length_draws": sum(
            1 for g in draws
            if g.get("max_plies") or g.get("max_length_game")),
    }


def mine_from_games(games: list[dict], match_tag: str,
                    candidate_name: str = "") -> dict:
    """Write hard + conversion datasets for one match tag. Returns summary."""
    out_dir = os.path.join(DATA_DIR, "hard", match_tag)
    os.makedirs(out_dir, exist_ok=True)
    seen: set[str] = set()
    hard_rows: list[dict] = []
    conv_rows: list[dict] = []
    hist: dict[str, int] = {}
    for g in games:
        reasons = classify_game(g, candidate_name)
        if not reasons:
            continue
        for r in reasons:
            hist[r] = hist.get(r, 0) + 1
        # One row per game (final critical position family) keeps the
        # dataset small and dedup-able; miners can extend to per-ply later.
        fen = g.get("current_fen") or g.get("initial_fen", "")
        key = canonical_fen(fen)
        if not key or key in seen:
            continue
        seen.add(key)
        row = {"fen": fen, "family": key,
               "failure_reasons": reasons,
               "result": g.get("result"),
               "termination": g.get("termination", ""),
               "moves_uci": g.get("moves_uci", [])[-20:],
               "priority": 5.0 if ("conversion_failure" in reasons
                                   or "mate_miss" in reasons) else 3.0,
               "source": match_tag}
        hard_rows.append(row)
        if "conversion_failure" in reasons or "bad_draw" in reasons:
            conv_rows.append({**row, "priority": 6.0})
    hard_path = os.path.join(out_dir, "hard.jsonl")
    conv_path = os.path.join(out_dir, "conversion.jsonl")
    with open(hard_path, "w", encoding="utf-8") as f:
        for r in hard_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(conv_path, "w", encoding="utf-8") as f:
        for r in conv_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"match_tag": match_tag, "games_seen": len(games),
               "hard_rows": len(hard_rows),
               "conversion_rows": len(conv_rows),
               "histogram": hist,
               "conversion": conversion_stats(games),
               "hard_path": hard_path, "conversion_path": conv_path}
    with open(os.path.join(out_dir, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def replay_mix(hard_path: str, general_paths: list[str],
               hard_ratio: float = 0.35) -> dict:
    """Describe (not materialise) the anti-forgetting replay mix."""
    return {"hard": hard_path, "general": list(general_paths or []),
            "hard_ratio": hard_ratio,
            "general_ratio": round(1.0 - hard_ratio, 4),
            "note": "materialise at train time: sample hard_ratio from hard, "
                    "rest from general/teacher/tactical/endgame/self-play"}
