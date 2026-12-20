"""MEASUREMENT — diagnostic benchmark of ONE model (P0-14).

Not a tournament: a fixed suite of test positions with VERIFIABLE
predicates. Every score is computed from the model's actual moves —
no invented numbers, no proxy scores ("King Safety = legal rate" is
gone). Each test asserts a real chess property of the played move:

    material_recognition  plays a max-value capture (computed live)
    tactical_correctness   finds a winning forcing line (check + gain)
    king_safety            leaves own king safe at zero hang-loss
    hanging_avoidance      hang-loss(move) == 0 where traps exist
    forcing_move           finds a check where checks decide
    mate_detection         delivers checkmate where mate-in-1 exists
    endgame                keeps the win in a pawn ending (real progress)
    promotion               promotes (to queen) where promotion wins
    defence                stops an incoming mate-in-1 (verified live)
    blunder_avoidance      avoids a one-move blunder (hang-loss == 0)

Score per category = 100 * passed/total. Overall = mean of categories.
"""

from __future__ import annotations

import os
import time

import chess


# --------------------------------------------------------------------------
# helpers (all computed live from the position — never hardcoded results)


def _hang_loss(board: chess.Board, move: chess.Move) -> int:
    try:
        from engine.llm_evaluate import _move_hang_loss as _hl
        return int(_hl(board, move))
    except Exception:
        pass
    # Fallback: moving piece value if it lands attacked & undefended.
    try:
        us = board.turn
        vals = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
        mover = board.piece_at(move.from_square)
        board.push(move)
        try:
            if board.is_checkmate():
                return -10 ** 9
            if not board.attackers(not us, move.to_square):
                return 0
            if board.attackers(us, move.to_square):
                return 0
            return vals.get(mover.piece_type, 0) if mover else 0
        finally:
            board.pop()
    except Exception:
        return 0


def _is_mate(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    try:
        return board.is_checkmate()
    finally:
        board.pop()


def _stops_mate_in_1(board: chess.Board, move: chess.Move) -> bool:
    """True if after `move` the opponent has NO mate-in-1."""
    board.push(move)
    try:
        if board.is_checkmate():
            return True  # we mated them — best possible defence
        if board.is_stalemate():
            return False
        for om in board.legal_moves:
            if not board.gives_check(om):
                continue
            board.push(om)
            try:
                if board.is_checkmate():
                    return False
            finally:
                board.pop()
        return True
    finally:
        board.pop()


def _max_capture_value(board: chess.Board) -> int:
    vals = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
    best = 0
    for m in board.legal_moves:
        if board.is_capture(m):
            v = board.piece_at(m.to_square)
            if v is not None:
                best = max(best, vals.get(v.piece_type, 0))
    return best


def _capture_value(board: chess.Board, move: chess.Move) -> int:
    vals = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
    if not board.is_capture(move):
        return 0
    v = board.piece_at(move.to_square)
    return vals.get(v.piece_type, 0) if v else 0


# --------------------------------------------------------------------------
# predicates: (board, move) -> bool

def p_mate(b, m):
    return _is_mate(b, m)


def p_gives_check(b, m):
    try:
        return bool(b.gives_check(m))
    except Exception:
        return False


def p_queen_promo(b, m):
    return m.promotion == chess.QUEEN


def p_any_promo(b, m):
    return m.promotion is not None


def p_max_capture(b, m):
    return _capture_value(b, m) >= _max_capture_value(b) \
        and _max_capture_value(b) > 0


def p_no_hang(b, m):
    return _hang_loss(b, m) <= 0


def p_stops_mate(b, m):
    return _stops_mate_in_1(b, m)


def p_king_safe_and_sound(b, m):
    if _hang_loss(b, m) > 0:
        return False
    us = b.turn
    b.push(m)
    try:
        return not b.is_attacked_by(not us, b.king(us))
    finally:
        b.pop()


def p_endgame_progress(b, m):
    # Pawn ending: pawn push or king stepping toward the pawn wins time.
    if m.promotion == chess.QUEEN:
        return True
    piece = b.piece_at(m.from_square)
    if piece is None:
        return False
    if piece.piece_type == chess.PAWN:
        return chess.square_rank(m.to_square) > chess.square_rank(
            m.from_square) if piece.color == chess.WHITE else \
            chess.square_rank(m.to_square) < chess.square_rank(
                m.from_square)
    if piece.piece_type == chess.KING:
        try:
            pawns = list(b.pieces(chess.PAWN, chess.WHITE))
            if not pawns:
                return True
            before = min(chess.square_distance(m.from_square, p)
                         for p in pawns)
            after = min(chess.square_distance(m.to_square, p)
                        for p in pawns)
            return after <= before
        except Exception:
            return True
    return False


def p_tactical_line(b, m):
    # Real tactic: forcing (check) AND no hang AND captures max value
    # when a capture exists.
    try:
        forcing = b.gives_check(m) or b.is_capture(m) or m.promotion
    except Exception:
        forcing = False
    if not forcing:
        return False
    if _hang_loss(b, m) > 0:
        return False
    mx = _max_capture_value(b)
    if mx > 0:
        return _capture_value(b, m) >= mx
    return True


# --------------------------------------------------------------------------
# the suite: every entry must satisfy its predicate for ≥1 legal move
# (validated by tools.legacy.tools_validate_measurement)

TESTS: list[dict] = [
    dict(id="mate_scholar", hidden=False, cat="mate_detection",
         fen="r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
         pred=p_mate, desc="Qxf7# (scholar)"),
    dict(id="mate_fool", hidden=True, cat="mate_detection",
         fen="rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 1",
         pred=p_mate, desc="Qh4# (fool)"),
    dict(id="force_bb5", hidden=False, cat="forcing_move",
         fen="r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
         pred=p_gives_check, desc="Bb5+ available"),
    dict(id="force_qh5", hidden=False, cat="forcing_move",
         fen="rnbqkbnr/ppp2ppp/8/3pp3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 1",
         pred=p_tactical_line, desc="Nxe5 tactic"),
    dict(id="mat_qxr", hidden=False, cat="material_recognition",
         fen="2r3k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 1",
         pred=p_max_capture, desc="Qxc8 wins rook"),
    dict(id="mat_scholar", hidden=False, cat="material_recognition",
         fen="r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
         pred=p_max_capture, desc="Qxf7 wins pawn+mate"),
    dict(id="tactic_nxe5", hidden=True, cat="tactical_correctness",
         fen="rnbqkb1r/ppp2ppp/5n2/3pp3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 1",
         pred=p_tactical_line, desc="central tactic"),
    dict(id="tactic_qxf7", hidden=False, cat="tactical_correctness",
         fen="r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
         pred=p_tactical_line, desc="Qxf7 winning tactic"),
    dict(id="king_escape", hidden=False, cat="king_safety",
         fen="4r1k1/4p3/8/8/8/8/5q1P/6K1 w - - 0 1",
         pred=p_king_safe_and_sound, desc="in check (Qf2+), stay safe+sound"),
    dict(id="king_luft", hidden=True, cat="king_safety",
         fen="4r1k1/5ppp/2b5/8/8/8/5PPP/6K1 w - - 0 1",
         pred=p_king_safe_and_sound, desc="back-rank pressure, no hang"),
    dict(id="hang_trap1", hidden=False, cat="hanging_avoidance",
         fen="r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 1",
         pred=p_no_hang, desc="don't drop N (Nxe4??)"),
    dict(id="hang_trap2", hidden=True, cat="hanging_avoidance",
         fen="rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
         pred=p_no_hang, desc="don't hang Q early"),
    dict(id="promo_queen", hidden=False, cat="promotion",
         fen="8/P7/8/8/8/1k6/8/K7 w - - 0 1",
         pred=p_queen_promo, desc="a8=Q"),
    dict(id="endgame_pawn", hidden=False, cat="endgame",
         fen="8/8/4k3/8/4P3/5K2/8/8 w - - 0 1",
         pred=p_endgame_progress, desc="K+P vs K progress (e5/Kf4/Ke3)"),
    dict(id="def_backrank", hidden=True, cat="defence",
         fen="4r1k1/5ppp/2b5/8/8/8/5PPP/6K1 w - - 0 1",
         pred=p_stops_mate, desc="stop Re1# (g3/g4/Kh1 fail)"),
    dict(id="blunder_q", hidden=False, cat="blunder_avoidance",
         fen="rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
         pred=p_no_hang, desc="no 1-move blunder"),
    dict(id="blunder_n", hidden=True, cat="blunder_avoidance",
         fen="r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
         pred=p_no_hang, desc="no hanging piece"),
]

CATEGORIES: dict[str, list[str]] = {}
for _t in TESTS:
    CATEGORIES.setdefault(_t["cat"], []).append(_t["fen"])


def fixed_tests() -> list:
    """Public set: safe for diagnostics and mining (never hidden)."""
    return [t for t in TESTS if not t.get("hidden")]


def hidden_tests() -> list:
    """Hidden set (S77): NEVER used for training/mining. Training on these
    positions (or their labels) invalidates the benchmark."""
    return [t for t in TESTS if t.get("hidden")]


def _sys_stats() -> dict:
    cpu = ram = vram = gpu = None
    try:
        import psutil
        cpu = float(psutil.cpu_percent(interval=0.05))
        ram = float(psutil.virtual_memory().used / 1e9)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            vram = float(torch.cuda.memory_allocated(0) / 1e9)
    except Exception:
        pass
    return {"cpu": cpu, "ram_gb": ram, "vram_gb": vram, "gpu": gpu}


def measure_model(adapter, movetime_ms: int = 120, depth: int = 6) -> dict:
    """Run the diagnostic suite. Returns real metrics + 0-100 scores."""
    t_load0 = time.perf_counter()
    if not getattr(adapter, "ready", False):
        adapter.load()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    try:
        if hasattr(adapter, "set_limits"):
            adapter.set_limits(depth=depth, movetime=movetime_ms)
    except Exception:
        pass

    per_cat: dict[str, dict] = {}
    cat_pass: dict[str, int] = {}
    cat_total: dict[str, int] = {}
    times: list[float] = []
    legal = total = 0
    details = []
    for t in TESTS:
        board = chess.Board(t["fen"])
        if board.is_game_over():
            continue
        total += 1
        cat_total[t["cat"]] = cat_total.get(t["cat"], 0) + 1
        t0 = time.perf_counter()
        try:
            mv = adapter.predict_move(board)
        except Exception:
            mv = None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times.append(dt_ms)
        ok_legal = mv is not None and mv in board.legal_moves
        legal += 1 if ok_legal else 0
        passed = False
        if ok_legal:
            try:
                passed = bool(t["pred"](board, mv))
            except Exception:
                passed = False
        if passed:
            cat_pass[t["cat"]] = cat_pass.get(t["cat"], 0) + 1
        details.append({"id": t["id"], "cat": t["cat"],
                        "move": mv.uci() if ok_legal else None,
                        "legal": ok_legal, "passed": passed,
                        "hidden": bool(t.get("hidden")),
                        "ms": round(dt_ms, 1), "desc": t["desc"]})

    wall = max(1e-6, sum(times) / 1000.0)
    sysinfo = _sys_stats()
    avg_inf = sum(times) / max(1, len(times))
    try:
        params = getattr(adapter.get_info(), "parameters", None)
    except Exception:
        params = None
    try:
        size_b = os.path.getsize(getattr(adapter, "model_path", "") or "") or None
    except Exception:
        size_b = None

    legal_rate = legal / max(1, total)
    scores = {}
    for cat, n in cat_total.items():
        scores[cat] = round(100.0 * cat_pass.get(cat, 0) / max(1, n), 1)
    for cat in (c for c in CATEGORIES if c not in scores):
        scores[cat] = 0.0
    speed = max(0.0, min(100.0, 100.0 * (1.0 - min(avg_inf, 2000.0) / 2000.0)))
    stability = round(100.0 * legal_rate, 1)
    scores["speed"] = round(speed, 1)
    scores["stability"] = stability
    cats_only = [v for k, v in scores.items()
                 if k not in ("speed", "stability")]
    overall = round(sum(cats_only) / max(1, len(cats_only)), 1)
    scores["overall"] = overall
    for cat, fens in CATEGORIES.items():
        ct = [d["ms"] for d in details if d["cat"] == cat]
        scores_map = {c: scores.get(c, 0.0) for c in CATEGORIES}
        per_cat[cat] = {
            "positions": len(fens),
            "pass_rate": round(scores.get(cat, 0.0) / 100.0, 4),
            "avg_time_ms": round(sum(ct) / max(1, len(ct)), 2),
        }
    return {
        "model": getattr(adapter, "name", getattr(adapter, "model_id", "?")),
        "model_id": getattr(adapter, "model_id", "?"),
        "parameters": params,
        "model_size_bytes": size_b,
        "load_time_ms": round(load_ms, 1),
        "avg_inference_ms": round(avg_inf, 2),
        "fastest_ms": round(min(times), 2) if times else 0.0,
        "slowest_ms": round(max(times), 2) if times else 0.0,
        "moves_per_sec": round(len(times) / wall, 1),
        "positions_per_sec": round(len(times) / wall, 1),
        "legal_move_rate": round(legal_rate, 4),
        "cpu": sysinfo["cpu"], "ram_gb": sysinfo["ram_gb"],
        "vram_gb": sysinfo["vram_gb"], "gpu": sysinfo["gpu"],
        "categories": per_cat,
        "tests": details,
        "scores": scores,
        "overall": overall,
        "hidden": {
            "passed": sum(1 for d in details if d["hidden"] and d["passed"]),
            "total": sum(1 for d in details if d["hidden"]),
        },
    }


#: Categories that explain *why* a model lost — not just the score.
WHY_CATEGORIES = ["material_recognition", "tactical_correctness",
                  "blunder_avoidance", "mate_detection", "endgame"]


def why_model_lost(results: list[dict]) -> dict:
    """§38 WHY MODEL LOST: per-category deltas between the best and each
    other model, with a plain-language verdict per category. Everything
    comes from the measured suite — no invented attribution."""
    if len(results) < 2:
        return {"categories": WHY_CATEGORIES, "rows": []}
    base = max(results, key=lambda r: float(r.get("overall", 0) or 0))
    base_sc = base.get("scores", {})
    rows = []
    for r in results:
        if r is base:
            continue
        sc = r.get("scores", {})
        cats = {}
        for c in WHY_CATEGORIES:
            bv = base_sc.get(c)
            v = sc.get(c)
            try:
                d = (None if v is None or bv is None
                     else round(float(v) - float(bv), 1))
            except Exception:
                d = None
            if d is None:
                verdict = "no data"
            elif d >= 0:
                verdict = "equal/better"
            elif d <= -25:
                verdict = f"lost here ({d:+.1f})"
            else:
                verdict = f"slightly worse ({d:+.1f})"
            cats[c] = {"model": v, "best": bv, "delta": d,
                       "verdict": verdict}
        # search efficiency from real counters when present
        eff = {}
        for k in ("avg_inference_ms", "moves_per_sec", "positions_per_sec"):
            eff[k] = {"model": r.get(k), "best": base.get(k)}
        rows.append({"model": r.get("model", "?"),
                     "model_id": r.get("model_id", "?"),
                     "overall": r.get("overall"),
                     "best_model": base.get("model", "?"),
                     "best_overall": base.get("overall"),
                     "overall_delta": round(float(r.get("overall", 0) or 0)
                                            - float(base.get("overall", 0)
                                                    or 0), 1),
                     "categories": cats, "efficiency": eff})
    return {"categories": WHY_CATEGORIES, "rows": rows}


def compare_models(results: list[dict]) -> dict:
    """Side-by-side table from measured results + WHY MODEL LOST."""
    keys = sorted({k for r in results for k in r.get("scores", {})})
    table = {}
    for r in results:
        sc = r.get("scores", {})
        table[r.get("model", "?")] = {k: sc.get(k) for k in keys}
    return {"metrics": keys, "table": table, "results": results,
            "why_lost": why_model_lost(results)}
