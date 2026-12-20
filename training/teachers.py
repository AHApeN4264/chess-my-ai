"""Teacher hierarchy: strong sources first, weak teacher only as cheap data.

Order:
  1. Stockfish (if a binary is configured/available) with MultiPV — the
     authority for critical/hard positions.
  2. Strong NN teacher (current champion / v8_3m_strong / explicit path).
  3. Weak legacy teacher (v3_strong_1m) — cheap bulk data ONLY, never the
     quality ceiling.

Every position analysis returns the same schema so datasets always carry
provenance about WHO labelled them.
"""

from __future__ import annotations

import os
import shutil

from config import MODELS_DIR

WEAK_TEACHER = os.path.join(MODELS_DIR, "v3_strong_1m.pt")
STRONG_TEACHER_CANDIDATES = (
    os.path.join(MODELS_DIR, "v8_3m_strong.pt"),
    os.path.join(MODELS_DIR, "v10_10m_v10_3.pt"),
)


def find_stockfish() -> str | None:
    for cand in (os.environ.get("STOCKFISH_PATH", ""),
                 shutil.which("stockfish") or "",
                 "stockfish.exe", "stockfish"):
        if cand and os.path.isfile(cand):
            return cand
    if shutil.which("stockfish"):
        return shutil.which("stockfish")
    return None


def teacher_chain(explicit_strong: str | None = None) -> list[dict]:
    """Ordered teacher list, strongest first. Entries are descriptors."""
    chain: list[dict] = []
    sf = find_stockfish()
    if sf:
        chain.append({"kind": "stockfish", "path": sf, "strength": "strong"})
    strong = explicit_strong or next(
        (p for p in STRONG_TEACHER_CANDIDATES if os.path.isfile(p)), None)
    if strong:
        chain.append({"kind": "nn_strong", "path": strong,
                      "strength": "strong"})
    if os.path.isfile(WEAK_TEACHER):
        chain.append({"kind": "nn_weak", "path": WEAK_TEACHER,
                      "strength": "weak-cheap-only"})
    return chain


def analyze_position(fen: str, strong_path: str | None = None,
                     multipv: int = 3, depth: int = 12,
                     movetime_ms: int = 250) -> dict:
    """Analyse one position with the strongest available teacher.

    Returns schema: best_move, alternatives, cp, mate, wdl, tactical,
    conversion_hint, teacher_kind, teacher_path.
    """
    import chess
    board = chess.Board(fen)
    # Try Stockfish first.
    sf = find_stockfish()
    if sf:
        try:
            import chess.engine as _ce
            with _ce.SimpleEngine.popen_uci(sf) as eng:
                info = eng.analyse(
                    board, _ce.Limit(depth=depth, time=movetime_ms / 1000.0),
                    multipv=min(max(1, multipv), 5))
                infos = info if isinstance(info, list) else [info]
                alts = []
                for i in infos:
                    pv = i.get("pv") or []
                    sc = i.get("score")
                    cp = mate = None
                    try:
                        if sc is not None:
                            cp = sc.white().score(mate_score=100000)
                            mate = sc.white().mate()
                    except Exception:
                        pass
                    alts.append({"move": pv[0].uci() if pv else None,
                                 "cp": cp, "mate": mate,
                                 "depth": i.get("depth")})
                best = alts[0] if alts else {"move": None}
                mate = best.get("mate")
                cp = best.get("cp")
                wdl = ("win" if (mate and mate > 0) or (cp or 0) > 300
                       else "loss" if (mate and mate < 0) or (cp or 0) < -300
                       else "draw-ish")
                return {"best_move": best.get("move"), "alternatives": alts,
                        "cp": cp, "mate": mate, "wdl": wdl,
                        "tactical": bool(mate) or abs(cp or 0) >= 250,
                        "conversion_hint": abs(cp or 0) >= 200,
                        "teacher_kind": "stockfish", "teacher_path": sf}
        except Exception:
            pass
    # NN teacher fallback (strong preferred, weak only if nothing else).
    chain = teacher_chain(strong_path)
    nn = next((t for t in chain if t["kind"].startswith("nn")), None)
    if nn is not None:
        try:
            from engine.fast_evaluate import FastNNUEEvaluator
            ev = FastNNUEEvaluator(nn["path"])
            val = float(ev.evaluate(board))
            legal = list(board.legal_moves)
            scored = []
            for m in legal[:64]:
                board.push(m)
                try:
                    s = -float(ev.evaluate(board))
                except Exception:
                    s = 0.0
                finally:
                    board.pop()
                scored.append((s, m.uci()))
            scored.sort(reverse=True)
            alts = [{"move": u, "cp": int(s), "mate": None,
                     "depth": depth} for s, u in scored[:multipv]]
            best = alts[0] if alts else {"move": None}
            return {"best_move": best.get("move"), "alternatives": alts,
                    "cp": int(val), "mate": None,
                    "wdl": ("win" if val > 300 else
                            "loss" if val < -300 else "draw-ish"),
                    "tactical": abs(val) >= 250,
                    "conversion_hint": abs(val) >= 200,
                    "teacher_kind": nn["kind"],
                    "teacher_path": nn["path"]}
        except Exception:
            pass
    return {"best_move": None, "alternatives": [], "cp": None, "mate": None,
            "wdl": "unknown", "tactical": False, "conversion_hint": False,
            "teacher_kind": "none", "teacher_path": None}

# --------------------------------------------------------------------------
# Teacher quality tiers + degraded-mode honesty (stage 29-30).
# --------------------------------------------------------------------------

STANDARD_STOCKFISH_PATHS = (
    r"C:\stockfish\stockfish.exe",
    r"C:\Program Files\stockfish\stockfish.exe",
    "/usr/bin/stockfish",
    "/usr/local/bin/stockfish",
    "/opt/stockfish/stockfish",
)

# Depth/nodes/time budgets: cheap for bulk, deep for hard/critical.
# CRITICAL = loss turning points, missed mates, winning->draw, large
# teacher disagreement (§25): biggest depth/nodes/MultiPV.
TEACHER_BUDGETS = {
    "bulk": {"depth": 10, "movetime_ms": 100, "multipv": 1},
    "normal": {"depth": 14, "movetime_ms": 250, "multipv": 3},
    "hard": {"depth": 20, "movetime_ms": 800, "multipv": 5},
    "critical": {"depth": 24, "movetime_ms": 2000, "multipv": 5},
}


def find_stockfish_ext() -> dict:
    """Extended lookup: env + PATH/where + standard install locations."""
    import shutil as _sh
    import subprocess as _sp
    found = find_stockfish()
    if found:
        return {"path": found, "source": "env_or_path"}
    try:
        r = _sp.run(["where", "stockfish"], capture_output=True, text=True,
                    timeout=5)
        for line in (r.stdout or "").splitlines():
            p = line.strip()
            if p and os.path.isfile(p):
                return {"path": p, "source": "where"}
    except Exception:
        pass
    try:
        r = _sp.run(["which", "stockfish"], capture_output=True, text=True,
                    timeout=5)
        p = (r.stdout or "").strip()
        if p and os.path.isfile(p):
            return {"path": p, "source": "which"}
    except Exception:
        pass
    for p in STANDARD_STOCKFISH_PATHS:
        if p and os.path.isfile(p):
            return {"path": p, "source": "standard_path"}
    return {"path": None, "source": "not_found"}


def teacher_status(explicit_strong=None) -> dict:
    """Honest teacher health: TEACHER_DEGRADED=true when Stockfish is
    missing (never claim Stockfish analysis that did not happen)."""
    sf = find_stockfish_ext()
    chain = teacher_chain(explicit_strong)
    degraded = sf["path"] is None
    return {"stockfish": sf, "chain": chain,
            "TEACHER_DEGRADED": bool(degraded),
            "note": ("Stockfish missing: hard positions fall back to "
                     "strong-NN teacher; bulk stays cheap-NN.")
            if degraded else "Stockfish available for hard positions."}


def analyze_with_budget(fen, tier="normal", strong_path=None) -> dict:
    """Tiered teacher analysis. Records depth/nodes/time/version/hash."""
    import time as _t
    b = TEACHER_BUDGETS.get(tier, TEACHER_BUDGETS["normal"])
    t0 = _t.perf_counter()
    out = analyze_position(fen, strong_path=strong_path,
                           multipv=b["multipv"], depth=b["depth"],
                           movetime_ms=b["movetime_ms"])
    out["teacher_tier"] = tier
    out["teacher_depth"] = b["depth"]
    out["teacher_multipv"] = b["multipv"]
    out["teacher_time_ms"] = round((_t.perf_counter() - t0) * 1000.0, 1)
    try:
        import hashlib as _h
        out["teacher_config_hash"] = _h.sha256(
            repr(sorted(b.items())).encode()).hexdigest()[:16]
    except Exception:
        out["teacher_config_hash"] = None
    st = teacher_status(strong_path)
    out["TEACHER_DEGRADED"] = st["TEACHER_DEGRADED"]
    return out
