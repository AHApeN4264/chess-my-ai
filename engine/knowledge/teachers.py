"""Adaptive teacher budget + persistent worker-local engines (§3, §34).

- Cheap filter first; expensive analysis only for selected samples.
- Workers hold ONE persistent engine each (no per-position spawn).
- Fallback chain: Stockfish (if path) -> NN search teacher (torch model).
- Auto worker selection: min workers reaching >=90% of peak throughput.
"""
import multiprocessing as mp
import os
import time

import chess

_WORKER = {}


def budget_for(tier_or_tags, cfg) -> tuple:
    """(depth, time_ms) by tier/tags. Configurable via TeacherBudget."""
    b = cfg.teacher_budget
    t = tier_or_tags
    tags = set(t if isinstance(t, (list, set, tuple)) else [t])
    if "MATE" in tags or "MATE_IN_N" in tags or "CHECKMATE" in tags:
        return b.mate_depth, b.mate_time_ms
    if "FORCED_WIN" in tags:
        return b.mate_depth, b.mate_time_ms
    if "TACTICAL" in tags or "KING_ATTACK" in tags or "SACRIFICE" in tags:
        return b.tactical_depth, b.tactical_time_ms
    if "NOVEL" in tags or "HARD" in tags:
        return b.novel_depth, b.novel_time_ms
    if "SURPRISING" in tags:
        return b.hard_depth, b.hard_time_ms
    return b.normal_depth, b.normal_time_ms


def _init_worker(kind: str, path: str, device: str):
    """Pool initializer: one persistent engine per worker process."""
    try:
        if kind == "stockfish" and path and os.path.isfile(path):
            from evaluation_system import StockfishTeacher
            eng = StockfishTeacher(path)
            _WORKER["engine"] = eng if eng.ok else None
            _WORKER["kind"] = "stockfish" if eng.ok else None
        if _WORKER.get("engine") is None:
            from engine.fast_evaluate import FastNNUEEvaluator
            _WORKER["engine"] = FastNNUEEvaluator(path or default_model(),
                                                  device=device)
            _WORKER["kind"] = "nn"
    except Exception as e:
        _WORKER["engine"] = None
        _WORKER["error"] = str(e)


def default_model() -> str:
    from config import MODELS_DIR
    for name in ("v8_3m_strong.pt", "best.pt", "current.pt"):
        p = os.path.join(MODELS_DIR, name)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return os.path.join(MODELS_DIR, "v8_3m_strong.pt")


def _analyse_nn(engine, fen: str, depth: int, time_ms: int) -> dict:
    board = chess.Board(fen)
    try:
        cp = int(engine.evaluate(board))
    except Exception:
        cp = 0
    move = None
    try:
        pf, pt = engine.policy_scores(board)
        legal = list(board.legal_moves)
        if legal:
            best = max(legal,
                       key=lambda m: float(pf[m.from_square] + pt[m.to_square]))
            move = best.uci()
    except Exception:
        try:
            legal = list(board.legal_moves)
            move = legal[0].uci() if legal else None
        except Exception:
            move = None
    pv = [move] if move else []
    mate_in = None
    if abs(cp) >= 90000:  # FastNNUE mate sentinel scale
        mate_in = 1
    quality = 0.55 + min(0.35, depth / 60.0)
    return {"fen": fen, "move": move, "cp": cp, "mate_in": mate_in,
            "pv": pv, "depth": depth, "time_ms": time_ms,
            "quality": quality, "engine": "nn"}


def _analyse_stockfish(engine, fen: str, depth: int, time_ms: int) -> dict:
    board = chess.Board(fen)
    try:
        r = engine.analyse(board, movetime=time_ms, depth=depth)
    except Exception:
        return {"fen": fen, "move": None, "cp": 0, "mate_in": None,
                "pv": [], "depth": depth, "time_ms": time_ms,
                "quality": 0.0, "engine": "stockfish"}
    if not r:
        return {"fen": fen, "move": None, "cp": 0, "mate_in": None,
                "pv": [], "depth": depth, "time_ms": time_ms,
                "quality": 0.0, "engine": "stockfish"}
    mate = r.get("mate")
    q = 1.0 if mate is not None else (0.9 if depth >= 16 else
                                      (0.7 if depth >= 12 else 0.5))
    return {"fen": fen, "move": r.get("best_move"), "cp": r.get("score_cp", 0),
            "mate_in": mate, "pv": r.get("pv", []) or [],
            "depth": depth, "time_ms": time_ms, "quality": q,
            "engine": "stockfish"}


def _worker_analyse(item) -> dict:
    fen, depth, time_ms = item
    eng = _WORKER.get("engine")
    if eng is None:
        return {"fen": fen, "move": None, "cp": 0, "mate_in": None,
                "pv": [], "depth": depth, "time_ms": time_ms,
                "quality": 0.0, "engine": "none"}
    try:
        if _WORKER.get("kind") == "stockfish":
            return _analyse_stockfish(eng, fen, depth, time_ms)
        return _analyse_nn(eng, fen, depth, time_ms)
    except Exception:
        return {"fen": fen, "move": None, "cp": 0, "mate_in": None,
                "pv": [], "depth": depth, "time_ms": time_ms,
                "quality": 0.0, "engine": "error"}


class TeacherPool:
    """Persistent-engine process pool. Created once, reused, closed cleanly."""

    def __init__(self, workers: int = 8, stockfish_path: str = None,
                 model_path: str = None, device: str = "cpu"):
        self.workers = max(1, int(workers))
        kind = "stockfish" if stockfish_path and os.path.isfile(
            str(stockfish_path)) else "nn"
        path = stockfish_path if kind == "stockfish" else (
            model_path or default_model())
        ctx = mp.get_context("spawn")
        self.pool = ctx.Pool(processes=self.workers, initializer=_init_worker,
                             initargs=(kind, path, device))
        self.kind = kind

    def analyse(self, items: list, chunksize: int = 4) -> list:
        """items: [(fen, depth, time_ms)]. Order preserved."""
        try:
            return self.pool.map(_worker_analyse, items, chunksize=chunksize)
        except Exception:
            return [_worker_analyse(it) for it in items]

    def close(self):
        try:
            self.pool.close()
            self.pool.join()
        except Exception:
            try:
                self.pool.terminate()
            except Exception:
                pass


def analyse_single(fen: str, depth: int = 10, time_ms: int = 100,
                   stockfish_path: str = None, model_path: str = None) -> dict:
    """Main-process one-shot analysis (tests / small runs, no pool)."""
    if stockfish_path and os.path.isfile(str(stockfish_path)):
        try:
            from evaluation_system import StockfishTeacher
            eng = StockfishTeacher(stockfish_path)
            if eng.ok:
                try:
                    return _analyse_stockfish(eng, fen, depth, time_ms)
                finally:
                    eng.close()
        except Exception:
            pass
    from engine.fast_evaluate import FastNNUEEvaluator
    eng = FastNNUEEvaluator(model_path or default_model(), device="cpu")
    return _analyse_nn(eng, fen, depth, time_ms)


def auto_select_workers(probe, candidates=(1, 2, 4, 8, 12, 16),
                        peak_ratio: float = 0.90,
                        max_probe_s: float = 120.0) -> tuple:
    """Run probe(n_workers)->throughput; return (best_n, {n: rate}).

    Rule: minimal n reaching >= peak_ratio * peak throughput.
    """
    rates = {}
    t0 = time.time()
    for n in candidates:
        if time.time() - t0 > max_probe_s:
            break
        try:
            rates[int(n)] = float(probe(int(n)))
        except Exception:
            continue
    if not rates:
        return 8, {}
    peak = max(rates.values())
    target = peak * float(peak_ratio)
    for n in sorted(rates):
        if rates[n] >= target:
            return n, rates
    return max(rates), rates
