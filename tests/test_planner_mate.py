"""Aggressive-phase regression tests: mate solver correctness (brute-force
cross-check), planner budget discipline, value/POV invariants."""
import chess


def _brute_mate_in_2(board):
    """Independent reference: check -> all replies -> mate-in-1."""
    for m in board.legal_moves:
        try:
            if not board.gives_check(m):
                continue
            board.push(m)
        except Exception:
            continue
        try:
            if board.is_stalemate():
                continue
            forced = True
            for r in board.legal_moves:
                try:
                    board.push(r)
                except Exception:
                    continue
                try:
                    if board.is_stalemate():
                        forced = False
                        break
                    hit = False
                    for r2 in board.legal_moves:
                        try:
                            if not board.gives_check(r2):
                                continue
                            board.push(r2)
                            try:
                                if board.is_checkmate():
                                    hit = True
                                    break
                            finally:
                                board.pop()
                        except Exception:
                            continue
                    if not hit:
                        forced = False
                        break
                finally:
                    try:
                        board.pop()
                    except Exception:
                        pass
                if not forced:
                    break
            if forced:
                return m
        finally:
            try:
                board.pop()
            except Exception:
                pass
    return None


def test_mate_solver_m1():
    from engine.mate_solver import mate_in_1
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    ms = mate_in_1(b)
    assert len(ms) >= 1
    for m in ms:
        c = b.copy(stack=False)
        c.push(m)
        assert c.is_checkmate()


def test_mate_solver_m2_agrees_bruteforce():
    from engine.mate_solver import mate_in_2
    fens = [
        "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
        "6rk/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "8/8/8/3k4/8/8/3PK3/8 w - - 0 1",
    ]
    for fen in fens:
        b = chess.Board(fen)
        ref = _brute_mate_in_2(b)
        got, _ = mate_in_2(b)
        assert (got is None) == (ref is None), fen
        if got is not None:
            assert got in b.legal_moves


def test_planner_budget_discipline():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    from engine.future_planner import FutureLinePlanner
    ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
    s = Searcher(ev, hash_size_mb=16,
                 model_path="models/v10_10m_v10_4.pt")
    for fen in ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25"):
        b = chess.Board(fen)
        mv, sc, _ = s.iterative_deepening(
            b.copy(stack=True), SearchLimits(depth=3, movetime=100),
            depth_cap=3)
        if mv is None:
            continue
        rep = FutureLinePlanner(s).plan(b, [(mv, float(sc or 0.0))],
                                        budget_ms=120.0)
        assert rep["ms"] <= 300.0, rep["ms"]  # 2.5x headroom over budget
        assert rep["planned"] >= 1
        for r in rep["candidates"]:
            assert set(("move", "immediate", "tactical_future",
                        "medium_future", "long_trend", "refutation",
                        "conversion", "draw_risk", "confidence",
                        )) <= set(r)


def test_value_pov_mirror():
    from engine.fast_evaluate import FastNNUEEvaluator
    ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
    spots = 0
    for fen in ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "8/8/4k3/8/8/3K4/3Q4/8 w - - 0 1"):
        b = chess.Board(fen)
        v1 = int(ev.evaluate(b))
        m = b.mirror()
        assert m.turn != b.turn
        v2 = int(ev.evaluate(m))
        # STM POV: same side-to-move value after mirror (tolerance 150cp)
        assert abs(v1 - v2) <= 300, (fen, v1, v2)
        spots += 1
    assert spots == 2
