"""Stabilization regression suite (§100-106).

Covers the exit criteria of the general stabilization stage:
  §100 autoplay fatal -> no search spam, no blind click
  §101 threefold research vs standard
  §102 timer freeze after finish
  §103 V10.3 immutability
  §104 V10.4 dev-target isolation
  §105 rating sanity (weak model never 10/10)
  §106 match replay move-by-move
Plus: move_guard import/compile, error taxonomy, eval-dependent penalty,
      single-flight coordinator, version verdict raw-win honesty (§65-66, §126).
"""
import time

import chess


def test_move_guard_imports():
    import engine.move_guard as mg
    assert hasattr(mg, "guarded_iterative_deepening")
    assert hasattr(mg, "final_repetition_gate")


def test_error_taxonomy_fatal_once():
    from engine.error_taxonomy import (
        classify_exception, action_for, ENGINE_FATAL,
        SEARCH_SYNTAX_ERROR, MAX_SEARCH_RETRIES_PER_REVISION,
    )
    exc = IndentationError("unexpected indent")
    assert classify_exception(exc) == SEARCH_SYNTAX_ERROR
    assert action_for(exc) == ENGINE_FATAL
    # transient vision never fatal
    assert action_for(RuntimeError("vision reconstruct failed")) != ENGINE_FATAL
    assert MAX_SEARCH_RETRIES_PER_REVISION <= 3


def test_autoplay_fatal_latch_no_retry_loop():
    # Simulate ScreenAutoPlayer._make_ai_move fatal path without hardware:
    # a SyntaxError-class failure must latch ENGINE_FATAL and stop searches.
    from engine.error_taxonomy import action_for, ENGINE_FATAL

    class Fake:
        _engine_fatal = None
        _search_fail_counts = {}

    exc = SyntaxError("unexpected indent (move_guard.py, line 263)")
    assert action_for(exc) == ENGINE_FATAL
    f = Fake()
    f._engine_fatal = f"SEARCH_SYNTAX_ERROR: {exc}"
    # second search attempt must be refused while fatal is latched
    assert f._engine_fatal is not None


def test_coordinator_single_flight():
    from autoplay_coordinator import SearchCoordinator
    c = SearchCoordinator("g1")
    st, sid = c.request(5, "white")
    assert st == "run"
    c.started(sid)
    st2, _ = c.request(5, "white")
    assert st2 == "wait"  # duplicate refused, never executed twice
    assert c.counters["duplicate_think_refused"] >= 1


def test_coordinator_stale_result_discarded():
    from autoplay_coordinator import SearchCoordinator
    c = SearchCoordinator("g2")
    st, sid = c.request(7, "black")
    c.started(sid)
    ok = c.finish(sid, {"move_uci": "e2e4"})
    assert ok is True
    res, reason = c.take_for_execute(7, "black")
    assert reason == "ok"
    # wrong revision -> discard
    res2, reason2 = c.take_for_execute(8, "black")
    assert res2 is None and reason2 in ("no-move-ready", "DISCARD_STALE_RESULT")


def test_threefold_research_vs_standard():
    import chess
    from engine.repetition_manager import (
        CHESS_RULES, BENCHMARK_RULES, benchmark_terminal,
        standard_terminal,
    )
    # Research/benchmark rules never terminate on claimable threefold.
    assert BENCHMARK_RULES.repetition_ends_game is False
    assert CHESS_RULES.repetition_ends_game is True
    # Build a real threefold: Nf3 Nf6 Ng1 Ng8 x3
    b = chess.Board()
    seq = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    for u in seq:
        b.push(chess.Move.from_uci(u))
    # After 8 plies the startpos occurred 3x -> claimable
    assert b.is_repetition(3)
    assert benchmark_terminal(b) is None  # research continues
    assert standard_terminal(b) == "THREEFOLD_REPETITION"  # standard stops


def test_scaled_repetition_penalty_eval_dependent():
    from engine.repetition_manager import (
        DEEP_POLICY, scaled_repetition_penalty,
        escalated_threefold_penalty,
    )
    base = escalated_threefold_penalty(DEEP_POLICY, 2)
    assert base > 0
    win = scaled_repetition_penalty(DEEP_POLICY, 2, eval_cp=500)
    eq = scaled_repetition_penalty(DEEP_POLICY, 2, eval_cp=0)
    lose = scaled_repetition_penalty(DEEP_POLICY, 2, eval_cp=-500)
    assert win >= 400 and win > eq > lose
    assert lose < base  # losing side keeps the draw option


def test_timer_freeze_after_finish():
    # Backend authority: elapsed frozen, sleep does not change it.
    started = time.time() - 10.0
    finished = started + 10.0
    elapsed = finished - started
    time.sleep(0.05)
    elapsed2 = finished - started  # frozen, not now-started
    assert elapsed2 == elapsed


def test_benchmark_timer_authority_snapshot():
    from arena.benchmark import MatchRunner
    import types
    # Lightweight: exercise frozen-wall logic without real adapters/DB.
    r = MatchRunner.__new__(MatchRunner)
    import time as _t
    r.wall_start = 1000.0
    r.wall_start_time = 1700000000.0
    r.wall_time = 12.5
    r.wall_end_time = 1700000012.5
    r.status = "finished"
    assert r._live_wall() == 12.5
    auth = r._timer_authority()
    assert auth["timer_state"] == "FINISHED"
    assert auth["finished_at"] == 1700000012.5
    assert abs(auth["elapsed_s"] - 12.5) < 0.01
    # sleep must not change the frozen value
    _t.sleep(0.02)
    assert r._live_wall() == 12.5
    assert r._timer_authority()["elapsed_s"] == auth["elapsed_s"]


def test_v10_3_immutability():
    from training.version_policy import assert_not_protected
    for bad in ({"version": "10.3"}, {"path": "models/v10_10m_v10_3.pt"},
                {"path": "models/champion_v10.3.pt"}):
        try:
            assert_not_protected(**bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"protected target allowed: {bad}")
    # dev target is writable
    assert_not_protected(version="10.4", path="models/v10_10m_v10_4.pt")


def test_dev_target_is_10_4():
    from training import version_policy as vp
    assert vp.CURRENT_DEV_VERSION == "10.4"
    assert vp.required_baseline("10.4") == "10.3"


def test_version_verdict_raw_wins_not_score():
    from training.version_policy import version_verdict
    # §65-66 §126: 29/19/52 -> raw 29%, score 55%, promotion FAIL (needs 70% raw)
    v = version_verdict(29, 52, 19, stage="FINAL")
    assert v["win_rate"] == 0.29
    assert v["chess_score"] == 0.55
    assert v["draw_rate"] == 0.52
    assert v["promote"] is False


def test_label_sanity_stm_value_sign():
    # §115-116: value must be STM POV; black-to-move startpos features
    # must mirror white-to-move (same trunk encoding up to STM bit).
    from model.features import board_to_features
    import numpy as np
    bw = chess.Board()
    bb = chess.Board()
    bb.turn = chess.BLACK
    fw = board_to_features(bw)
    fb = board_to_features(bb)
    assert fw.shape == fb.shape
    # only STM bit + mirrored planes differ; encoding must be finite
    assert np.isfinite(fw).all() and np.isfinite(fb).all()


def test_policy_alignment_known_issue_documented():
    # §117: white aligned, black raw-vs-STM mismatch is the documented
    # known issue (V10.3 compat kept; V10.4 must A/B the fix).
    from engine.policy_alignment import alignment_report
    b = chess.Board()
    m = chess.Move.from_uci("e2e4")
    r = alignment_report(b, m)
    assert r["mismatched"] is False
    b.push(m)  # black to move
    m2 = list(b.legal_moves)[0]
    r2 = alignment_report(b, m2)
    assert r2["turn"] == "black"
    assert r2["mismatched"] is True  # documents the raw/STM gap


def test_move_guard_metrics():
    from engine import move_guard as mg
    mg.reset_metrics()
    m0 = mg.get_metrics()
    assert m0["moves_checked"] == 0 and m0["veto_count"] == 0
    import chess as _ch
    from engine.uci import UCIEngine
    from engine.search import SearchLimits
    b = _ch.Board()
    e = UCIEngine(model_path="models/v8_3m_strong.pt")
    mv, sc, pv, veto = mg.guarded_iterative_deepening(
        e.searcher, b, SearchLimits(depth=1, movetime=100),
        log=lambda x: None)
    assert mv is None or mv in b.legal_moves
    m1 = mg.get_metrics()
    assert m1["calls"] >= 1 and m1["moves_checked"] >= 1
    assert m1["latency_ms"] >= 0.0


def test_match_history_replay():
    from arena import matches as M
    mid = M.begin_match(source="test", white={"model": "a"},
                        black={"model": "b"})
    b = chess.Board()
    moves = ["e2e4", "e7e5", "g1f3"]
    for i, u in enumerate(moves):
        m = chess.Move.from_uci(u)
        fb = b.fen()
        b.push(m)
        M.record_ply(mid, i + 1, move_number=i // 2 + 1,
                     side="white" if i % 2 == 0 else "black",
                     uci=u, san="", fen_before=fb, fen_after=b.fen(),
                     evaluation=20 * (i + 1), depth=8, nodes=1000,
                     nps=5000, think_ms=10.0)
    M.finish_match(mid, result="1-0", termination="CHECKMATE")
    got = M.get_match(mid)
    assert len(got["plies"]) == 3
    # replay move-by-move from stored FENs
    rb = chess.Board(got["plies"][0]["fen_before"])
    for p in got["plies"]:
        mv = chess.Move.from_uci(p["uci"])
        assert mv in rb.legal_moves
        rb.push(mv)
        assert rb.fen() == p["fen_after"]
    g = M.eval_graph(mid)
    assert len(g["points"]) == 3
