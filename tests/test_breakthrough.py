"""Breakthrough-stage regression tests (§130).

Fast unit checks + report-value guards (no full matches here):
- trust transitions (synthetic records, DB backed up/restored)
- planner cannot override while untrusted (advisory gate)
- batch vs scalar evaluation equivalence (GPU, tiny sample)
- TT transposition hit (off-book pair)
- per-move eval persistence (store roundtrip, synthetic plies)
- winning->draw classification (synthetic game_records)
- white-collapse guard (recorded bests must show no 3/22 repeat)
- parent selection (best=a04-class case, rejected never selected)
- perf: leaf_batch_calls>0 proof lives in reports/batched_search_ab.json
"""
import json
import os

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_trust_transitions():
    from engine.agents import trust as T
    bak = None
    if os.path.isfile(T._TRUST_PATH):
        with open(T._TRUST_PATH, encoding="utf-8") as f:
            bak = f.read()
    try:
        T.reset("test_agent_xyz")
        for _ in range(60):
            T.record("test_agent_xyz", True, latency_ms=5.0,
                     score_delta=10.0)
        old, new = T.transition("test_agent_xyz")
        assert new == "TRUSTED", (old, new)
        sc = T.scorecard("test_agent_xyz")
        assert sc["precision"] == 1.0 and sc["sample"] == 60
        T.reset("test_agent_xyz")
        for _ in range(60):
            T.record("test_agent_xyz", False, veto=True, false_veto=True)
        _, new2 = T.transition("test_agent_xyz")
        assert new2 in ("RESTRICTED", "PROBATION", "EXPERIMENTAL"), new2
    finally:
        T.reset("test_agent_xyz")
        if bak is not None:
            with open(T._TRUST_PATH, "w", encoding="utf-8") as f:
                f.write(bak)


def test_planner_cannot_override_while_untrusted():
    from engine.agents.base import CandidateMove
    from engine.agents.council import MoveCouncil
    b = chess.Board()
    moves = list(b.legal_moves)[:4]
    cands = [CandidateMove(move=m, base_score=100.0 - i * 10, nn_score=50.0)
             for i, m in enumerate(moves)]
    future = {"candidates": [
        {"move": moves[0].uci(), "refutation": -500.0,
         "replies_considered": 3, "confidence": 0.9,
         "draw_risk": 2, "conversion": 150.0}]}
    mc = MoveCouncil(log=lambda m: None)
    mv, rep = mc.review(b, list(cands), nn_eval=lambda x: 50.0,
                        current_eval_cp=300.0, budget_ms=150.0,
                        future=future, future_advisory=True)
    assert (mv.uci() if mv else None) == moves[0].uci()


def test_batch_vs_scalar_equivalence():
    import torch
    if not torch.cuda.is_available():
        return  # §233: no GPU claims without GPU
    from engine.evaluate import NeuralEvaluator
    from engine.fast_evaluate import FastNNUEEvaluator
    from model.network import build_gen_model
    ckpt = os.path.join(ROOT, "models", "v10_10m_v10_4_a05.pt")
    sd = torch.load(ckpt, map_location="cpu",
                    weights_only=False).get("model_state_dict")
    model = build_gen_model("10M", device="cuda")
    model.load_state_dict(sd, strict=False)
    tev = NeuralEvaluator(model, device="cuda")
    cev = FastNNUEEvaluator(ckpt, device="cpu")
    fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"]
    for fen in fens:
        b = chess.Board(fen)
        assert int(tev.evaluate(b)) == int(cev.evaluate(b)), fen
    bs = [chess.Board(f) for f in fens]
    r1 = [int(x) for x in tev.evaluate_batch(bs)]
    r0 = [int(cev.evaluate(b)) for b in bs]
    assert r1 == r0


def test_tt_transposition_after_irreversible_move():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    mp = os.path.join(ROOT, "models", "v10_10m_v10_4_a05.pt")
    ev = FastNNUEEvaluator(mp, device="cpu")
    s = Searcher(ev, hash_size_mb=16, model_path=mp)
    ba = chess.Board()
    for u in ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4",
              "g8f6", "b1c3", "a7a6"]:
        ba.push(chess.Move.from_uci(u))
    s.iterative_deepening(ba.copy(stack=True),
                          SearchLimits(depth=4, movetime=200), depth_cap=4)
    bb = chess.Board()
    for u in ["g1f3", "d7d6", "e2e4", "c7c5", "d2d4", "c5d4", "f3d4",
              "g8f6", "b1c3", "a7a6"]:
        bb.push(chess.Move.from_uci(u))
    assert ba.fen() == bb.fen()
    assert s.tt.search_key(ba) == s.tt.search_key(bb)
    assert s.tt.probe(s.tt.search_key(ba)) is not None
    assert s.tt.probe(s.tt.search_key(bb)) is not None


def test_plies_persistence():
    import arena.store as _store
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "t.sqlite3")
        st = _store.ArenaStore(db_path)
        plies = [{"mover": "white", "uci": "e2e4", "score_stm": 20,
                  "depth": 4, "nodes": 100, "nps": 2000}]
        st.record_game(series_id="test", game_number=1, white_model="a",
                       black_model="b", initial_fen=chess.STARTING_FEN,
                       moves_uci=["e2e4"], result="DRAW", plies=plies)
        import sqlite3
        connection = sqlite3.connect(db_path)
        try:
            row = connection.execute(
                "SELECT plies_json FROM games").fetchone()
        finally:
            connection.close()
        assert row is not None and row[0] is not None
        assert json.loads(row[0])[0]["uci"] == "e2e4"


def test_winning_draw_classification():
    import tempfile
    from tools.postmortem_gate import analyze
    games = [{
        "number": 1, "white_model": "a", "black_model": "b",
        "initial_fen": chess.STARTING_FEN,
        "moves_uci": ["e2e4", "e7e5"], "result": "DRAW",
        "result_detail": "", "termination": "MAX_PLIES",
        "draw_reason": "", "max_plies": True, "shuffle_events": 0,
        "plies": [
            {"mover": "white", "uci": "e2e4", "score_stm": 400,
             "depth": 5, "nodes": 100, "nps": 1000},
            {"mover": "black", "uci": "e7e5", "score_stm": 50,
             "depth": 5, "nodes": 100, "nps": 1000}],
    }]
    rep = {"game_records": games, "candidate": "a", "baseline": "b"}
    with tempfile.NamedTemporaryFile("w", suffix=".json",
                                     delete=False) as tf:
        json.dump(rep, tf)
        tp = tf.name
    out = tp + ".out.json"
    analyze(tp, out)
    d = json.load(open(out))
    assert d["winning_to_draw"]["n"] == 1
    assert d["advantage_conversion"]["300"]["reached"] == 1
    os.remove(tp)
    os.remove(out)


def test_white_collapse_guard():
    # Recorded bests must never repeat a 3/22 white collapse: white
    # win-rate of the current best Gate-A attempt >= 15%.
    gate = json.load(open(os.path.join(
        ROOT, "reports", "gate_v10_4_a04_vs_v10_3_A100.json")))
    w = (gate.get("colour_split") or {}).get("white", {})
    wr = float(w.get("W", 0)) / max(1, int(w.get("games", 0)))
    assert wr >= 0.15, w


def test_parent_selection_best_not_last():
    from training.orchestrate import select_parent
    state = {"history": [
        {"id": "v10.4-a02", "ckpt": "m2",
         "scorecard": "reports/scorecard_v10_4_a02.json",
         "game_truth_sign": 0.894, "gate_win_rate": 0.31},
        {"id": "v10.4-a03", "ckpt": "m3",
         "scorecard": "reports/scorecard_v10_4_a03.json",
         "game_truth_sign": 0.867, "gate_win_rate": 0.14},
        {"id": "v10.4-a04", "ckpt": "m4",
         "scorecard": "reports/scorecard_v10_4_a04.json",
         "game_truth_sign": 0.879, "gate_win_rate": 0.43},
    ]}
    bid, ckpt, pareto, rej = select_parent(state)
    assert bid == "v10.4-a04", bid
    assert "v10.4-a03" in rej  # rejected never selected
    assert bid not in rej
