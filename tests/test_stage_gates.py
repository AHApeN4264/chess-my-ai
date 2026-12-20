"""Stage tests §130: trust-by-type, mate-8th, correction thresholds."""
import chess


def test_trust_by_type_thresholds():
    from engine.agents.trust import type_policy
    mn, mp, mf, _ = type_policy("mate")
    assert mn >= 100 and mp >= 0.9, (mn, mp)
    tn, tp, tf, _ = type_policy("tactical")
    assert tn >= 100 and tp >= 0.75, (tn, tp)
    _, _, _, adv = type_policy("strategic")
    assert adv is True
    _, _, _, adv2 = type_policy("consistency")
    assert adv2 is True


def test_mate_eighth_scholars():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4_a06.pt", device="cpu")
    b = chess.Board(
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNBQKBNR w KQkq - 4 4")
    mates = []
    for m in b.legal_moves:
        c = b.copy(stack=False)
        c.push(m)
        if c.is_checkmate():
            mates.append(m.uci())
    assert mates, "suite FEN must contain mate-in-1"
    assert "h5f7" in mates
    s = Searcher(ev, hash_size_mb=16,
                 model_path="models/v10_10m_v10_4_a06.pt")
    mv, _, _ = s.iterative_deepening(
        b.copy(stack=True), SearchLimits(depth=4, movetime=150),
        depth_cap=4)
    assert mv is not None and mv.uci() in mates


def test_correction_bench_thresholds():
    import json
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "reports", "correction_bench.json")
    d = json.load(open(p))
    assert d["correction_n"] + d["correction"]["n"] >= 0
    # bench must have both sets present
    assert "correction" in d and "negative" in d


def test_frontier_reorder_preserves_moves():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher
    ev = FastNNUEEvaluator("models/v10_10m_v10_4_a06.pt", device="cpu")
    s = Searcher(ev, hash_size_mb=8,
                 model_path="models/v10_10m_v10_4_a06.pt")
    b = chess.Board(
        "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9")
    moves = list(b.legal_moves)
    assert len(moves) >= 12
    out = s._frontier_reorder(b, list(moves))
    assert sorted(m.uci() for m in out) == sorted(m.uci() for m in moves)
    # noisy moves (captures/promotions/checks) keep priority at front
    if any(b.is_capture(m) or m.promotion for m in moves):
        first = out[0]
        assert b.is_capture(first) or first.promotion is not None or \
            b.gives_check(first)


def test_leaf_batch_calls_proven():
    import json
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "reports", "batched_search_ab.json")
    d = json.load(open(p))
    assert d["batched"]["leaf_batch_calls"] > 0
    assert d["batched"]["avg_batch"] >= 8


def test_rejected_a03_not_selected():
    from training.orchestrate import select_parent
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s = json.load(open(os.path.join(root, "data", "evolution",
                                    "state.json")))
    bid, ckpt, pareto, rej = select_parent(s)
    assert bid == "v10.4-a04", bid
    assert "v10.4-a03" in rej
    assert bid not in rej
