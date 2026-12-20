"""TT + transposition audit (§52-54): reuse test, transposition suite,
probe/store sanity. Writes reports/tt_audit.json
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
import json


def search(ev_path, fen, depth=5, mt=200):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator(ev_path, device="cpu")
    s = Searcher(ev, hash_size_mb=16, model_path=ev_path)
    mv, sc, _ = s.iterative_deepening(
        chess.Board(fen).copy(stack=True),
        SearchLimits(depth=depth, movetime=mt), depth_cap=depth)
    return s, (mv.uci() if mv else None)


def main():
    mp = "models/v10_10m_v10_4_a05.pt"
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator(mp, device="cpu")
    # 1. same-position reuse (OFF-BOOK middlegame): 2nd search must show
    # tt_hits>0 and ideally fewer nodes.
    s = Searcher(ev, hash_size_mb=16, model_path=mp)
    fen = ("r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9")
    s.iterative_deepening(chess.Board(fen).copy(stack=True),
                          SearchLimits(depth=5, movetime=300), depth_cap=5)
    n1 = s.stats.nodes
    h1 = s.stats.tt_hits
    s.stats = s.stats.__class__()
    s.iterative_deepening(chess.Board(fen).copy(stack=True),
                          SearchLimits(depth=5, movetime=300), depth_cap=5)
    reuse = {"nodes_first": n1, "nodes_second": s.stats.nodes,
             "tt_hits_first": h1, "tt_hits_second": s.stats.tt_hits}
    # 2. transposition suite: same board via different move orders.
    # Pair A: 1.e4 e5 2.Nf3  ==  1.Nf3 e5?? no. Use: Sicilian transposition
    # 1.e4 c5 2.Nf3 d6 3.d4 == 1.Nf3 d6 2.e4 c5 3.d4? (colors/turn equal)
    # OFF-BOOK transpositions (book short-circuit stores nothing).
    pairs = [
        (["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4",
          "g8f6", "b1c3", "a7a6"],
         ["g1f3", "d7d6", "e2e4", "c7c5", "d2d4", "c5d4", "f3d4",
          "g8f6", "b1c3", "a7a6"]),
        (["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "c1d2",
          "e8g8", "e2e4", "d7d5"],
         ["c2c4", "e7e6", "b1c3", "f8b4", "d2d4", "g8f6", "c1d2",
          "e8g8", "e2e4", "d7d5"]),
    ]
    trans = []
    for i, (la, lb) in enumerate(pairs):
        ba = chess.Board()
        bb = chess.Board()
        oka = okb = True
        for u in la:
            m = chess.Move.from_uci(u)
            if m not in ba.legal_moves:
                oka = False
                break
            ba.push(m)
        for u in lb:
            m = chess.Move.from_uci(u)
            if m not in bb.legal_moves:
                okb = False
                break
            bb.push(m)
        same = bool(oka and okb) and (ba.fen() == bb.fen())
        hit = None
        if same:
            s = Searcher(ev, hash_size_mb=16, model_path=mp)
            s.iterative_deepening(
                ba.copy(stack=True),
                SearchLimits(depth=4, movetime=150), depth_cap=4)
            h0 = s.stats.tt_hits
            # second search of TRANSPOSED position, SAME searcher/TT:
            # root probe must hit.
            from engine.search import SearchLimits as SL
            key = s.tt.zobrist(bb)
            ent = s.tt.probe(key)
            hit = bool(ent is not None)
        trans.append({"pair": i, "same_fen": same, "tt_hit": hit})
    rep = {"reuse": reuse, "transpositions": trans}
    # 3. Zobrist sanity: different positions -> different keys
    from engine.transposition import TranspositionTable
    tt = TranspositionTable(size_mb=16)
    keys = {tt.zobrist(chess.Board(f)) for f in
            [chess.STARTING_FEN,
             "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
             "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w Kkq - 0 1"]}
    rep["zobrist_distinct"] = len(keys) == 3
    json.dump(rep, open("reports/tt_audit.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
