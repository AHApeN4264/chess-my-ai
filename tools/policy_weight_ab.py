import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
import json
import engine.search as S

POS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
    "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
    "r1bq1rk1/pp1pppbp/2np1np1/8/3NP3/2N1B3/PPPQ1PPP/R3KB1R w KQ - 0 9",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2bqkbn1/2pppppr/4n3/p1P5/3P4/5NP1/PP2PPBP/RNBQ1RK1 w - - 0 9",
]


def run(pol_w):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4_a06.pt", device="cpu")
    nodes = fmc = cut = 0
    moves = []
    orig = S.Searcher.search_root

    def patched(self, board, depth, alpha, beta, exclude=None):
        if pol_w is None:
            od = self.evaluator
            try:
                self.evaluator = _NoPolicy(od)
                return orig(self, board, depth, alpha, beta, exclude)
            finally:
                self.evaluator = od
        import engine.search as _S
        _old = None
        return orig(self, board, depth, alpha, beta, exclude)

    for fen in POS:
        s = Searcher(ev, hash_size_mb=16,
                     model_path="models/v10_10m_v10_4_a06.pt")
        if pol_w is None:
            s.evaluator = _NoPolicy(ev)
        else:
            s.evaluator = _ScaledPolicy(ev, pol_w)
        mv, _, _ = s.iterative_deepening(
            chess.Board(fen).copy(stack=True),
            SearchLimits(depth=6, movetime=200), depth_cap=6)
        nodes += s.stats.nodes
        fmc += s.stats.first_move_cutoffs
        cut += s.stats.cutoffs
        moves.append(mv.uci() if mv else None)
    return {"nodes": nodes,
            "first_move_cutoff_rate": round(fmc / max(1, cut), 3),
            "moves": moves}


class _NoPolicy:
    def __init__(self, ev):
        self._ev = ev
        self.__dict__.update(
            {k: v for k, v in ev.__dict__.items() if k != "policy_scores"})

    def __getattr__(self, n):
        if n == "policy_scores":
            raise AttributeError("disabled")
        return getattr(self._ev, n)

    def evaluate(self, b):
        return self._ev.evaluate(b)


class _ScaledPolicy:
    def __init__(self, ev, w):
        self._ev = ev
        self._w = w

    def __getattr__(self, n):
        return getattr(self._ev, n)

    def evaluate(self, b):
        return self._ev.evaluate(b)

    def policy_scores(self, board):
        pf, pt = self._ev.policy_scores(board)
        return pf * self._w / 120.0, pt * self._w / 120.0


def main():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev8 = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
    refs = []
    for fen in POS:
        s = Searcher(ev8, hash_size_mb=16,
                     model_path="models/v8_3m_strong.pt")
        mv, _, _ = s.iterative_deepening(
            chess.Board(fen).copy(stack=True),
            SearchLimits(depth=8, movetime=800), depth_cap=8)
        refs.append(mv.uci() if mv else None)
    out = {}
    for tag, w in (("off", None), ("x30", 30.0), ("x120", 120.0),
                   ("x300", 300.0)):
        r = run(w)
        ag = sum(1 for a, b in zip(r["moves"], refs) if a == b)
        r["agree_vs_v8ref"] = f"{ag}/{len(POS)}"
        out[tag] = r
    json.dump(out, open("reports/policy_weight_ab.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
