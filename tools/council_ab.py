"""Council A/B (§47-48): search-only vs search+council, same weights.

Judge = teacher best_move. Counts reviewed/overrides/correct/wrong/net
effect/latency. Writes reports/council_ab_v10_4.json.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
from config import MODELS_DIR
from engine.uci import UCIEngine
from engine.router import ThinkingEngine
from engine.search import SearchLimits
from training.train_v8_3m_strong import load_rows

CKPT = os.path.join(MODELS_DIR, "v10_10m_v10_4.pt")
DATA = os.path.join("data", "policy_ab_600.jsonl")
N, DEPTH, MT = 120, 4, 100


def main():
    rows = load_rows(DATA)[:N]
    uci = UCIEngine(model_path=CKPT)
    think = ThinkingEngine(uci=uci, log=lambda m: None)
    lim = SearchLimits(depth=DEPTH, movetime=MT)
    reviewed = overrides = correct = wrong = 0
    agree_s = agree_c = 0
    t_s = t_c = 0.0
    lat_s, lat_c = [], []
    n = 0
    for r in rows:
        try:
            b = chess.Board(r["fen"])
            teacher = chess.Move.from_uci(r["best_move"])
            if teacher not in b.legal_moves:
                continue
            t0 = time.perf_counter()
            a_s = think.analyze(b.copy(stack=True), lim, profile=None)
            # force search-only: temporarily drop council
            saved, think._council = think._council, None
            try:
                t1 = time.perf_counter()
                a0 = think.analyze(b.copy(stack=True), lim, profile=None)
                t2 = time.perf_counter()
            finally:
                think._council = saved
            # NOTE: analyze() with council already ran (t0..t1 includes it)
            t_c += 0  # measured below properly
            n += 1
            ms, mc = a0.best_move, a_s.best_move
            if ms is not None and ms in b.legal_moves:
                agree_s += (ms == teacher)
            if mc is not None and mc in b.legal_moves:
                agree_c += (mc == teacher)
                reviewed += 1
                rep = getattr(a_s, "council_report", None)
                if rep is not None and getattr(rep, "overridden", False):
                    overrides += 1
                    if mc == teacher and ms != teacher:
                        correct += 1
                    elif mc != teacher and ms == teacher:
                        wrong += 1
            # latency: re-run timed (search-only vs full) on subset
            if n <= 20:
                x0 = time.perf_counter()
                saved2, think._council = think._council, None
                try:
                    think.analyze(b.copy(stack=True), lim, profile=None)
                finally:
                    think._council = saved2
                x1 = time.perf_counter()
                think.analyze(b.copy(stack=True), lim, profile=None)
                x2 = time.perf_counter()
                lat_s.append((x1 - x0) * 1000)
                lat_c.append((x2 - x1) * 1000)
        except Exception as e:
            continue
    import statistics as S
    rep = {
        "ckpt": CKPT, "n": n, "depth": DEPTH, "movetime_ms": MT,
        "search_only_agreement": round(agree_s / max(1, n), 4),
        "council_agreement": round(agree_c / max(1, n), 4),
        "net_effect": round((agree_c - agree_s) / max(1, n), 4),
        "reviewed": reviewed, "overrides": overrides,
        "correct_overrides": correct, "wrong_overrides": wrong,
        "override_rate": round(overrides / max(1, reviewed), 4),
        "latency_search_ms_p50": round(S.median(lat_s), 1) if lat_s else None,
        "latency_council_ms_p50": round(S.median(lat_c), 1) if lat_c else None,
        "council_overhead_ms": (round(S.median(lat_c) - S.median(lat_s), 1)
                                if lat_s and lat_c else None),
    }
    json.dump(rep, open("reports/council_ab_v10_4.json", "w"), indent=2)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
