"""Teacher-verified correction benchmark (§7-9, §65).

Game result is NOT optimal-move truth. Verification = v8 depth-8 search:
  correction set: baseline(a02) top1 scores >=150cp WORSE than teacher best
  negative set:   baseline top1 == teacher best (council must not break)
Sources: white-loss games, disagree_hard, mate suite, quiet sample.
Measures per-agent veto precision + override correctness, feeds trust DB.
Writes reports/correction_bench.json
"""
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess

BASE = "models/v10_10m_v10_4_a02.pt"
TEACH = "models/v8_3m_strong.pt"
GAP_CP = 150


def search_top(ev_path, fen, depth, mt):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator(ev_path, device="cpu")
    s = Searcher(ev, hash_size_mb=16, model_path=ev_path)
    try:
        mv, sc, _ = s.iterative_deepening(
            chess.Board(fen).copy(stack=True),
            SearchLimits(depth=depth, movetime=mt), depth_cap=depth)
    except Exception:
        return None, None
    return (mv.uci() if mv else None), (float(sc) if sc is not None else 0.0)


def teacher_verify(fen, top1_uci=None):
    """Returns (teacher_best_uci, {uci: score}) via teacher search.

    Best from a single depth-7 search; the baseline top1 is scored by a
    depth-6 search from its child (negated) so the gap is apples-to-apples
    teacher-depth verified. No game result used as truth (§65).
    """
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    from engine.v8_engine import V8Engine
    ev = FastNNUEEvaluator(TEACH, device="cpu")
    s = Searcher(ev, hash_size_mb=64, model_path=TEACH)
    b = chess.Board(fen)
    try:
        ana = V8Engine(s, model_path=TEACH, log=lambda _: None).analyze(
            b.copy(stack=True), SearchLimits(depth=7, movetime=500),
            depth_cap=7)
    except Exception:
        return None, {}
    if ana.best_move is None or ana.best_move not in b.legal_moves:
        return None, {}
    scores = {ana.best_move.uci(): float(ana.score or 0.0)}
    if top1_uci and top1_uci != ana.best_move.uci():
        try:
            m = chess.Move.from_uci(top1_uci)
            if m in b.legal_moves:
                c = b.copy(stack=False)
                c.push(m)
                s2 = Searcher(ev, hash_size_mb=64, model_path=TEACH)
                _, sc, _ = s2.iterative_deepening(
                    c, SearchLimits(depth=6, movetime=400), depth_cap=6)
                scores[top1_uci] = -float(sc or 0.0)
        except Exception:
            pass
    return ana.best_move.uci(), scores


GATE_SERIES = ("match_1789546657152",   # a03 gate
               "match_1789553465093",   # a04 gate
               "match_1789554672769")   # a05 gate


def collect():
    fens = []
    # decisive-loss late positions (a03/a04/a05 gates)
    c = sqlite3.connect("data/arena/arena.sqlite3")
    c.row_factory = sqlite3.Row
    rows = []
    for sid in GATE_SERIES:
        try:
            rows.extend(c.execute(
                "SELECT initial_fen, moves_uci FROM games "
                "WHERE series_id=? AND result='LOSS'", (sid,)).fetchall())
        except Exception:
            continue
    c.close()
    for r in rows:
        try:
            b = chess.Board(r["initial_fen"])
            moves = (r["moves_uci"] or "").split()
            # filter by side-to-move==winner later; take all, verify after
            for i in range(8, len(moves) - 6, 6):
                t = chess.Board(r["initial_fen"])
                for u in moves[:i]:
                    t.push(chess.Move.from_uci(u))
                fens.append(t.fen())
                if len(fens) >= 500:
                    break
        except Exception:
            continue
        if len(fens) >= 500:
            break
    # disagree hard
    try:
        dis = json.load(open("data/a02_disagree_hard.json"))["fens"]
        for it in dis[:150]:
            f = it if isinstance(it, str) else it.get("fen")
            if f:
                fens.append(f)
    except Exception:
        pass
    # conversion failures (a05 winning->draw/loss leaks, §73)
    try:
        with open("data/a06_conv_fail.jsonl", encoding="utf-8") as fh:
            for line in fh:
                try:
                    f = json.loads(line).get("fen")
                    if f:
                        fens.append(f)
                except Exception:
                    continue
                if len(fens) >= 650:
                    break
    except Exception:
        pass
    # white-loss drop positions (a04 forensic, §10): replay to the
    # drop ply and take the FEN.
    try:
        wf = json.load(open("reports/white_forensic_a04.json"))
        cmap = {}
        try:
            cc = sqlite3.connect("data/arena/arena.sqlite3")
            cc.row_factory = sqlite3.Row
            for r in cc.execute(
                    "SELECT game_number, initial_fen, moves_uci FROM games "
                    "WHERE series_id='match_1789553465093'"):
                cmap[r["game_number"]] = r
            cc.close()
        except Exception:
            pass
        for g in wf.get("games", []):
            d = g.get("drop") or {}
            if not d:
                continue
            rec = cmap.get(g.get("game"))
            if not rec:
                continue
            try:
                b = chess.Board(rec["initial_fen"])
                for u in (rec["moves_uci"] or "").split()[:d.get("ply", 0)]:
                    m = chess.Move.from_uci(u)
                    if m not in b.legal_moves:
                        break
                    b.push(m)
                fens.append(b.fen())
            except Exception:
                continue
    except Exception:
        pass
    # dedup, cap
    seen = []
    seen_set = set()
    for f in fens:
        if f not in seen_set:
            seen_set.add(f)
            seen.append(f)
    return seen[:650]


def main():
    from engine.agents.base import CandidateMove
    from engine.agents.council import MoveCouncil
    from engine.fast_evaluate import FastNNUEEvaluator
    cand = collect()
    print(f"collected {len(cand)} candidate positions", flush=True)
    ev = FastNNUEEvaluator(BASE, device="cpu")
    council = MoveCouncil(log=lambda m: None)
    corr, neg = [], []
    agent_stats = {}
    ckpt_path = "reports/correction_bench_ckpt.jsonl"
    done = set()
    if os.path.isfile(ckpt_path):
        try:
            with open(ckpt_path, encoding="utf-8") as _cf:
                for _line in _cf:
                    try:
                        _r = json.loads(_line)
                        done.add(_r.get("fen"))
                        (corr if _r.get("cls") == "corr" else neg).append(
                            _r["item"])
                    except Exception:
                        pass
        except Exception:
            pass
    _ck = open(ckpt_path, "a", encoding="utf-8")
    for i, fen in enumerate(cand):
        if len(corr) >= 150 and len(neg) >= 100:
            break
        if fen in done:
            continue
        try:
            b = chess.Board(fen)
            if b.is_game_over():
                continue
            top1, sc1 = search_top(BASE, fen, 5, 150)
            if top1 is None:
                continue
            tb, scores = teacher_verify(fen, top1)
            if tb is None or top1 not in scores or tb not in scores:
                continue
            gap = scores[tb] - scores[top1]
            if gap >= GAP_CP and len(corr) < 150:
                it = {"fen": fen, "top1": top1, "best": tb,
                      "gap": round(gap, 1)}
                corr.append(it)
                _ck.write(json.dumps({"fen": fen, "cls": "corr",
                                      "item": it}) + "\n")
            elif top1 == tb and len(neg) < 100:
                it = {"fen": fen, "top1": top1}
                neg.append(it)
                _ck.write(json.dumps({"fen": fen, "cls": "neg",
                                      "item": it}) + "\n")
        except Exception:
            continue
        if (i + 1) % 25 == 0:
            _ck.flush()
            print(f"verified {i+1}/{len(cand)} corr={len(corr)} "
                  f"neg={len(neg)}", flush=True)
    _ck.close()
    print(f"correction={len(corr)} negative={len(neg)}", flush=True)

    def run_set(items, is_corr):
        res = {"n": 0, "overrides": 0, "correct": 0, "broken": 0,
               "outcomes": []}
        for it in items:
            try:
                b = chess.Board(it["fen"])
                top1, sc1 = search_top(BASE, it["fen"], 5, 150)
                if top1 is None:
                    continue
                cands = [CandidateMove(
                    move=chess.Move.from_uci(top1), base_score=sc1,
                    nn_score=float(ev.evaluate(b)))]
                # add teacher best as 2nd candidate so council CAN choose it
                if is_corr and it["best"] != top1:
                    cands.append(CandidateMove(
                        move=chess.Move.from_uci(it["best"]),
                        base_score=sc1 - it["gap"], nn_score=0.0))
                rep = council.review(
                    b, cands, nn_eval=lambda x: float(ev.evaluate(x)),
                    current_eval_cp=float(ev.evaluate(b)), budget_ms=150.0)[1]
                res["n"] += 1
                over = bool(rep.overridden)
                good = bool(is_corr and over and rep.chosen == it["best"])
                bad = bool((is_corr and over and rep.chosen != it["best"])
                           or (not is_corr and over))
                if over:
                    res["overrides"] += 1
                if good:
                    res["correct"] += 1
                if bad:
                    res["broken"] += 1
                res["outcomes"].append({
                    "fen": it["fen"], "is_corr": bool(is_corr),
                    "overridden": over, "correct": good, "broken": bad,
                    "chosen": rep.chosen,
                    "vetoes": rep.vetoes,
                    "agent_ms": dict(rep.agent_ms or {}),
                    "latency_ms": float(rep.total_ms or 0.0)})
                for ag, ms in (rep.agent_ms or {}).items():
                    a = agent_stats.setdefault(ag, {"n": 0, "ms": 0.0})
                    a["n"] += 1
                    a["ms"] += ms
            except Exception:
                continue
        return res

    corr_res = run_set(corr, True)
    neg_res = run_set(neg, False)
    out = {"correction": {k: v for k, v in corr_res.items()
                          if k != "outcomes"},
           "negative": {k: v for k, v in neg_res.items()
                        if k != "outcomes"},
           "correction_n": len(corr), "negative_n": len(neg)}
    json.dump({"corr_outcomes": corr_res["outcomes"],
               "neg_outcomes": neg_res["outcomes"]},
              open("reports/correction_outcomes.json", "w"), indent=1)
    # feed trust DB from per-item outcomes (§6): council-level +
    # per-agent veto attribution (veto on teacher-best = false veto).
    try:
        from engine.agents import trust as _t
        for oc in corr_res["outcomes"] + neg_res["outcomes"]:
            lat = oc.get("latency_ms", 0.0)
            if oc["is_corr"] and oc["correct"]:
                _t.record("council", True, latency_ms=lat,
                          score_delta=150.0)
            elif oc["overridden"] and not oc["correct"]:
                _t.record("council", False, latency_ms=lat)
            for v in (oc.get("vetoes") or []):
                ag = v.get("agent", "?")
                # vetoed move == verified best -> false veto
                mv = v.get("move")
                best = None
                for src in (corr, neg):
                    for it in src:
                        if it["fen"] == oc["fen"]:
                            best = it.get("best", it.get("top1"))
                _t.record(ag, mv != best, latency_ms=0.0, veto=True,
                          false_veto=(mv == best))
        for ag in ("tactical", "opponent", "draw_guard", "conversion",
                   "defense", "consistency", "mate", "legality",
                   "blunder", "repetition", "endgame", "kingsafety",
                   "strategic", "pawn"):
            try:
                _t.transition(ag)
            except Exception:
                pass
        _t.transition("council")
        out["trust"] = _t.all_scorecards()
        out["agent_latency"] = agent_stats
    except Exception as e:
        out["trust_error"] = str(e)
    json.dump(out, open("reports/correction_bench.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "trust"},
                     indent=1))
    print("TRUST:", json.dumps(out.get("trust", {}), indent=1)[:2000])


if __name__ == "__main__":
    main()
