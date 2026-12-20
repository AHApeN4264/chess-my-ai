"""White-collapse forensic (§10): for each a03 white loss, find
- opening (first 6 plies ECO-ish tag via piece moves)
- first eval drop (v8 teacher, STM cp, threshold 120cp over 4 plies)
- first bad policy decision (candidate search top1 vs teacher top1 @d5)
- overextension/king-exposure/sacrifice/trade flags at the drop
Writes reports/white_forensic_a03.json
"""
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess

SERIES = "match_1789553465093"
CANDIDATE_LABEL = "v10.4-candidate"
CAND = "v10.4-candidate"
DROP_CP = 120


def teacher_eval(ev, board):
    try:
        return float(ev.evaluate(board))
    except Exception:
        return 0.0


def main():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    teach = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
    cand_ev = FastNNUEEvaluator("models/v10_10m_v10_4_a03.pt", device="cpu")
    c = sqlite3.connect("data/arena/arena.sqlite3")
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "SELECT game_number, moves_uci, result, result_detail FROM games "
        "WHERE series_id=? ORDER BY game_number", (SERIES,)).fetchall()
    c.close()
    out = {"series": SERIES, "games": []}
    for r in rows:
        if r["white_model"] if "white_model" in r.keys() else None:
            pass
        # need white_model; re-query
        break
    c = sqlite3.connect("data/arena/arena.sqlite3")
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "SELECT game_number, white_model, moves_uci, result, initial_fen "
        "FROM games WHERE series_id=? ORDER BY game_number",
        (SERIES,)).fetchall()
    c.close()
    n = 0
    for r in rows:
        if r["white_model"] != CAND or r["result"] != "LOSS":
            continue
        n += 1
        moves = (r["moves_uci"] or "").split()
        try:
            b = chess.Board(r["initial_fen"])
        except Exception:
            b = chess.Board()
        evals = []
        for u in moves:
            m = chess.Move.from_uci(u)
            if m not in b.legal_moves:
                break
            evals.append(teacher_eval(teach, b))
            b.push(m)
        # first white eval drop: white STM eval falls DROP_CP within 4 plies
        drop = None
        whites = [(i, e) for i, e in enumerate(evals) if i % 2 == 0]
        for k in range(1, len(whites)):
            if whites[k - 1][1] - whites[k][1] >= DROP_CP:
                drop = {"ply": whites[k][0], "before": whites[k - 1][1],
                        "after": whites[k][1]}
                break
        rec = {"game": r["game_number"], "plies": len(moves),
               "opening": " ".join(moves[:6]), "drop": drop, "flags": {}}
        if drop is not None:
            try:
                bb = chess.Board(r["initial_fen"])
            except Exception:
                bb = chess.Board()
            for u in moves[:drop["ply"]]:
                bb.push(chess.Move.from_uci(u))
            # policy comparison at drop point
            s1 = Searcher(cand_ev, hash_size_mb=16,
                          model_path="models/v10_10m_v10_4_a03.pt")
            try:
                cm, _, _ = s1.iterative_deepening(
                    bb.copy(stack=True),
                    SearchLimits(depth=5, movetime=150), depth_cap=5)
            except Exception:
                cm = None
            s2 = Searcher(teach, hash_size_mb=16,
                          model_path="models/v8_3m_strong.pt")
            try:
                tm, _, _ = s2.iterative_deepening(
                    bb.copy(stack=True),
                    SearchLimits(depth=5, movetime=150), depth_cap=5)
            except Exception:
                tm = None
            played = chess.Move.from_uci(moves[drop["ply"]])
            rec["policy"] = {
                "played": played.uci(),
                "cand_top1": cm.uci() if cm else None,
                "teacher_top1": tm.uci() if tm else None,
                "played_is_cand_top1": bool(cm and played == cm),
                "played_is_teacher_top1": bool(tm and played == tm),
            }
            # flags at drop: king exposure, sacrifice, trade, horizon
            try:
                ksq = bb.king(chess.WHITE)
                rec["flags"]["king_advanced"] = bool(
                    ksq is not None and chess.square_rank(ksq) > 1)
                rec["flags"]["played_capture"] = bool(
                    bb.is_capture(played))
                rec["flags"]["played_check"] = bool(
                    bb.gives_check(played))
                pc = bb.piece_at(played.from_square)
                rec["flags"]["played_piece"] = chess.piece_name(
                    pc.piece_type) if pc else None
                # material before drop (white perspective)
                mat = sum({chess.PAWN: 100, chess.KNIGHT: 320,
                           chess.BISHOP: 330, chess.ROOK: 500,
                           chess.QUEEN: 900}.get(p.piece_type, 0)
                          * (1 if p.color == chess.WHITE else -1)
                          for p in bb.piece_map().values())
                rec["flags"]["material_white_cp"] = mat
            except Exception:
                pass
        out["games"].append(rec)
        print(f"game {r['game_number']}: plies={len(moves)} drop={drop is not None}",
              flush=True)
    # aggregate
    agg = {"n": len(out["games"]), "with_drop": 0, "played_not_candtop1": 0,
           "played_not_teachertop1": 0, "king_advanced": 0,
           "played_capture": 0, "played_check": 0}
    for g in out["games"]:
        if g["drop"]:
            agg["with_drop"] += 1
        p = g.get("policy") or {}
        if p and not p["played_is_cand_top1"]:
            agg["played_not_candtop1"] += 1
        if p and not p["played_is_teacher_top1"]:
            agg["played_not_teachertop1"] += 1
        f = g.get("flags", {})
        for k in ("king_advanced", "played_capture", "played_check"):
            agg[k] += 1 if f.get(k) else 0
    out["aggregate"] = agg
    _out = os.environ.get("WF_OUT", "reports/white_forensic_a03.json")
    json.dump(out, open(_out, "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
