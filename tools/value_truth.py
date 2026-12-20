"""Game-truth value calibration (§13): decisive games -> winner is truth.

For each CHECKMATE game in a series: walk positions (every 3 plies),
evaluate with each model (STM POV), count sign agreement with the winner.
Also records large-error positions (|v| sign wrong late in game) into
value_hard candidates. Writes reports/value_truth_<series>.json
"""
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess


def load_games(series_id):
    c = sqlite3.connect('data/arena/arena.sqlite3')
    c.row_factory = sqlite3.Row
    rows = c.execute(
        'SELECT * FROM games WHERE series_id=? ORDER BY game_number',
        (series_id,)).fetchall()
    c.close()
    return [dict(r) for r in rows]


def main(series_id, out, step=3, max_games=60, extra_models=None,
         mine=True):
    from engine.fast_evaluate import FastNNUEEvaluator
    models = {
        "100k": "models/target_100k.pt",
        "v10.3": "models/v10_10m_v10_3.pt",
        "v10.4a01": "models/v10_10m_v10_4.pt",
    }
    models.update(extra_models or {})
    evs = {n: FastNNUEEvaluator(p, device="cpu") for n, p in models.items()}
    games = load_games(series_id)
    stat = {n: {"n": 0, "sign_ok": 0, "mae_win": []} for n in models}
    hard = []
    dec = 0
    for g in games[:max_games]:
        if g["result"] not in ("WIN", "loss", "LOSS", "win"):
            pass
        res = str(g["result"]).upper()
        if res not in ("WIN", "LOSS"):
            continue
        # winner color: result is from A's perspective? games table stores
        # white_model/black_model + result. Check: result_detail 'model_a won'
        det = str(g.get("result_detail", ""))
        wm, bm = g["white_model"], g["black_model"]
        if "model_a won" in det:
            # need a_is_white: infer from match config is hard; use outcome:
            # reconstruct final board, outcome().winner is truth.
            pass
        try:
            b = chess.Board(g["initial_fen"])
            moves = (g["moves_uci"] or "").split()
            for u in moves:
                b.push(chess.Move.from_uci(u))
        except Exception:
            continue
        oc = b.outcome()
        if oc is None or oc.winner is None:
            continue
        dec += 1
        winner = oc.winner
        b2 = chess.Board(g["initial_fen"])
        ply = 0
        for u in moves:
            try:
                m = chess.Move.from_uci(u)
                if m not in b2.legal_moves:
                    break
                # evaluate BEFORE the move (side to move's perspective)
                if ply % step == 0:
                    for n, ev in evs.items():
                        try:
                            v = int(ev.evaluate(b2))
                        except Exception:
                            continue
                        # STM POV: positive means side-to-move is better.
                        # Truth: side-to-move == winner -> expect v>0.
                        expect_pos = (b2.turn == winner)
                        # only count clear positions (ignore first 6 plies)
                        if ply >= 6:
                            st = stat[n]
                            st["n"] += 1
                            ok = (v > 0) == expect_pos if v != 0 else False
                            st["sign_ok"] += 1 if ok else 0
                            if ply >= len(moves) - 12 and not ok:
                                hard.append({
                                    "fen": b2.fen(), "model": n,
                                    "value": v, "expect_pos": expect_pos,
                                    "game": g["game_number"],
                                    "series": series_id,
                                })
                b2.push(m)
                ply += 1
            except Exception:
                break
    rep = {"series": series_id, "decisive_games": dec, "models": {}}
    for n, st in stat.items():
        rep["models"][n] = {
            "positions": st["n"],
            "sign_accuracy": round(st["sign_ok"] / max(1, st["n"]), 3),
        }
    rep["value_hard_mined"] = len(hard)
    json.dump(rep, open(out, "w"), indent=1)
    if hard and mine:
        hp = os.path.join("data", "value_hard.jsonl")
        seen = set()
        with open(hp, "a", encoding="utf-8") as f:
            for h in hard:
                if h["fen"] not in seen:
                    seen.add(h["fen"])
                    f.write(json.dumps(h) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="?", default="match_1789518131283")
    ap.add_argument("out", nargs="?",
                    default=None)
    ap.add_argument("--extra", default="",
                    help="name=path,name=path extra models")
    ap.add_argument("--no-mine", action="store_true",
                    help="skip appending to value_hard.jsonl")
    a = ap.parse_args()
    out = a.out or f"reports/value_truth_{a.series}.json"
    extra = {}
    if a.extra:
        for chunk in a.extra.split(","):
            k, v = chunk.split("=", 1)
            extra[k.strip()] = v.strip()
    main(a.series, out, extra_models=extra, mine=not a.no_mine)
