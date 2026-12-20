"""Auto-postmortem (§69): turning-point analysis for gate game_records.

Reads a tools_gate_v10_4 report; writes termination split, decisive-game
profiles (length, winner colour, shuffle/cycle load), max-length sterility,
and a mined hard-position list (endgames from decisive losses + late
max-length positions) for the next attempt's hard mix.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
from collections import Counter


def synthesize_teacher_plies(games, teacher_path="models/v8_3m_strong.pt"):
    """Post-hoc teacher evals (§28): replay each game with static teacher
    eval per ply. Marks plies teacher_posthoc=true (not live search)."""
    from engine.fast_evaluate import FastNNUEEvaluator
    ev = FastNNUEEvaluator(teacher_path, device="cpu")
    n = 0
    for g in games:
        if g.get("plies"):
            continue
        try:
            b = chess.Board(g.get("initial_fen", chess.STARTING_FEN))
        except Exception:
            continue
        pl = []
        for i, u in enumerate(g.get("moves_uci", []) or []):
            try:
                m = chess.Move.from_uci(u)
                if m not in b.legal_moves:
                    break
                s = float(ev.evaluate(b))
                pl.append({"mover": ("white" if i % 2 == 0 else "black"),
                           "uci": u, "score_stm": round(s, 1), "depth": 0,
                           "nodes": 1, "nps": 0, "teacher_posthoc": True})
                b.push(m)
            except Exception:
                break
        if pl:
            g["plies"] = pl
            n += 1
    return n


def analyze(report_path, out_path, hard_out=None, max_hard=300,
            teacher_evals=False):
    d = json.load(open(report_path))
    games = d.get("game_records", [])
    cand = d.get("candidate", "?")
    base = d.get("baseline", "?")
    teacher_plies_games = 0
    if teacher_evals:
        teacher_plies_games = synthesize_teacher_plies(games)
    term = Counter()
    dec_len, max_len = [], []
    shuffle_dec, shuffle_max = [], []
    hard = []
    for g in games:
        t = g.get("termination")
        r = g.get("result")
        term[(t, r)] += 1
        mv = g.get("moves_uci", []) or []
        n = len(mv)
        sh = int(g.get("shuffle_events", 0) or 0)
        if t == "CHECKMATE":
            dec_len.append(n)
            shuffle_dec.append(sh)
            # turning point proxy: final 12 plies of losses by candidate
            win = (r == "WIN")  # candidate perspective
            try:
                b = chess.Board(g.get("initial_fen", chess.STARTING_FEN))
                for u in mv:
                    m = chess.Move.from_uci(u)
                    if m not in b.legal_moves:
                        break
                    b.push(m)
                # record late-game FENs of candidate losses as hard
                if not win and len(hard) < max_hard:
                    b2 = chess.Board(g.get("initial_fen", chess.STARTING_FEN))
                    for i, u in enumerate(mv):
                        m = chess.Move.from_uci(u)
                        if m not in b2.legal_moves:
                            break
                        b2.push(m)
                        if i >= max(0, n - 16) and len(b2.piece_map()) <= 10:
                            hard.append({"fen": b2.fen(), "ply": i + 1,
                                         "game": g.get("number"),
                                         "kind": "decisive_loss_endgame"})
            except Exception:
                pass
        elif t == "MAX_PLIES":
            max_len.append(n)
            shuffle_max.append(sh)
            # sterile shuffling sample: last FENs with many pieces
            try:
                if len(hard) < max_hard and sh >= 6:
                    b3 = chess.Board(g.get("initial_fen", chess.STARTING_FEN))
                    for u in mv:
                        m = chess.Move.from_uci(u)
                        if m not in b3.legal_moves:
                            break
                        b3.push(m)
                    hard.append({"fen": b3.fen(), "ply": n,
                                 "game": g.get("number"),
                                 "kind": "max_length_sterile"})
            except Exception:
                pass
    def stats(xs):
        xs = sorted(xs)
        if not xs:
            return {"n": 0}
        return {"n": len(xs), "min": xs[0], "p50": xs[len(xs) // 2],
                "max": xs[-1], "mean": round(sum(xs) / len(xs), 1)}
    # §29-31 winning->draw/loss + advantage conversion, from per-move
    # evals (white-relative). Games without plies report "unknown".
    def _peak(g):
        peak, peak_side = 0, None
        for p in (g.get("plies") or []):
            try:
                s = float(p.get("score_stm", 0) or 0)
            except Exception:
                continue
            w = s if p.get("mover") == "white" else -s
            if abs(w) > abs(peak):
                peak, peak_side = w, p.get("mover")
        return peak, peak_side

    def _winner_is_white(g):
        # result is candidate(A)-relative; map via white_model label.
        try:
            w = str(g.get("white_model", "")).lower()
            cand_white = ("candidate" in w)
            if g.get("result") == "WIN":
                return cand_white
            if g.get("result") == "LOSS":
                return not cand_white
        except Exception:
            pass
        return None

    conv = {t: {"reached": 0, "converted": 0} for t in (150, 300, 500, 900)}
    w2d = w2l = 0
    w2d_white = w2d_black = 0
    plies_games = 0
    for g in games:
        if not (g.get("plies") or []):
            continue
        plies_games += 1
        peak, peak_side = _peak(g)
        wwin = _winner_is_white(g)
        for thr in conv:
            if peak >= thr:
                conv[thr]["reached"] += 1
                if g.get("result") in ("WIN", "LOSS") and wwin is not None \
                        and ((peak_side == "white") == bool(wwin)):
                    conv[thr]["converted"] += 1
        if g.get("result") == "DRAW" and peak >= 150:
            w2d += 1
            if peak_side == "white":
                w2d_white += 1
            else:
                w2d_black += 1
        if g.get("result") in ("WIN", "LOSS") and wwin is not None:
            # peak side lost and peak was decisive -> winning->loss
            if peak >= 300 and ((peak_side == "white") != bool(wwin)):
                w2l += 1
    # mine winning->draw/loss turning points (§73): FENs around the peak
    # ply where the advantage started leaking.
    for g in games:
        if len(hard) >= max_hard:
            break
        pl = g.get("plies") or []
        if not pl or g.get("result") != "DRAW":
            continue
        peak, _ = _peak(g)
        if peak < 150:
            continue
        try:
            b = chess.Board(g.get("initial_fen", chess.STARTING_FEN))
            pushed = 0
            for i, p in enumerate(pl):
                m = chess.Move.from_uci(p.get("uci", ""))
                if m not in b.legal_moves:
                    break
                b.push(m)
                pushed += 1
                if pushed >= 6 and i >= len(pl) - 24 and len(hard) < max_hard:
                    hard.append({"fen": b.fen(), "ply": pushed,
                                 "game": g.get("number"),
                                 "kind": "winning_draw_leak"})
                    break
        except Exception:
            pass
    rep = {
        "report": report_path, "candidate": cand, "baseline": base,
        "games": len(games),
        "games_with_plies": plies_games,
        "teacher_posthoc_plies_games": teacher_plies_games,
        "terminations": {"%s/%s" % k: v for k, v in term.items()},
        "decisive_lengths": stats(dec_len),
        "maxlength_lengths": stats(max_len),
        "shuffle_decisive": stats(shuffle_dec),
        "shuffle_maxlength": stats(shuffle_max),
        "sterility_note": ("max-length games with high shuffle counts = "
                           "conversion sterility, not chess draws"),
        "winning_to_draw": {"n": w2d, "white_peak": w2d_white,
                            "black_peak": w2d_black},
        "winning_to_loss": {"n": w2l},
        "advantage_conversion": {
            str(t): {"reached": c["reached"], "converted": c["converted"],
                     "rate": round(c["converted"] / max(1, c["reached"]), 3)}
            for t, c in conv.items()},
    }
    json.dump(rep, open(out_path, "w"), indent=2)
    if hard_out and hard:
        seen, uniq = set(), []
        for h in hard:
            if h["fen"] not in seen:
                seen.add(h["fen"])
                uniq.append(h)
        json.dump(uniq, open(hard_out, "w"), indent=2)
        rep["mined_hard"] = len(uniq)
        json.dump(rep, open(out_path, "w"), indent=2)
    print(json.dumps(rep, indent=1)[:2000])


def load_series_games(series_id):
    """Game records from the arena DB (any series, incl. new plies)."""
    import sqlite3
    from config import DATA_DIR
    db = os.path.join(DATA_DIR, "arena", "arena.sqlite3")
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    try:
        cols = [r[1] for r in c.execute("PRAGMA table_info(games)")]
        has_plies = "plies_json" in cols
    except Exception:
        has_plies = False
    rows = c.execute(
        "SELECT * FROM games WHERE series_id=? ORDER BY game_number",
        (series_id,)).fetchall()
    c.close()
    games = []
    for r in rows:
        d = dict(r)
        try:
            mv = (d.get("moves_uci") or "").split()
        except Exception:
            mv = []
        pl = []
        if has_plies and d.get("plies_json"):
            try:
                pl = json.loads(d["plies_json"])
            except Exception:
                pl = []
        games.append({
            "number": d.get("game_number"),
            "white_model": d.get("white_model"),
            "black_model": d.get("black_model"),
            "initial_fen": d.get("initial_fen") or chess.STARTING_FEN,
            "moves_uci": mv,
            "result": d.get("result"),
            "result_detail": d.get("result_detail", ""),
            "termination": (d.get("events_json") and json.loads(
                d["events_json"]).get("termination")) or "",
            "draw_reason": "",
            "max_plies": "move limit" in str(d.get("result_detail", "")),
            "shuffle_events": 0,
            "plies": pl,
        })
    # fill shuffle counts from events_json
    for g, r in zip(games, rows):
        try:
            ev = json.loads(dict(r).get("events_json") or "{}")
            g["shuffle_events"] = int(ev.get("shuffle_events", 0) or 0)
            if not g["termination"]:
                g["termination"] = ev.get("termination", "")
        except Exception:
            pass
    return games


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    ap.add_argument("--series", default=None,
                    help="arena series_id (reads games+plies from DB; "
                         "works for any match, §69)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hard-out", default=None)
    ap.add_argument("--teacher-evals", action="store_true",
                    help="synthesize post-hoc teacher evals for games "
                         "without plies (§28)")
    a = ap.parse_args()
    if a.series and not a.report:
        import tempfile
        games = load_series_games(a.series)
        rep = {"game_records": games, "candidate": a.series,
               "baseline": ""}
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False,
                                         encoding="utf-8") as tf:
            json.dump(rep, tf)
            tmppath = tf.name
        analyze(tmppath, a.out, a.hard_out,
                teacher_evals=a.teacher_evals)
        try:
            os.remove(tmppath)
        except Exception:
            pass
    else:
        analyze(a.report, a.out, a.hard_out,
                teacher_evals=a.teacher_evals)
