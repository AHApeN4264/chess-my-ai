"""Loop/draw-failure miner (§5-6, §K, §71-74).

Reads REAL arena games (data/arena/arena.sqlite3: moves_uci, events,
plies), classifies draw/loop failures, extracts critical positions
from max-plies / repetition / shuffle games, teacher-labels them, and
writes anti_draw_loop + conversion_fail training rows.

Also prints per-model draw diagnostics: draw/maxply/repetition rates.

    .venv\\Scripts\\python.exe tools/mine_loops.py --cap 3000 --workers 8 \\
        --teacher models/v10_10m_v10_4_a05.pt --since-match 0
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

ARENA_DB = os.path.join("data", "arena", "arena.sqlite3")


def load_games(since_match: int = 0, models=None) -> list:
    db = sqlite3.connect(ARENA_DB)
    db.row_factory = sqlite3.Row
    q = ("SELECT id, match_id, white_model, black_model, initial_fen, "
         "moves_uci, result, result_detail, num_moves, events_json "
         "FROM games WHERE id >= ? ORDER BY id")
    out = []
    for r in db.execute(q, (since_match,)):
        try:
            moves = (r["moves_uci"] or "").split()
        except Exception:
            moves = []
        try:
            ev = json.loads(r["events_json"]) if r["events_json"] else {}
        except Exception:
            ev = {}
        g = {"db_id": r["id"], "match_id": r["match_id"],
             "white": r["white_model"], "black": r["black_model"],
             "initial_fen": r["initial_fen"], "moves_uci": moves,
             "result": r["result"], "termination": r["result_detail"] or "",
             "num_moves": r["num_moves"], "events": ev,
             "current_fen": r["initial_fen"]}
        # replay to final FEN for family classification
        try:
            b = chess.Board(r["initial_fen"] or chess.STARTING_FEN)
            for u in moves:
                try:
                    b.push_uci(u)
                except Exception:
                    break
            g["current_fen"] = b.fen()
        except Exception:
            pass
        if models and not any(m in (g["white"] or "") + (g["black"] or "")
                              for m in models):
            continue
        out.append(g)
    return out


def draw_report(games: list) -> dict:
    by_model: dict = {}

    def _key(g):
        return (g["white"] or "?") + " vs " + (g["black"] or "?")

    for g in games:
        k = _key(g)
        d = by_model.setdefault(k, {"games": 0, "draws": 0, "maxply": 0,
                                    "rep": 0, "wins_w": 0, "wins_b": 0})
        d["games"] += 1
        res = str(g["result"] or "").upper()
        ev = g.get("events") or {}
        maxply = bool(ev.get("max_plies") or ev.get("max_length") or
                      (g["num_moves"] or 0) >= 200)
        rep = int(ev.get("repetition_events", 0) or 0) + int(
            ev.get("threefold_events", 0) or 0)
        if "DRAW" in res:
            d["draws"] += 1
        if maxply:
            d["maxply"] += 1
        if rep >= 2:
            d["rep"] += 1
        if res == "1-0":
            d["wins_w"] += 1
        if res == "0-1":
            d["wins_b"] += 1
    for d in by_model.values():
        n = max(1, d["games"])
        d["draw_rate"] = round(d["draws"] / n, 3)
        d["maxply_rate"] = round(d["maxply"] / n, 3)
        d["rep_rate"] = round(d["rep"] / n, 3)
    return by_model


def material_edge(fen: str) -> int:
    from engine.agents.base import PIECE_CP
    try:
        b = chess.Board(fen)
    except Exception:
        return 0
    s = 0
    for pt, v in PIECE_CP.items():
        if pt == chess.KING:
            continue
        s += v * len(b.pieces(pt, chess.WHITE))
        s -= v * len(b.pieces(pt, chess.BLACK))
    return s


def critical_positions(games: list, want: int) -> list:
    """Positions 8-24 plies before a drawish end, preferring material edge
    (winning side failing to convert) + shuffle-loop middles."""
    cands = []
    for g in games:
        res = str(g["result"] or "").upper()
        ev = g.get("events") or {}
        maxply = bool(ev.get("max_plies") or ev.get("max_length") or
                      (g["num_moves"] or 0) >= 200)
        rep = int(ev.get("repetition_events", 0) or 0)
        if not ("DRAW" in res and (maxply or rep >= 2)):
            continue
        moves = g["moves_uci"] or []
        if len(moves) < 20:
            continue
        # sample plies in the last third (where conversion failed)
        start = max(0, len(moves) - len(moves) // 3 - 24)
        for i in range(start, len(moves) - 8, 6):
            try:
                b = chess.Board(g["initial_fen"] or chess.STARTING_FEN)
                for u in moves[:i]:
                    b.push_uci(u)
                edge = abs(material_edge(b.fen()))
                cands.append((edge, b.fen(), g["db_id"], i))
            except Exception:
                continue
    cands.sort(key=lambda t: -t[0])
    return cands[:want * 3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--teacher",
                    default=os.path.join("models", "v10_10m_v10_4_a05.pt"))
    ap.add_argument("--since-match", type=int, default=0)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)

    games = load_games(args.since_match, args.models)
    print(f"[mine-loops] games={len(games)}", flush=True)
    rep = draw_report(games)
    for k in sorted(rep, key=lambda k: -rep[k]["games"])[:12]:
        d = rep[k]
        print(f"[mine-loops] {k}: n={d['games']} draw={d['draw_rate']} "
              f"maxply={d['maxply_rate']} rep={d['rep_rate']}", flush=True)
    with open(os.path.join("reports", "draw_rates.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    if args.report_only or not games:
        return 0

    from engine.fast_evaluate import FastNNUEEvaluator
    from training.train_v8_3m_strong import _label_board
    from training.data_factory import (FACTORY_DIR, FactoryState,
                                       enrich_row, fen_key)
    state = FactoryState()
    teacher = FastNNUEEvaluator(args.teacher)
    teacher_name = os.path.basename(args.teacher)
    cands = critical_positions(games, args.cap)
    print(f"[mine-loops] critical candidates={len(cands)}", flush=True)
    fresh = []
    for edge, fen, gid, ply in cands:
        if fen_key(fen) in state.seen:
            continue
        state.seen.add(fen_key(fen))
        fresh.append((fen, edge, gid, ply))
        if len(fresh) >= args.cap:
            break
    print(f"[mine-loops] fresh={len(fresh)}", flush=True)

    def _one(item):
        fen, edge, gid, ply = item
        try:
            b = chess.Board(fen)
        except Exception:
            return None
        try:
            row = _label_board(b, teacher, 8, 120)
        except Exception:
            return None
        if row is None:
            return None
        row["loop_source"] = {"game": gid, "ply": ply,
                              "material_edge_cp": edge}
        cat = ("conversion_fail" if abs(float(row.get("value", 0))) > 0.4
               or edge >= 300 else "anti_draw_loop")
        return enrich_row(row, b, cat, "NORMAL", teacher_name)

    accepted = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_one, fresh):
            if r is not None:
                accepted.append(r)
    kinds = Counter(r.get("category") for r in accepted)
    print(f"[mine-loops] accepted={len(accepted)} {dict(kinds)}", flush=True)
    out = args.out or os.path.join(
        FACTORY_DIR, f"loops-v1_run{state.seed}_shard000.jsonl")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    state.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
