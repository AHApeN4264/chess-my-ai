"""Material + conversion curriculum generator (§12-18, §26-27).

Filters a large candidate pool for material tension / conversion
positions, labels them with the teacher, and stores full decision
context per row: best move, Top-N, SEE, material swing, opponent best
reply, PV-ish eval. Categories: material_win, material_poisoned,
material_tactic, conversion.

    .venv\\Scripts\\python.exe tools/gen_material.py --candidates 40000 \\
        --workers 12 --teacher models/v10_10m_v10_4_a05.pt \\
        --out data/factory/material-v1_runSHARD.jsonl

Resume-safe via the factory dedup index (pre-teacher dedup).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from training.data_factory import (FACTORY_DIR, FactoryState, build_source_boards,
                                   enrich_row, fen_key)
from engine.see import see as see_fn
from engine.agents.base import PIECE_CP


def white_rel(board: chess.Board) -> int:
    s = 0
    for pt, v in PIECE_CP.items():
        if pt == chess.KING:
            continue
        s += v * len(board.pieces(pt, chess.WHITE))
        s -= v * len(board.pieces(pt, chess.BLACK))
    return s


def tension_of(board: chess.Board) -> tuple:
    """Classify material tension. Returns (kind, detail) or (None, {})."""
    if board.is_game_over():
        return None, {}
    us = board.turn
    # captures with SEE
    best_win, worst_pois = None, None
    for mv in board.legal_moves:
        if not board.is_capture(mv):
            continue
        try:
            victim = board.piece_at(mv.to_square)
            static = PIECE_CP.get(victim.piece_type, 0) if victim else 0
            s = see_fn(board, mv)
        except Exception:
            continue
        if s >= 150 and (best_win is None or s > best_win[1]):
            best_win = (mv.uci(), s, static)
        if static >= 300 and s <= -150 and (
                worst_pois is None or s < worst_pois[1]):
            worst_pois = (mv.uci(), s, static)
    if best_win:
        return "material_win", {"move": best_win[0], "see": best_win[1],
                                "static": best_win[2]}
    if worst_pois:
        return "material_poisoned", {"move": worst_pois[0],
                                     "see": worst_pois[1],
                                     "static": worst_pois[2]}
    # hanging enemy piece (en prise, undefended, >= minor)
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc is None or pc.color == us or pc.piece_type == chess.KING:
            continue
        if not board.attackers(us, sq):
            continue
        if board.attackers(pc.color, sq):
            continue
        if PIECE_CP.get(pc.piece_type, 0) >= 320:
            return "material_tactic", {
                "motif": "hanging", "square": chess.square_name(sq),
                "value": PIECE_CP.get(pc.piece_type, 0)}
    # fork: our piece attacks 2+ valuable enemy pieces
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc is None or pc.color != us or pc.piece_type == chess.KING:
            continue
        hits = 0
        try:
            for tsq in board.attacks(sq):
                t = board.piece_at(tsq)
                if t is not None and t.color != us and \
                        PIECE_CP.get(t.piece_type, 0) >= 320:
                    hits += 1
        except Exception:
            continue
        if hits >= 2:
            return "material_tactic", {
                "motif": "fork", "square": chess.square_name(sq)}
    # conversion: clear material edge either way
    m = white_rel(board)
    if abs(m) >= 400:
        return "conversion", {"material_edge_cp": m}
    return None, {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--teacher",
                    default=os.path.join("models", "v10_10m_v10_4_a05.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    from engine.fast_evaluate import FastNNUEEvaluator
    from training.train_v8_3m_strong import _label_board
    state = FactoryState()
    seed = args.seed if args.seed is not None else state.seed + 1
    teacher = FastNNUEEvaluator(args.teacher)
    teacher_name = os.path.basename(args.teacher)

    print(f"[material] building {args.candidates} candidates...", flush=True)
    pool = build_source_boards(args.candidates, seed)
    fresh = [(b, c) for b, c in pool if fen_key(b.fen()) not in state.seen]
    print(f"[material] fresh={len(fresh)}/{len(pool)} "
          f"(pre-teacher dups={len(pool) - len(fresh)})", flush=True)

    kept = []  # (board, src_cat, kind, detail)
    for b, c in fresh:
        try:
            kind, detail = tension_of(b)
        except Exception:
            continue
        if kind:
            kept.append((b, c, kind, detail))
    kinds: dict = {}
    for _, _, k, _ in kept:
        kinds[k] = kinds.get(k, 0) + 1
    print(f"[material] tension kept={len(kept)} {kinds}", flush=True)
    if not kept:
        print("[material] nothing kept")
        return 0

    # Tension -> HARD tier, conversion -> NORMAL (volume).
    def _tier(k):
        return (10, 200) if k in ("material_win", "material_poisoned",
                                  "material_tactic") else (6, 60)

    accepted = []

    def _one(item):
        b, src_cat, kind, detail = item
        depth, mt = _tier(kind)
        try:
            row = _label_board(b, teacher, depth, mt)
        except Exception:
            return None
        if row is None:
            return None
        # Decision context (§14): SEE + swing of teacher-best, cheap
        # opponent best reply (BULK tier on the child).
        try:
            bm = chess.Move.from_uci(row["best_move"])
            row["see_best"] = int(see_fn(b, bm)) if b.is_capture(bm) else 0
            child = b.copy(stack=False)
            child.push(bm)
            row["swing_best"] = white_rel(child) - white_rel(b)
            try:
                orow = _label_board(child, teacher, 4, 30)
                row["opp_reply"] = (orow or {}).get("best_move")
                row["opp_reply_value"] = (orow or {}).get("value")
            except Exception:
                row["opp_reply"] = None
        except Exception:
            pass
        row["tension"] = detail
        return enrich_row(row, b, kind, "HARD" if depth >= 10 else "NORMAL",
                          teacher_name)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one, it) for it in kept]
        for i, f in enumerate(futs, 1):
            try:
                r = f.result()
            except Exception:
                continue
            if r is None:
                continue
            if fen_key(r["fen"]) in state.seen:
                continue
            state.seen.add(fen_key(r["fen"]))
            accepted.append(r)
            if i % 500 == 0:
                print(f"[material] {i}/{len(kept)} accepted={len(accepted)}",
                      flush=True)
    # commit dedup + write shard
    try:
        with open(os.path.join(FACTORY_DIR, "dedup_index.txt"), "a",
                  encoding="utf-8") as f:
            for r in accepted:
                f.write(fen_key(r["fen"]) + "\n")
    except Exception as exc:
        print(f"[material] dedup commit warning: {exc}", flush=True)
    state.save()
    out = args.out or os.path.join(
        FACTORY_DIR, f"material-v1_run{seed}_shard000.jsonl")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    print(f"[material] accepted={len(accepted)} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
