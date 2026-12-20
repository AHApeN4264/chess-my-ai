"""Verify council corrections with the teacher and feed training (§42).

Reads data/agent_corrections/corrections.jsonl (teacher_verified=false),
re-labels each position with the teacher, and:
  * if teacher-best == council_move (or council_move in teacher top-3):
    writes a full training-schema row (category=council_correction) to
    data/factory/corrections_verified.jsonl and marks the correction
    verified (council was right -> reinforce);
  * else marks it refuted with teacher-best recorded (council was wrong ->
    trust signal, still useful as a hard negative).

Usage:
    .venv\\Scripts\\python.exe tools/verify_corrections.py --workers 8 \\
        --teacher models/v10_10m_v10_4_a05.pt --limit 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

CORR_PATH = os.path.join("data", "agent_corrections", "corrections.jsonl")
OUT_PATH = os.path.join("data", "factory", "corrections_verified.jsonl")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--teacher",
                    default=os.path.join("models", "v10_10m_v10_4_a05.pt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--movetime", type=int, default=120)
    args = ap.parse_args(argv)

    from engine.fast_evaluate import FastNNUEEvaluator
    from training.train_v8_3m_strong import _label_board
    from training.data_factory import enrich_row, fen_key, FactoryState

    try:
        lines = [json.loads(l) for l in open(CORR_PATH, encoding="utf-8")
                 if l.strip()]
    except FileNotFoundError:
        print("[verify-corr] no corrections file")
        return 0
    pending = [c for c in lines if not c.get("teacher_verified")]
    if args.limit:
        pending = pending[:args.limit]
    print(f"[verify-corr] total={len(lines)} pending={len(pending)}",
          flush=True)
    if not pending:
        return 0
    teacher = FastNNUEEvaluator(args.teacher)
    teacher_name = os.path.basename(args.teacher)
    state = FactoryState()
    verified_rows, n_right, n_wrong = [], 0, 0

    def _one(c):
        try:
            b = chess.Board(c["fen"])
        except Exception:
            return (c, None, "bad_fen")
        try:
            row = _label_board(b, teacher, args.depth, args.movetime)
        except Exception:
            return (c, None, "teacher_fail")
        if row is None:
            return (c, None, "teacher_none")
        alts = [a[0] for a in row.get("alternatives", [])[:3]]
        council_mv = c.get("council_move")
        verdict = "confirmed" if (
            row["best_move"] == council_mv or council_mv in alts) \
            else "refuted"
        return (c, row, verdict)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_one, pending))
    seen_fens = set()
    for c, row, verdict in results:
        c["teacher_verified"] = True
        c["teacher_best"] = (row or {}).get("best_move")
        c["verdict"] = verdict
        if verdict == "confirmed" and row is not None:
            n_right += 1
            key = fen_key(row["fen"])
            if key not in state.seen and key not in seen_fens:
                seen_fens.add(key)
                row["council_reason"] = c.get("reason")
            row["model_proposal"] = c.get("model_proposal")
            verified_rows.append(enrich_row(
                row, chess.Board(row["fen"]), "council_correction",
                "NORMAL", teacher_name))
        else:
            n_wrong += 1
    with open(CORR_PATH, "w", encoding="utf-8") as f:
        for c in lines:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    if verified_rows:
        with open(OUT_PATH, "a", encoding="utf-8") as f:
            for r in verified_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[verify-corr] confirmed={n_right} refuted={n_wrong} "
          f"rows={len(verified_rows)} -> {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
