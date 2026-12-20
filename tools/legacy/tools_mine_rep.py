"""Mine REPETITION negative-signal hard examples (§19-20).

Scans self-play archives for positions where the played move drifted
into a repeated position while a better non-repeating alternative
existed. Emits, per case:

    position / selected move / better alternative / reason

as analytic JSONL, plus an optional relabeled training subset (teacher
search targets, hidden-test FENs always excluded).

A repetition draw stays a draw (rules untouched); the mined rows teach
the NEXT generation to choose the alternative BEFORE the state occurs.

Usage:
    python -m tools.legacy.tools_mine_rep --archive data/selfplay_archive.jsonl
        --teacher models/v3_strong_1m.pt --cap 400
        --out data/rep_hard.jsonl --relabel-out data/rep_hard_labeled.jsonl
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess


def position_key(board: chess.Board) -> int:
    try:
        import chess.polyglot
        return chess.polyglot.zobrist_hash(board)
    except Exception:
        return hash(board.fen().split(" ")[:4].__str__())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="data/selfplay_archive.jsonl")
    ap.add_argument("--teacher",
                    default=os.path.join("models", "v3_strong_1m.pt"))
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--out", default="data/rep_hard.jsonl")
    ap.add_argument("--relabel-out",
                    default="data/rep_hard_labeled.jsonl")
    ap.add_argument("--no-relabel", action="store_true")
    args = ap.parse_args()

    try:
        from arena.measurement import hidden_tests
        hidden = {t["fen"] for t in hidden_tests()}
    except Exception:
        hidden = set()
    print(f"hidden fens excluded: {len(hidden)}", flush=True)

    teacher = None
    if not args.no_relabel:
        from engine.fast_evaluate import FastNNUEEvaluator
        teacher = FastNNUEEvaluator(args.teacher)

    cases = []
    games = 0
    rep_games = 0
    with open(args.archive, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                game = json.loads(line)
            except Exception:
                continue
            moves = game.get("moves") or []
            if not moves:
                continue
            games += 1
            # replay positions with occurrence counts
            seen: dict = {}
            boards = []  # board BEFORE each ply
            b = None
            ok = True
            for mr in moves:
                try:
                    fen = mr["fen"]
                    if b is None:
                        b = chess.Board(fen)
                    boards.append(b.copy(stack=False))
                    mv = chess.Move.from_uci(mr["move"])
                    if mv not in b.legal_moves:
                        ok = False
                        break
                    b.push(mv)
                except Exception:
                    ok = False
                    break
            if not ok:
                continue
            term = str(game.get("termination", ""))
            if "repetition" in term.lower() or "threefold" in term.lower():
                rep_games += 1
            # find plies that created a 2nd+ occurrence
            counts: dict = {}
            for idx, pre in enumerate(boards):
                mv = chess.Move.from_uci(moves[idx]["move"])
                post = pre.copy(stack=False)
                post.push(mv)
                key = position_key(post)
                counts[key] = counts.get(key, 0) + 1
                if counts[key] >= 2 and moves[idx]["fen"] not in hidden:
                    cases.append({
                        "fen": moves[idx]["fen"],
                        "selected": mv.uci(),
                        "occurrence": counts[key],
                        "ply": moves[idx].get("ply", idx),
                        "game_termination": term,
                        "reason": ("threefold-claim" if counts[key] >= 3
                                   else "twofold-drift"),
                    })
    print(f"games={games} repetition_games={rep_games} "
          f"repeat_plies={len(cases)}", flush=True)

    # rank a better non-repeating alternative with teacher 1-ply
    labeled = 0
    for c in cases:
        if labeled >= args.cap and not args.no_relabel:
            break
        try:
            b = chess.Board(c["fen"])
        except Exception:
            c["better"] = None
            continue
        sel = chess.Move.from_uci(c["selected"])
        best, best_s = None, None
        for alt in b.legal_moves:
            if alt == sel:
                continue
            post = b.copy(stack=False)
            post.push(alt)
            if post.is_repetition(3):
                continue
            if teacher is None:
                s = 0
            else:
                try:
                    s = -teacher.evaluate(post)
                except Exception:
                    continue
            if best is None or s > best_s:
                best, best_s = alt, s
        if best is not None:
            c["better"] = best.uci()
            c["better_1ply_cp"] = int(best_s) if best_s is not None else None
            labeled += 1
        else:
            c["better"] = None
    with open(args.out, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"analytic rows={len(cases)} with_better={labeled} -> {args.out}",
          flush=True)

    if not args.no_relabel and teacher is not None:
        from training.train_v8_3m_strong import _label_board
        out = []
        for c in cases:
            if c.get("better") is None or len(out) >= args.cap:
                continue
            try:
                row = _label_board(chess.Board(c["fen"]), teacher, 8, 120)
            except Exception as exc:
                print(f"  relabel failed: {exc}", flush=True)
                continue
            if row is None:
                continue
            row["rep_selected"] = c["selected"]
            row["rep_better"] = c["better"]
            row["rep_reason"] = c["reason"]
            # negative signal weight: repeating the selected move must
            # lose against the mined alternative (consumed by training
            # as a hard example, never as a target).
            row["rep_hard"] = True
            out.append(row)
        with open(args.relabel_out, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"relabeled rows={len(out)} -> {args.relabel_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
