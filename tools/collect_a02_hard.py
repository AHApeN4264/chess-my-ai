"""Collect hard FENs for deep labeling (§27-29): mined hard, rep_hard,
value_hard, max-length sterility samples, decisive-loss late positions.
Writes data/a02_hard_fens.json (deduped).
"""
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess


def add(fens, seen, out, kind, cap=4000):
    for f in fens:
        if f in seen or len(out) >= cap:
            continue
        try:
            chess.Board(f)
        except Exception:
            continue
        seen.add(f)
        out.append({"fen": f, "kind": kind})


def main():
    seen = set()
    out = []
    # 1. mined hard (postmortem) + rep_hard + value_hard (FEN rows)
    for path, kind in (("data/v10_4_mined_hard.jsonl", "mined"),
                       ("data/rep_hard_labeled.jsonl", "rep"),
                       ("data/rep_hard.jsonl", "rep"),
                       ("data/value_hard.jsonl", "value_hard")):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        f_ = r.get("fen") if isinstance(r, dict) else None
                        if f_:
                            add([f_], seen, out, kind)
                    except Exception:
                        continue
        except Exception:
            pass
    # 2. sterility + decisive-loss from stored games
    try:
        c = sqlite3.connect("data/arena/arena.sqlite3")
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT initial_fen, moves_uci, result FROM games").fetchall()
        c.close()
        for r in rows:
            try:
                moves = (r["moves_uci"] or "").split()
                if len(moves) < 40:
                    continue
                b = chess.Board(r["initial_fen"])
                for u in moves:
                    b.push(chess.Move.from_uci(u))
                res = str(r["result"]).upper()
                if res == "DRAW" and len(moves) >= 110:
                    # sterile max-length: sample 2 late FENs
                    b2 = chess.Board(r["initial_fen"])
                    for i, u in enumerate(moves):
                        b2.push(chess.Move.from_uci(u))
                        if i in (len(moves) - 30, len(moves) - 12):
                            add([b2.fen()], seen, out, "sterile")
                elif res in ("WIN", "LOSS"):
                    oc = b.outcome()
                    if oc is not None and oc.winner is not None:
                        # late positions for the LOSER (where it went wrong)
                        loser = not oc.winner
                        b2 = chess.Board(r["initial_fen"])
                        for i, u in enumerate(moves):
                            b2.push(chess.Move.from_uci(u))
                            if b2.turn == loser and \
                                    i >= len(moves) - 24 and i % 4 == 0:
                                add([b2.fen()], seen, out, "loss_turning")
            except Exception:
                continue
    except Exception as e:
        print("games mine failed:", e)
    # 3. conversion_v2 FENs (relabel with strong teacher)
    try:
        with open("data/conversion_v2.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    add([json.loads(line)["fen"]], seen, out, "conversion")
                except Exception:
                    continue
    except Exception:
        pass
    json.dump(out, open("data/a02_hard_fens.json", "w"), indent=1)
    from collections import Counter
    print("hard fens:", len(out), Counter(x["kind"] for x in out))


if __name__ == "__main__":
    main()
