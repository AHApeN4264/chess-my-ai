"""Validate the P0-14 measurement suite: every test must be a legal
position with >=1 legal move satisfying its predicate (else the test
itself is broken and scores would be meaningless).

Usage: python -m tools.legacy.tools_validate_measurement
"""

import os
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from arena.measurement import TESTS


def main() -> int:
    bad = 0
    for t in TESTS:
        try:
            b = chess.Board(t["fen"])
        except Exception as exc:
            print(f"{t['id']}: BAD FEN ({exc})")
            bad += 1
            continue
        if b.is_game_over():
            print(f"{t['id']}: position already game-over")
            bad += 1
            continue
        sat = [m.uci() for m in b.legal_moves if t["pred"](b, m)]
        n = sum(1 for _ in b.legal_moves)
        print(f"{t['id']} [{t['cat']}] legal={n} sat={sat[:4]}"
              f" {'OK' if sat else '*** BROKEN ***'}")
        if not sat:
            bad += 1
    print(f"tests={len(TESTS)} broken={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
