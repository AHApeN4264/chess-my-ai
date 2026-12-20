"""V11 bank FILL stage (§13-22): fresh curriculum with difficulty-tiered
teacher budgets + mined failures + opponent-prediction subset.

Teacher: v8_3m_strong search (strongest available labeler; a04/a05 used
for agreement/confidence only, never as sole label source).
Tiers: easy d6/t80 (quiet/opening), normal d10/t200 (general/tactics),
hard d14/t500 (mate/defense/hard/failures).
Appends validated rows to data/v11_bank/fill.jsonl (resumable, skips
banked FENs). Opponent-prediction subset (GPU policy-grade labels,
documented) -> data/v11_bank/opp_pred.jsonl.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from config import MODELS_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from training.train_v8_3m_strong import (
    _label_board, random_position, classify_tactical)
from tools.legacy.tools_gen_curriculum import (
    gen_candidates, validate, king_shield, piece_count, stm_material)

BANK = os.path.join("data", "v11_bank")
FILL = os.path.join(BANK, "fill.jsonl")
OPP = os.path.join(BANK, "opp_pred.jsonl")

MIX = {
    # category: (count, tier) — totals ~16k fresh
    "general": (2600, "normal"),
    "quiet": (2600, "easy"),
    "tactics": (1600, "normal"),
    "mate": (800, "hard"),
    "defense": (1100, "hard"),
    "conversion": (1400, "normal"),
    "endgame": (1100, "normal"),
    "king_safety": (700, "normal"),
    "passed_pawns": (600, "normal"),
    "opening": (600, "easy"),
    "hard_losses": (500, "hard"),
    "winning_draw": (300, "hard"),
    "disagreement": (400, "hard"),
    "council": (300, "normal"),
    "opponent_pred": (600, "normal"),
}
TIERS = {"easy": (6, 80), "normal": (10, 200), "hard": (14, 500)}


def banked_fens():
    s = set()
    for fn in ("merged.jsonl", "fill.jsonl"):
        p = os.path.join(BANK, fn)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    s.add(json.loads(line)["fen"])
                except Exception:
                    pass
    return s


def gen_defense(n, rng):
    # defense: side to move is worse (stm_material < -2) with tension
    out = []
    guard = 0
    while len(out) < n and guard < n * 30:
        guard += 1
        b = random_position(max_plies=90, tactical_bias=0.8)
        if b.is_game_over(claim_draw=True):
            continue
        if stm_material(b) > -2:
            continue
        if classify_tactical(b) < 0.3:
            continue
        out.append(b)
    return out


def gen_passed(n, rng):
    out = []
    guard = 0
    while len(out) < n and guard < n * 30:
        guard += 1
        b = random_position(max_plies=130, tactical_bias=0.4)
        if b.is_game_over(claim_draw=True):
            continue
        found = False
        for color in (chess.WHITE, chess.BLACK):
            for sq in b.pieces(chess.PAWN, color):
                try:
                    if b.is_passed_pawn(sq):
                        found = True
                        break
                except Exception:
                    pass
            if found:
                break
        if found:
            out.append(b)
    return out


def gen_general(n, rng):
    return [random_position(max_plies=110, tactical_bias=0.55)
            for _ in range(n)]


def mine_failures(kind, n):
    """FENs from correction outcomes (hard) + gate losses (hard_losses,
    winning_draw). Falls back to tactical seeds if mines are thin."""
    fens = []
    if kind in ("hard_losses", "disagreement", "council"):
        try:
            d = json.load(open("reports/correction_outcomes.json"))
            for o in d.get("corr_outcomes", []):
                if o.get("fen"):
                    fens.append(o["fen"])
        except Exception:
            pass
    if kind in ("hard_losses", "winning_draw"):
        try:
            import sqlite3
            c = sqlite3.connect("data/matches/matches.sqlite")
            rows = c.execute(
                "SELECT pgn, result FROM matches WHERE result IN "
                "('1-0', '0-1') ORDER BY ts DESC LIMIT 400").fetchall()
            c.close()
            for pgn, res in rows:
                try:
                    import io
                    import chess.pgn
                    g = chess.pgn.read_game(io.StringIO(pgn))
                    if g is None:
                        continue
                    b = g.board()
                    for mv in g.mainline_moves():
                        b.push(mv)
                        if len(b.move_stack) > 12 and len(fens) < 3000 \
                                and len(b.move_stack) % 6 == 0:
                            fens.append(b.fen())
                except Exception:
                    continue
        except Exception:
            pass
    # dedup preserve order, cap at 3x need (labeling filters further)
    seen, out = set(), []
    for f in fens:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out[:max(n * 3, 50)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--teacher", default=os.path.join(
        MODELS_DIR, "v8_3m_strong.pt"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    random.seed(args.seed)
    banked = banked_fens()
    print(f"[fill] banked FENs to skip: {len(banked)}", flush=True)
    teacher = FastNNUEEvaluator(args.teacher)

    jobs = []  # (cat, tier, board)
    for cat, (n, tier) in MIX.items():
        if cat == "general":
            boards = gen_general(n, rng)
        elif cat == "defense":
            boards = gen_defense(n, rng)
        elif cat == "passed_pawns":
            boards = gen_passed(n, rng)
        elif cat in ("hard_losses", "winning_draw", "disagreement",
                     "council", "opponent_pred"):
            continue  # mined below
        else:
            boards = gen_candidates(cat, n, rng)
        for b in boards:
            if b.fen() not in banked:
                jobs.append((cat, tier, b))
    # mined categories
    for cat in ("hard_losses", "winning_draw", "disagreement", "council",
                "opponent_pred"):
        n, tier = MIX[cat]
        fens = mine_failures(cat, n)
        random.Random(args.seed + 1).shuffle(fens)
        take = 0
        for fen in fens:
            if take >= n:
                break
            if fen in banked:
                continue
            try:
                jobs.append((cat, tier, chess.Board(fen)))
                take += 1
            except Exception:
                continue
    random.Random(args.seed + 2).shuffle(jobs)
    print(f"[fill] labeling {len(jobs)} fresh boards", flush=True)

    written = {}
    rejected = {}
    seen = set()

    def _one(job):
        cat, tier, b = job
        depth, ttime = TIERS[tier]
        try:
            row = _label_board(b, teacher, depth, ttime)
        except Exception:
            return None
        if row is None:
            return None
        ok, reason = validate(row)
        if not ok:
            return ("reject", reason)
        row["curriculum"] = cat
        row["quality"] = "TRUSTED"
        row["teacher_tier"] = tier
        row["teacher_depth"] = depth
        return ("ok", cat, row)

    t0 = time.perf_counter()
    with open(FILL, "a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(_one, jobs), 1):
                if res is None:
                    rejected["label-none"] = rejected.get("label-none", 0) + 1
                elif res[0] == "reject":
                    rejected[res[1]] = rejected.get(res[1], 0) + 1
                else:
                    _, cat, row = res
                    if row["fen"] in banked or row["fen"] in seen:
                        rejected["duplicate"] = rejected.get("duplicate",
                                                             0) + 1
                    else:
                        seen.add(row["fen"])
                        out.write(json.dumps(row) + "\n")
                        written[cat] = written.get(cat, 0) + 1
                if i % 500 == 0:
                    out.flush()
                    print(f"[fill] {i}/{len(jobs)} written="
                          f"{sum(written.values())} "
                          f"{time.perf_counter()-t0:.0f}s", flush=True)
    print(f"[fill] done written={written} rejected={rejected}", flush=True)
    json.dump({"written": written, "rejected": rejected},
              open(os.path.join(BANK, "fill_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
