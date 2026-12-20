"""Training-side hook for the knowledge layer (opt-in, non-breaking).

- export_replay_mix(): materialize a weighted replay CSV from
  chess_knowledge.sqlite3 that existing FEN loaders can already read
  (fen,value,... — extra columns are ignored by ChessPositionDataset).
- mix_sources_with_knowledge(): append an exported mix file to a trainer's
  source list without touching trainer code paths.
"""
import csv
import math
import os
import time

from engine.knowledge.config import KnowledgeConfig
from engine.knowledge.db import KnowledgeDB
from engine.knowledge.sampler import KnowledgeSampler


def _cp_to_value(cp: float) -> float:
    try:
        return math.tanh(float(cp) / 600.0)
    except Exception:
        return 0.0


def export_replay_mix(out_path: str, total: int = 20000,
                      stage: str = "mixed", db_path: str = None,
                      cfg: KnowledgeConfig = None) -> dict:
    """Write fen,value,kind,weight CSV. Returns {kind: count}."""
    cfg = cfg or KnowledgeConfig()
    db = KnowledgeDB(db_path)
    sampler = KnowledgeSampler(db, cfg)
    batch = sampler.build_batch(int(total), stage)
    counts = {}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for pos_hash, kind in batch:
            try:
                row = db._conn.execute(
                    """SELECT p.fen, w.cp, w.win_prob, h.hard FROM positions p
                    LEFT JOIN winning_positions w ON w.pos_hash=p.pos_hash
                    LEFT JOIN hard_positions h ON h.pos_hash=p.pos_hash
                    WHERE p.pos_hash=?""", (pos_hash,)).fetchone()
                if row is None or not row["fen"]:
                    continue
                cp = row["cp"] if row["cp"] is not None else 0.0
                value = row["win_prob"] * 2.0 - 1.0 if row["win_prob"] else \
                    _cp_to_value(cp)
                weight = 1.0
                if kind == "hard":
                    weight = 3.0
                elif kind == "gold":
                    weight = 4.0
                elif kind == "model_error":
                    weight = 5.0
                elif kind == "novel":
                    weight = 2.0
                elif kind == "conversion":
                    weight = 3.5
                w.writerow([row["fen"], f"{value:.4f}", kind,
                            f"{weight:.2f}"])
                counts[kind] = counts.get(kind, 0) + 1
            except Exception:
                continue
    os.replace(tmp, out_path)
    return counts


def mix_sources_with_knowledge(sources: list, total: int = 20000,
                               stage: str = "mixed",
                               out_path: str = None) -> list:
    """Return sources + exported knowledge mix (new list, inputs untouched)."""
    from config import DATA_DIR
    out_path = out_path or os.path.join(
        DATA_DIR, "replay",
        f"mix_{stage}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    export_replay_mix(out_path, total, stage)
    return list(sources or []) + [out_path]


def export_conversion_rows(out_path: str, limit: int = 5000,
                           eval_db_path: str = None) -> dict:
    """CONVERSION category export (§31): failed-conversion peak positions
    (BAD_DRAW / lost despite advantage) + successful winning sequences.

    Reads evaluation.sqlite3 game_results (draw_class, peak_fen) and the
    knowledge winning archive. Returns {kind: count}.
    """
    import sqlite3
    from config import DATA_DIR
    eval_db = eval_db_path or os.path.join(DATA_DIR, "evaluation.sqlite3")
    counts = {"conversion_failed": 0, "conversion_ok": 0}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if os.path.isfile(eval_db):
            try:
                conn = sqlite3.connect(eval_db)
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """SELECT peak_fen, result, draw_class FROM game_results
                    WHERE draw_class='BAD_DRAW' AND peak_fen!=''
                    ORDER BY rowid DESC LIMIT ?""", (limit,)).fetchall()
                for r in rows:
                    # failed conversion: advantageous side did not win ->
                    # outcome target from the loser perspective is harsh
                    w.writerow([r["peak_fen"], "-0.6", "conversion",
                                "3.50"])
                    counts["conversion_failed"] += 1
                conn.close()
            except Exception:
                pass
        try:
            db = KnowledgeDB()
            rows = db.execute(
                """SELECT fen, win_prob FROM winning_positions
                WHERE tier IN ('FORCED_WIN','MATE','MATE_IN_N',
                'STRONGLY_WINNING') ORDER BY RANDOM() LIMIT ?""",
                (limit,)).fetchall()
            for r in rows:
                fen = r["fen"] if isinstance(r, dict) else r[0]
                wp = r["win_prob"] if isinstance(r, dict) else r[1]
                try:
                    value = float(wp) * 2.0 - 1.0
                except Exception:
                    value = 0.8
                w.writerow([fen, f"{value:.4f}", "conversion", "3.50"])
                counts["conversion_ok"] += 1
            db.close()
        except Exception:
            pass
    os.replace(tmp, out_path)
    return counts
