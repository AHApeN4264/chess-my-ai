"""Novelty detection (§1): exact/near/structural signals + model uncertainty.

Cheap path (FAST filter, no engine, no model): exact hash miss + coarse
bucket rarity + ANN embedding distance. Model path adds policy entropy /
top1-top2 gap / value instability. Teacher path adds disagreement.
"""
import math
import time

import chess
import numpy as np

from . import features as F
from .db import KnowledgeDB


def policy_uncertainty(legal_probs: list) -> dict:
    """Uncertainty signals from a legal-move probability distribution."""
    try:
        ps = sorted((float(p) for p in legal_probs), reverse=True)
        if not ps:
            return {"entropy": 1.0, "top1": 0.0, "gap": 0.0, "top3": 0.0}
        tot = sum(ps) or 1.0
        ps = [p / tot for p in ps]
        ent = -sum(p * math.log(p + 1e-12) for p in ps)
        ent /= math.log(max(2, len(ps)))
        top1 = ps[0]
        gap = ps[0] - (ps[1] if len(ps) > 1 else 0.0)
        top3 = sum(ps[:3])
        return {"entropy": min(1.0, max(0.0, ent)), "top1": top1,
                "gap": gap, "top3": top3}
    except Exception:
        return {"entropy": 1.0, "top1": 0.0, "gap": 0.0, "top3": 0.0}


def legal_policy_probs(evaluator, board: chess.Board) -> list:
    """Legal-move probabilities from FastNNUEEvaluator policy heads (cheap)."""
    try:
        pf, pt = evaluator.policy_scores(board)
        moves = list(board.legal_moves)
        if not moves:
            return []
        import numpy as _np
        scores = []
        for m in moves:
            try:
                scores.append(float(pf[m.from_square] + pt[m.to_square]))
            except Exception:
                scores.append(0.0)
        mx = max(scores)
        exps = [math.exp(s - mx) for s in scores]
        tot = sum(exps) or 1.0
        return [e / tot for e in exps]
    except Exception:
        return []


def model_predict(evaluator, board: chess.Board, model_version: str = ""):
    """One cheap forward: value cp + best move + confidence signals."""
    try:
        cp = float(evaluator.evaluate(board))
        probs = legal_policy_probs(evaluator, board)
        unc = policy_uncertainty(probs)
        moves = list(board.legal_moves)
        best = None
        if moves and probs and len(probs) == len(moves):
            best = moves[int(np.argmax(probs))].uci()
        else:
            best = moves[0].uci() if moves else None
        conf = unc["top1"] * (0.5 + 0.5 * min(1.0, unc["gap"] * 3.0))
        return {"cp": cp, "move": best, "conf": conf,
                "entropy": unc["entropy"], "top1": unc["top1"],
                "gap": unc["gap"], "top3": unc["top3"]}
    except Exception:
        return {"cp": 0.0, "move": None, "conf": 0.0, "entropy": 1.0,
                "top1": 0.0, "gap": 0.0, "top3": 0.0}


def teacher_disagreement(model_move, model_cp, teacher_move, teacher_cp,
                         legal_moves=None) -> dict:
    """Disagreement signals after (possibly cheap) teacher analysis (§1B)."""
    try:
        cp_loss = abs(float(teacher_cp or 0.0) - float(model_cp or 0.0))
        wrong = bool(model_move and teacher_move and model_move != teacher_move)
        rank_diff = 0
        if legal_moves and model_move and teacher_move and wrong:
            try:
                rank_diff = abs(list(legal_moves).index(model_move) -
                                list(legal_moves).index(teacher_move))
            except Exception:
                rank_diff = 1 if wrong else 0
        return {"cp_loss": cp_loss, "wrong_move": wrong,
                "rank_diff": rank_diff,
                "disagree": _clamp01(cp_loss / 300.0 + (0.5 if wrong else 0.0))}
    except Exception:
        return {"cp_loss": 0.0, "wrong_move": False, "rank_diff": 0,
                "disagree": 0.0}


def _clamp01(x):
    try:
        return min(1.0, max(0.0, float(x)))
    except Exception:
        return 0.0


class NoveltyDetector:
    """Embedding ANN store + rarity buckets. Pure numpy, no deps (§1C)."""

    def __init__(self, db: KnowledgeDB = None, reservoir: int = 200000):
        self.db = db
        self.reservoir = int(reservoir)
        self._hashes = set()
        self._embs = []      # list of (hash, embedding)
        self._buckets = {}   # coarse_fp -> count (in-memory mirror)
        self._loaded = 0

    def load(self, limit: int = 50000):
        """Load recent embeddings into RAM (bounded; DB stays on disk)."""
        if self.db is None:
            return 0
        rows = self.db.fetch_embeddings(limit=limit)
        for h, e in rows:
            if h in self._hashes:
                continue
            self._hashes.add(h)
            if len(self._embs) < self.reservoir:
                self._embs.append((h, e))
        self._loaded = len(self._embs)
        return self._loaded

    def _ann_distance(self, emb: np.ndarray) -> float:
        """Min cosine distance to reservoir (1 - max cosine sim)."""
        if not self._embs:
            return 1.0
        try:
            n = len(self._embs)
            step = max(1, n // 4096)  # bounded scan for speed
            best = -1.0
            for i in range(0, n, step):
                s = float(np.dot(emb, self._embs[i][1]))
                if s > best:
                    best = s
                    if best >= 0.999:
                        break
            return _clamp01(1.0 - best)
        except Exception:
            return 1.0

    def score(self, board: chess.Board, feats: dict, emb: np.ndarray,
              pos_hash: str, coarse_fp: str,
              model_unc: dict = None) -> dict:
        """Combine exact/near/structural/uncertainty novelty (§1)."""
        exact_new = pos_hash not in self._hashes
        db_count = 0
        if self.db is not None:
            try:
                db_count = self.db.coarse_count(coarse_fp, exclude=pos_hash)
            except Exception:
                db_count = 0
        mem_count = self._buckets.get(coarse_fp, 0)
        total_struct = db_count + mem_count
        rarity = 1.0 / (1.0 + total_struct / 25.0)
        dist = self._ann_distance(emb)
        unc = model_unc or {}
        ent = _clamp01(unc.get("entropy", 0.5))
        gap_nov = 1.0 - _clamp01(unc.get("gap", 0.0)) * 2.0
        gap_nov = _clamp01(gap_nov)
        novelty = _clamp01(0.35 * (1.0 if exact_new else 0.0) +
                           0.25 * rarity + 0.25 * dist +
                           0.10 * ent + 0.05 * gap_nov)
        return {"novelty": novelty, "exact_new": exact_new,
                "rarity": _clamp01(rarity), "dist": _clamp01(dist),
                "struct_count": total_struct, "entropy": ent}

    def observe(self, pos_hash: str, coarse_fp: str, emb: np.ndarray):
        """Register a position as known (in-memory; DB writes by caller)."""
        self._hashes.add(pos_hash)
        self._buckets[coarse_fp] = self._buckets.get(coarse_fp, 0) + 1
        if len(self._embs) < self.reservoir:
            try:
                self._embs.append((pos_hash, np.array(emb, dtype=np.float32)))
            except Exception:
                pass
