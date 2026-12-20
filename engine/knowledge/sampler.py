"""Replay sampling + gold buffer + patterns + error memory + curriculum.

(§9-12, §18, §28-32): weighted data mix with caps, priority decay,
repeated-error boost, regression detection, mastered/regressed lifecycle,
curriculum stage weights, per-pattern knowledge scores.
"""
import time

from . import scoring as S
from .db import KnowledgeDB

# Lifecycle states (§30)
ST_UNSEEN = "UNSEEN"
ST_DISCOVERED = "DISCOVERED"
ST_ANALYZED = "ANALYZED"
ST_HARD = "HARD"
ST_LEARNED = "LEARNED"
ST_MASTERED = "MASTERED"
ST_REGRESSED = "REGRESSED"

CURRICULUM_STAGES = (
    "basics", "tactics", "king_safety", "king_attack", "sacrifice",
    "endgame", "strategy", "novel_hard", "mixed",
)

# stage -> pattern boost (multiplicative sampling weight)
STAGE_FOCUS = {
    "basics": {"OPENING": 1.5, "MIDDLEGAME": 1.2, "ENDGAME": 1.2},
    "tactics": {"TACTICAL": 2.0, "FORK": 1.8, "PIN": 1.8, "DISCOVERY": 1.8,
                "DOUBLE_ATTACK": 1.8},
    "king_safety": {"DEFENSE": 2.0, "CHECK": 1.5},
    "king_attack": {"KING_ATTACK": 2.5, "CHECK": 1.5},
    "sacrifice": {"SACRIFICE": 3.0, "KING_ATTACK": 1.5},
    "endgame": {"ENDGAME": 2.5, "PASSED_PAWN": 2.0, "PROMOTION": 2.0},
    "strategy": {"MIDDLEGAME": 1.8, "PASSED_PAWN": 1.5},
    "novel_hard": {"NOVEL": 2.5, "HARD": 2.5, "SURPRISING": 2.0},
    "mixed": {},
}


class KnowledgeSampler:
    def __init__(self, db: KnowledgeDB, cfg=None):
        self.db = db
        self.cfg = cfg

    def _w(self, name: str, default: float) -> float:
        try:
            return float(self.cfg.replay_weights.get(name, default))
        except Exception:
            return float(default)

    def mix_counts(self, total: int, stage: str = "mixed") -> dict:
        """How many samples per kind for a batch of `total` (§28)."""
        kinds = ("normal", "hard", "novel", "gold", "tactical",
                 "model_error", "contrastive")
        weights = {k: self._w(k, 0.05) for k in kinds}
        # curriculum re-weighting (§18): boost weak patterns' kinds
        focus = STAGE_FOCUS.get(stage, {})
        if focus:
            pat_w = self.pattern_weights()
            boost = 1.0
            for p, b in focus.items():
                if p in pat_w and pat_w[p] > 1.2:
                    boost = max(boost, min(b, pat_w[p]))
            weights["hard"] *= boost
            weights["tactical"] *= boost
        tot = sum(weights.values()) or 1.0
        counts, acc = {}, 0
        for k in kinds[:-1]:
            c = int(total * weights[k] / tot)
            counts[k] = c
            acc += c
        counts[kinds[-1]] = max(0, total - acc)
        return counts

    def build_batch(self, total: int, stage: str = "mixed") -> list:
        """[(pos_hash, kind)] across kinds with per-position/freq caps (§11)."""
        counts = self.mix_counts(total, stage)
        maxf = getattr(self.cfg, "max_sample_freq", 8)
        out = []
        for kind, n in counts.items():
            if n <= 0:
                continue
            if kind == "normal":
                rows = self.db._conn.execute(
                    """SELECT pos_hash FROM positions ORDER BY
                    RANDOM() LIMIT ?""", (int(n),)).fetchall()
                out += [(r["pos_hash"], "normal") for r in rows]
            elif kind == "model_error":
                rows = self.db._conn.execute(
                    """SELECT pos_hash FROM model_errors
                    WHERE status IN ('OPEN','REPEATED')
                    ORDER BY repeats DESC LIMIT ?""", (int(n),)).fetchall()
                out += [(r["pos_hash"], "model_error") for r in rows]
            elif kind == "contrastive":
                out += [(h, "contrastive") for h in
                        self.db.sample_replay("contrastive", n, maxf)]
            else:
                out += [(h, kind) for h in
                        self.db.sample_replay(kind, n, maxf)]
        return out

    # -- patterns (§10, §20, §32) --
    def pattern_weights(self) -> dict:
        """Sampling weight per pattern: weaker model => higher weight (§20)."""
        out = {}
        try:
            for p in self.db.pattern_stats():
                acc = float(p.get("accuracy") or 0.0)
                seen = int(p.get("seen") or 0)
                if seen < 5:
                    out[p["pattern"]] = 1.0
                else:
                    out[p["pattern"]] = round(
                        min(4.0, max(0.5, 1.6 - acc * 1.2)), 2)
        except Exception:
            pass
        return out

    def weakest_patterns(self, limit: int = 5) -> list:
        try:
            rows = self.db._conn.execute(
                """SELECT pattern,accuracy,seen FROM patterns WHERE seen>=5
                ORDER BY accuracy ASC LIMIT ?""", (int(limit),)).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []

    def update_pattern_knowledge(self, pattern: str, recognition: float,
                                 accuracy: float, generalization: float,
                                 conversion: float, stability: float):
        score = S.knowledge_score(recognition, accuracy, generalization,
                                  conversion, stability, self.cfg)
        weight = min(4.0, max(0.5, 1.6 - float(accuracy) * 1.2))
        self.db.pattern_update(pattern, accuracy=float(accuracy),
                               generalization=float(generalization),
                               conversion=float(conversion),
                               stability=float(stability), score=score,
                               weight=weight)

    # -- error memory + regression (§9, §29-30) --
    def check_regression(self, pos_hash: str, solved_now: bool) -> str:
        """Update lifecycle state; returns new state."""
        try:
            rows = self.db._conn.execute(
                "SELECT status FROM replay_samples WHERE pos_hash=?",
                (pos_hash,)).fetchall()
            states = {r["status"] for r in rows}
            if solved_now:
                if "MASTERED" in states or "LEARNED" in states:
                    return ST_MASTERED
                if "REGRESSED" in states or "HARD" in states:
                    return ST_LEARNED
                return ST_LEARNED
            # failed now
            if "MASTERED" in states or "LEARNED" in states:
                self.db.mark_status("replay_samples", pos_hash, ST_REGRESSED)
                return ST_REGRESSED
            return ST_HARD
        except Exception:
            return ST_HARD

    def decay(self):
        try:
            self.db.replay_decay(float(getattr(self.cfg, "priority_decay",
                                               0.97)))
        except Exception:
            pass
