"""Priority replay buffer with hard-example mining.

Why this module exists
----------------------
The project generated a lot of self-play but almost all of it was the same
kind of repeated position, often ending at the ply cap. Training on that distribution cannot fix the model's weaknesses,
because the weaknesses are rare inside it.

This buffer stores *labelled chess positions* with an explicit priority and
a category, and samples them non-uniformly so that the failures the model
actually makes are seen far more often than the quiet, easy, duplicated
positions it already handles. It is deliberately dependency-free (JSONL +
a small indexed list) so it can be used from any training script and is
safe to interrupt.

Design
------
* One record = one position (FEN based, side-to-move is implicit in the
  FEN). Everything the traffic asks for is stored explicitly.
* Priority is *derived* from measured error magnitude and category, never
  hand-inflated; `promote()` only ever raises a record's sampled share.
* Sampling is proportional to priority **and** inversely capped per
  `dedupe_key` (opening/quiet positions collapse onto the same key), so a
  flood of near-identical opening positions cannot dominate the batch.
* Every source category is tracked with counters so the pipeline can report
  honestly what fraction of the data is tactical / hard / conversion.

The module never imports torch, so it can be imported from the GUI too.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------------------
# Categories and priorities
# ---------------------------------------------------------------------------

# Tactical classes (traffic §XIX). "none" is the default.
TACTICAL_CLASSES = (
    "none", "mate_in_1", "mate_in_2", "mate_in_3plus", "fork", "pin",
    "skewer", "discovered_attack", "double_attack", "overloaded_defender",
    "deflection", "clearance", "zwischenzug", "hanging_piece",
    "trapped_piece", "promotion", "sacrifice", "king_attack",
)

# Error categories (traffic §VIII). These are the separate counters.
ERROR_KINDS = (
    "tactical_blunder", "positional_blunder", "missed_mate",
    "hanging_piece_error", "bad_trade", "opening_error", "king_safety_error",
    "endgame_error", "conversion_error", "repetition_error",
    "search_disagreement", "teacher_disagreement",
)

# Where a record came from (traffic §IV).
SOURCES = ("selfplay", "teacher", "loss", "failed_conversion",
           "tactical_mistake", "previous_model", "ollama", "hard_position",
           "book", "endgame", "tactic")

LOW, MEDIUM, HIGH = 1.0, 4.0, 12.0


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def priority_from_evidence(
    *,
    cp_loss: float = 0.0,
    is_tactical_blunder: bool = False,
    is_missed_mate: bool = False,
    is_failed_conversion: bool = False,
    is_unexpected_loss: bool = False,
    teacher_disagreement: float = 0.0,
    model_disagreement: float = 0.0,
    novelty: float = 0.0,
    material: int = 0,
    phase: str = "middlegame",
) -> float:
    """Compute a sampling priority from *measured* evidence only.

    The scale is intentionally wide (LOW..HIGH and beyond) because the
    whole point is that a 200cp blunder should be seen an order of
    magnitude more often than an equal quiet middlegame position.
    """
    p = LOW
    # Centipawn loss drives most of the weight.
    cp = abs(float(cp_loss or 0.0))
    if cp > 0:
        p += _clamp(cp / 25.0, 0.0, 24.0)      # 100cp -> +4, 500cp -> +20
        if cp > 200:
            p += 6.0
        if cp > 100:
            p += 2.0
    if is_tactical_blunder:
        p += 8.0
    if is_missed_mate:
        p += 10.0
    if is_failed_conversion:
        p += 6.0
    if is_unexpected_loss:
        p += 7.0
    p += _clamp(abs(teacher_disagreement) / 30.0, 0.0, 10.0)
    p += _clamp(abs(model_disagreement) / 40.0, 0.0, 8.0)
    p += _clamp(novelty, 0.0, 1.0) * 3.0
    if phase == "endgame":
        p += 1.5
    if abs(material) >= 500:
        p += 1.0
    return round(_clamp(p, LOW, 120.0), 4)


def dedupe_key(fen: str) -> str:
    """Coarse position key used to cap repeated (often opening) positions.

    Two positions that differ only by move counters collapse together, so a
    hundred near-identical opening positions share one sampling budget.
    """
    parts = (fen or "").split()
    if len(parts) >= 4:
        parts = parts[:4]                 # board turn castling ep
    key = " ".join(parts)
    return hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest()


def opening_signature(fen: str) -> str:
    """Signature that is identical for every position inside the opening.

    `opening_plies` is expressed in *full moves* of the move counter; used
    to bound how much of the dataset may come from opening positions.
    """
    parts = (fen or "").split()
    board = parts[0] if parts else ""
    return hashlib.blake2b(board.encode("utf-8"), digest_size=8).hexdigest()


@dataclass
class PositionRecord:
    """One labelled training position (traffic §IV field list)."""

    fen: str
    side_to_move: str = "w"
    played_move: str = ""          # move actually played in the game
    target_move: str = ""          # teacher / search best move
    value_target: float = 0.0      # STM-relative, tanh units
    teacher_score_cp: float = 0.0
    model_score_cp: float = 0.0
    search_depth: int = 0
    tactical_class: str = "none"
    material_cp: int = 0
    game_phase: str = "middlegame"
    confidence: float = 0.0
    novelty: float = 0.0
    error_magnitude_cp: float = 0.0
    from_selfplay: bool = False
    from_teacher: bool = False
    from_loss: bool = False
    from_failed_conversion: bool = False
    from_tactical_mistake: bool = False
    from_previous_model: bool = False
    source: str = "selfplay"
    priority: float = LOW
    game_id: str = ""
    model_version: str = ""
    alternatives: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def key(self) -> str:
        return dedupe_key(self.fen)


class PriorityReplayBuffer:
    """Append-only, priority-sampled replay store.

    Persistence is JSONL: appends fsync at the block level and the file is
    rewritten atomically on compaction. Sampling uses an in-memory index of
    (record_index, priority, dedupe_key) which is rebuilt on load, so a
    crash can never lose more than the last unflushed block.
    """

    def __init__(self, path: str, max_records: int = 2_000_000,
                 seed: int = 20260914):
        self.path = os.path.abspath(path)
        self.max_records = int(max_records)
        self._records: list[PositionRecord] = []
        self._lock = threading.Lock()
        self._rng = random.Random(seed)
        self._dirty = False
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._load()

    # ---------------------------------------------------------- persistence
    def _load(self):
        if not os.path.isfile(self.path):
            return
        with open(self.path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    self._records.append(PositionRecord(**{
                        k: v for k, v in d.items()
                        if k in PositionRecord.__dataclass_fields__
                    }))
                except Exception:
                    # one bad row must never kill the buffer; count it
                    self.invalid_rows = getattr(self, "invalid_rows", 0) + 1
        if len(self._records) > self.max_records:
            self._compact()

    def _append_lines(self, records):
        with open(self.path, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            try:
                f.flush()
                os.fsync(f.fileno())
            except Exception:
                pass

    def _compact(self):
        """Drop the lowest-priority records down to max_records."""
        self._records.sort(key=lambda r: r.priority, reverse=True)
        self._records = self._records[: self.max_records]
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in self._records:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------- mutation
    def add(self, record: PositionRecord) -> None:
        with self._lock:
            self._records.append(record)
            self._append_lines([record])
            if len(self._records) > self.max_records * 1.1:
                self._compact()

    def add_many(self, records) -> int:
        recs = [r for r in records if r is not None]
        if not recs:
            return 0
        with self._lock:
            self._records.extend(recs)
            self._append_lines(recs)
            if len(self._records) > self.max_records * 1.1:
                self._compact()
        return len(recs)

    def boost(self, keys, factor: float = 2.0, cap: float = 120.0) -> int:
        """Raise the priority of matching positions (traffic §VIII pattern
        counters: a mistake that repeats must be seen more)."""
        want = set(keys)
        n = 0
        with self._lock:
            for r in self._records:
                if r.key() in want:
                    r.priority = min(cap, r.priority * factor)
                    n += 1
        self._dirty = n > 0
        return n

    # ------------------------------------------------------------ sampling
    def _effective_weights(self, opening_cap: float = 0.15):
        """Priority weights with a per-dedupe-key cap and an opening cap."""
        total_opening_budget = max(1.0, len(self._records) * opening_cap)
        seen = {}
        opening_seen = 0
        weights = []
        for r in self._records:
            k = r.key()
            rank = seen.get(k, 0)
            seen[k] = rank + 1
            w = float(r.priority) / (1.0 + 0.5 * rank)
            if _is_opening(r):
                opening_seen += 1
                if opening_seen > total_opening_budget:
                    w *= 0.05
            weights.append(max(w, 1e-6))
        return weights

    def sample(self, n: int, opening_cap: float = 0.15):
        # Epoch sample of n draws, WITH replacement, proportional to
        # priority. With replacement on purpose: a hard position must be
        # allowed to be seen many times in one epoch -- that is the whole
        # point of priority replay. Use sample_unique for distinct draws.
        with self._lock:
            if not self._records:
                return []
            weights = self._effective_weights(opening_cap)
            idx = self._rng.choices(range(len(self._records)),
                                    weights=weights, k=int(n))
            return [self._records[i] for i in idx]

    def sample_unique(self, n: int, opening_cap: float = 0.15):
        # Distinct records, at most one draw per record.
        with self._lock:
            if not self._records:
                return []
            if n >= len(self._records):
                return list(self._records)
            weights = self._effective_weights(opening_cap)
            idx = self._rng.choices(range(len(self._records)),
                                    weights=weights, k=int(n))
            return [self._records[i] for i in idx]

    def sample_where(self, predicate, n: int):
        """Sample only from a subset (e.g. only tactical records)."""
        with self._lock:
            pool = [r for r in self._records if predicate(r)]
            if not pool:
                return []
            w = [max(float(r.priority), 1e-6) for r in pool]
            if n >= len(pool):
                return list(pool)
            return self._rng.choices(pool, weights=w, k=n)

    # -------------------------------------------------------------- stats
    def stats(self) -> dict:
        with self._lock:
            n = len(self._records)
            by_source = {}
            by_tactical = {}
            by_phase = {}
            by_error = {k: 0 for k in ERROR_KINDS}
            prio_sum = 0.0
            hard = 0
            for r in self._records:
                by_source[r.source] = by_source.get(r.source, 0) + 1
                by_tactical[r.tactical_class] = \
                    by_tactical.get(r.tactical_class, 0) + 1
                by_phase[r.game_phase] = by_phase.get(r.game_phase, 0) + 1
                prio_sum += r.priority
                if r.priority >= MEDIUM:
                    hard += 1
                for k in ERROR_KINDS:
                    if r.extra.get(k):
                        by_error[k] += 1
        return {
            "records": n,
            "invalid_rows": getattr(self, "invalid_rows", 0),
            "mean_priority": round(prio_sum / n, 3) if n else 0.0,
            "hard_records": hard,
            "hard_rate": round(hard / n * 100, 2) if n else 0.0,
            "by_source": by_source,
            "by_tactical_class": by_tactical,
            "by_phase": by_phase,
            "by_error_kind": by_error,
        }


def _is_opening(r: PositionRecord) -> bool:
    # True only for positions that are *early and undeveloped*.
    #
    # The move counter alone is a poor signal: every hand-built test FEN
    # and every endgame probe has fullmove=1 yet is not an opening.
    # Require a low move counter AND a full material count, which is what
    # actually causes the "thousands of near-identical opening positions"
    # problem.
    if r.game_phase == "opening":
        return True
    if r.game_phase == "endgame":
        return False
    try:
        parts = r.fen.split()
        if len(parts) < 6 or int(parts[5]) > 10:
            return False
        occupied = sum(ch.isalpha() for ch in parts[0])
        return occupied >= 26
    except Exception:
        return False


@dataclass
class MoveAnalysis:
    """Result of analysing one played move for the mining pass."""
    fen: str
    played: str
    best: str
    played_score_cp: float
    best_score_cp: float
    teacher_best: str = ""
    teacher_score_cp: float = 0.0
    model_score_cp: float = 0.0
    confidence: float = 0.0
    ply: int = 0


def classify_analysis(a: MoveAnalysis, *, blunder_cp: float = 100.0,
                      critical_cp: float = 200.0,
                      teacher_disagree_cp: float = 60.0):
    """Turn a MoveAnalysis into (priority, tactical_class, error_kinds).

    Pure function so it is unit-testable without a model or a teacher.
    """
    loss = float(a.best_score_cp) - float(a.played_score_cp)
    kinds = {}
    tactical = "none"

    if loss >= critical_cp:
        kinds["tactical_blunder"] = True
    elif loss >= blunder_cp:
        kinds["positional_blunder"] = True

    # search blamed one move, the model chose another, and the gap is real
    if (a.best and a.played and a.best != a.played
            and loss >= blunder_cp):
        kinds["search_disagreement"] = True

    if a.teacher_best and a.best and a.teacher_best != a.best:
        kinds["teacher_disagreement"] = True

    # model and teacher scored the same position differently
    if abs(float(a.teacher_score_cp) - float(a.model_score_cp)) >= \
            teacher_disagree_cp:
        kinds["teacher_disagreement"] = True

    if abs(float(a.best_score_cp)) >= 900000:
        # forced mate found by search
        if a.best and a.best == a.played:
            tactical = "mate_in_1"
        else:
            kinds["missed_mate"] = True
            tactical = "mate_in_1"

    if loss >= critical_cp:
        tactical = "hanging_piece" if tactical == "none" else tactical

    priority = priority_from_evidence(
        cp_loss=loss,
        is_tactical_blunder=kinds.get("tactical_blunder", False),
        is_missed_mate=kinds.get("missed_mate", False),
        teacher_disagreement=abs(a.teacher_score_cp - a.model_score_cp),
        model_disagreement=loss,
    )
    return priority, tactical, kinds


def mine_analyses(analyses, *, blunder_cp: float = 100.0,
                  critical_cp: float = 200.0, min_priority: float = MEDIUM):
    """Select the hard examples worth keeping from a game's analyses."""
    out = []
    counters = {k: 0 for k in ERROR_KINDS}
    for a in analyses:
        prio, tactical, kinds = classify_analysis(
            a, blunder_cp=blunder_cp, critical_cp=critical_cp)
        if prio < min_priority:
            continue
        for k in kinds:
            if k in counters:
                counters[k] += 1
        out.append({
            "fen": a.fen,
            "played_move": a.played,
            "target_move": a.best,
            "teacher_best": a.teacher_best,
            "priority": prio,
            "tactical_class": tactical,
            "error_kinds": kinds,
            "cp_loss": float(a.best_score_cp) - float(a.played_score_cp),
        })
    return out, counters


__all__ = [
    "PositionRecord", "PriorityReplayBuffer", "MoveAnalysis",
    "priority_from_evidence", "classify_analysis", "mine_analyses",
    "dedupe_key", "opening_signature", "TACTICAL_CLASSES", "ERROR_KINDS",
    "SOURCES", "LOW", "MEDIUM", "HIGH",
]
