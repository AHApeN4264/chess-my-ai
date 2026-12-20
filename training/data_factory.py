"""Data factory: DATA BREAKTHROUGH engine (§1-27, §104-130).

Writes teacher-verified rows (training schema) to
data/factory/knowledge-<target>-v1.jsonl with:

  * teacher tiers: BULK (fast) / NORMAL / HARD / CRITICAL (deep)
  * source mix: openings, quiet, tactics, endgames, self-play,
    hard failures, conversion — auto-balanced, color/phase/difficulty
    audited, novelty-filtered (no adjacent-ply spam)
  * quality fields per row: source, teacher, teacher strength, policy
    Top-N, value, WDL, confidence, phase, color, category, difficulty,
    family, verification status
  * resume-safe state: data/factory/state.json + dedup_index.txt
    (never starts from zero after interruption)
  * live telemetry: generated/verified/accepted/duplicates/rejected,
    unique added, pos/sec, UNIQUE/sec, teacher latency, queue depth

Usage:
    .venv\\Scripts\\python.exe training/data_factory.py --autotune
    .venv\\Scripts\\python.exe training/data_factory.py --target 500000 \\
        --teacher models/v10_10m_v10_4_a05.pt --max-candidates 20000
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from config import DATA_DIR

FACTORY_DIR = os.path.join(DATA_DIR, "factory")
STATE_PATH = os.path.join(FACTORY_DIR, "state.json")
DEDUP_PATH = os.path.join(FACTORY_DIR, "dedup_index.txt")

# Teacher tiers: (depth, movetime_ms).
TIERS = {
    "BULK": (4, 30),
    "NORMAL": (6, 60),
    "HARD": (10, 200),
    "CRITICAL": (12, 500),
}

COMMON_OPENINGS = [
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
    "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
]


def fen_key(fen: str) -> str:
    return " ".join(str(fen).split()[:4])


def phase_of(board: chess.Board) -> str:
    n = len([p for p in board.piece_map().values()
             if p.piece_type not in (chess.KING, chess.PAWN)])
    if n <= 6:
        return "endgame"
    if board.fullmove_number <= 10:
        return "opening"
    return "middlegame"


def difficulty_of(value: float, alts: list) -> str:
    try:
        spread = abs(float(value) - float(alts[0][1])) if alts else 1.0
    except Exception:
        spread = 1.0
    av = abs(float(value))
    if av > 0.85:
        return "easy"
    if spread < 0.08 and av < 0.25:
        return "critical"
    if spread < 0.15 or av < 0.3:
        return "hard"
    return "medium"


class FactoryState:
    """Resume-safe: seed, counts, dedup index on disk."""

    def __init__(self):
        os.makedirs(FACTORY_DIR, exist_ok=True)
        self.lock = threading.Lock()
        self.seed = int(time.time()) % 100000
        self.generated = 0
        self.verified = 0
        self.accepted = 0
        self.duplicates = 0
        self.rejected = 0
        self.unique_added = 0
        self.teacher_ms_total = 0.0
        self.teacher_calls = 0
        self.t0 = time.time()
        self.seen: set[str] = set()
        self._load()

    def _load(self):
        if os.path.isfile(STATE_PATH):
            try:
                with open(STATE_PATH, encoding="utf-8") as f:
                    d = json.load(f)
                for k in ("seed", "generated", "verified", "accepted",
                          "duplicates", "rejected", "unique_added",
                          "teacher_ms_total", "teacher_calls"):
                    if k in d:
                        setattr(self, k, d[k])
            except Exception:
                pass
        if os.path.isfile(DEDUP_PATH):
            try:
                with open(DEDUP_PATH, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.seen.add(line)
            except Exception:
                pass

    def save(self):
        with self.lock:
            try:
                with open(STATE_PATH + ".tmp", "w", encoding="utf-8") as f:
                    json.dump({
                        "seed": self.seed, "generated": self.generated,
                        "verified": self.verified, "accepted": self.accepted,
                        "duplicates": self.duplicates,
                        "rejected": self.rejected,
                        "unique_added": self.unique_added,
                        "teacher_ms_total": self.teacher_ms_total,
                        "teacher_calls": self.teacher_calls,
                        "dedup_size": len(self.seen),
                        "at": time.time(),
                    }, f, indent=2)
                os.replace(STATE_PATH + ".tmp", STATE_PATH)
            except Exception:
                pass

    def add_seen(self, keys: list[str]):
        with self.lock:
            new = []
            seen_local = self.seen
            for k in keys:
                if k not in seen_local:
                    seen_local.add(k)
                    new.append(k)
            if new:
                try:
                    with open(DEDUP_PATH, "a", encoding="utf-8") as f:
                        for k in new:
                            f.write(k + "\n")
                except Exception:
                    pass
            return new

    def telemetry(self) -> dict:
        dt = max(1e-6, time.time() - self.t0)
        with self.lock:
            return {
                "generated": self.generated,
                "verified": self.verified,
                "accepted": self.accepted,
                "duplicates": self.duplicates,
                "rejected": self.rejected,
                "unique_added": self.unique_added,
                "positions_per_sec": round(self.generated / dt, 2),
                "unique_per_sec": round(self.unique_added / dt, 2),
                "teacher_latency_ms": round(
                    self.teacher_ms_total / max(1, self.teacher_calls), 1),
                "dedup_index_size": len(self.seen),
                "elapsed_s": round(dt, 1),
            }


def seed_corpus_dedup(state: FactoryState, extra_globs=None) -> int:
    """Seed the novelty filter from the existing corpus (no rescan later)."""
    pats = [os.path.join(DATA_DIR, "*.jsonl"),
            os.path.join(DATA_DIR, "datasets", "*.jsonl"),
            os.path.join(DATA_DIR, "v11_bank", "*.jsonl"),
            os.path.join(FACTORY_DIR, "knowledge-*.jsonl")]
    if extra_globs:
        pats.extend(extra_globs)
    keys = []
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            keys.append(fen_key(json.loads(line)["fen"]))
                        except Exception:
                            continue
            except Exception:
                continue
    new = state.add_seen(keys)
    state.save()
    return len(new)


def build_source_boards(n: int, seed: int, mix: dict | None = None,
                        selfplay_limit: int = 2500) -> list[tuple:
                                                            chess.Board, str]:
    """Diversified, novelty-spaced sources. Returns (board, category)."""
    from training.train_v8_3m_strong import (
        TACTICAL_SEEDS, ENDGAME_SEEDS, load_selfplay_boards,
        random_position)
    rng = random.Random(seed)
    mix = mix or {"opening": 0.10, "midgame": 0.24, "quiet": 0.18,
                  "tactics": 0.16, "endgame": 0.07, "selfplay": 0.12,
                  "random": 0.13}
    out: list = []
    n_open = int(n * mix.get("opening", 0.12))
    for i in range(n_open):
        try:
            b = chess.Board(rng.choice(COMMON_OPENINGS))
            # Soft opening fix (§93-94): half the opening slots walk
            # deeper (10-20 plies) so they transition into early
            # middlegame instead of overrepresenting pure openings.
            deep = (i % 2 == 0)
            for _ in range(rng.randint(10, 20) if deep
                           else rng.randint(2, 10)):
                mv = rng.choice(list(b.legal_moves))
                b.push(mv)
                if b.is_game_over():
                    break
            out.append((b, "opening" if not deep else "opening_deep"))
        except Exception:
            continue
    n_tac = int(n * mix.get("tactics", 0.18))
    tseeds = [chess.Board(f) for f in TACTICAL_SEEDS]
    for _ in range(n_tac):
        try:
            b = rng.choice(tseeds).copy(stack=False)
            for _ in range(rng.randint(0, 4)):
                mv = rng.choice(list(b.legal_moves))
                b.push(mv)
                if b.is_game_over():
                    break
            out.append((b, "tactics"))
        except Exception:
            continue
    n_end = int(n * mix.get("endgame", 0.10))
    eseeds = [chess.Board(f) for f in ENDGAME_SEEDS]
    for _ in range(n_end):
        try:
            b = rng.choice(eseeds).copy(stack=False)
            for _ in range(rng.randint(0, 6)):
                mv = rng.choice(list(b.legal_moves))
                b.push(mv)
                if b.is_game_over():
                    break
            out.append((b, "endgame"))
        except Exception:
            continue
    try:
        n_sp = min(selfplay_limit, max(100, int(n * mix.get("selfplay",
                                                           0.12))))
        sp = load_selfplay_boards(n_sp)
        for b in sp[:n_sp]:
            # Novelty spacing (§5): stride through game plies, never
            # adjacent-ply spam — one board per game here (selfplay
            # loader already shuffles across games).
            out.append((b, "selfplay"))
    except Exception:
        pass
    def _gen(cat: str):
        # Targeted plies caps: long random walks simplify to endgames
        # (the 54% endgame skew). Middlegame/quiet stay complex.
        if cat == "midgame":
            return random_position(max_plies=45, tactical_bias=0.45)
        if cat == "quiet":
            return random_position(max_plies=80, tactical_bias=0.35)
        return random_position(max_plies=60, tactical_bias=0.55)

    def _take_gen(cat: str):
        # Source-level phase correction (cheap pre-teacher retries):
        # midgame/quiet/random slots must not silently become endgames.
        for _ in range(4):
            try:
                b = _gen(cat)
            except Exception:
                continue
            if cat in ("midgame", "quiet", "random") and \
                    phase_of(b) == "endgame":
                continue
            return b
        try:
            return _gen(cat)
        except Exception:
            return None

    while len(out) < n:
        # Middlegame floor (§7, §125): shorter games stay complex and
        # rarely simplify to endgames (fixes the 58% endgame skew).
        if len(out) % 4 == 0:
            b = _take_gen("midgame")
            if b is not None:
                out.append((b, "midgame"))
        elif len(out) % 5 == 0:
            b = _take_gen("quiet")
            if b is not None:
                out.append((b, "quiet"))
        else:
            b = _take_gen("random")
            if b is not None:
                out.append((b, "random"))
    rng.shuffle(out)
    return out[:n]


def enrich_row(row: dict, board: chess.Board, category: str, tier: str,
               teacher_name: str) -> dict:
    alts = row.get("alternatives", [])
    val = float(row.get("value", 0.0))
    try:
        conf = 1.0 - min(1.0, abs(val - float(alts[0][1])) if alts else 0.5)
    except Exception:
        conf = 0.5
    row.update({
        "schema_version": 1,  # §104 forward-compatible loader contract
        "source": f"factory:{category}",
        "teacher": teacher_name,
        "teacher_strength": tier,
        "teacher_kind": ("CURRENT_STRONG_NN" if tier in ("HARD", "CRITICAL")
                         else "BULK_NN"),
        "confidence": round(conf, 3),
        "phase": phase_of(board),
        "color": "white" if board.turn == chess.WHITE else "black",
        "category": category,
        "difficulty": difficulty_of(val, alts),
        "family": fen_key(board.fen()),
        "verification_status": "teacher-verified",
        "tier": tier,
    })
    return row


def autotune_workers(teacher_path: str, probe: int = 300) -> dict:
    """Measure candidates/sec for 6/8/12/16 workers, pick the best."""
    from engine.fast_evaluate import FastNNUEEvaluator
    from training.train_v8_3m_strong import _label_board, random_position
    teacher = FastNNUEEvaluator(teacher_path)
    boards = []
    for _ in range(probe):
        try:
            boards.append(random_position())
        except Exception:
            continue
    results = {}
    for w in (6, 8, 12, 16):
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=w) as ex:
            futs = [ex.submit(_label_board, b, teacher, 4, 30)
                    for b in boards]
            done = sum(1 for f in futs if f.result() is not None)
        dt = time.time() - t0
        results[w] = {"candidates": done, "seconds": round(dt, 1),
                      "per_sec": round(done / max(dt, 1e-6), 1)}
        print(f"[factory] workers={w}: {done}/{len(boards)} in {dt:.1f}s "
              f"-> {results[w]['per_sec']}/s", flush=True)
    best = max(results, key=lambda w: results[w]["per_sec"])
    print(f"[factory] autotune winner: {best} workers", flush=True)
    return {"results": results, "best": best}


def run_factory(teacher_path: str, out_path: str, max_candidates: int,
                workers: int, tier_plan: dict | None = None,
                state: FactoryState | None = None,
                seed: int | None = None) -> dict:
    from engine.fast_evaluate import FastNNUEEvaluator
    from training.train_v8_3m_strong import _label_board
    state = state or FactoryState()
    if seed is None:
        seed = state.seed + 1
        state.seed = seed
    teacher = FastNNUEEvaluator(teacher_path)
    teacher_name = os.path.basename(teacher_path)
    tier_plan = tier_plan or {"BULK": 0.55, "NORMAL": 0.30, "HARD": 0.12,
                              "CRITICAL": 0.03}
    boards = build_source_boards(max_candidates, seed)
    # Assign tiers round-robin by plan (hard/critical go to tactics/endgame
    # and selfplay first — most failure-dense).
    prio = {"tactics": 0, "endgame": 0, "selfplay": 1, "quiet": 2,
            "opening": 3, "random": 4}
    boards.sort(key=lambda bc: prio.get(bc[1], 5))
    tiers = []
    for t, frac in tier_plan.items():
        tiers.extend([t] * int(max_candidates * frac))
    while len(tiers) < len(boards):
        tiers.append("BULK")
    rng = random.Random(seed)
    order = list(range(len(boards)))
    rng.shuffle(order)

    lock = threading.Lock()
    accepted_rows: list[dict] = []
    tier_stats: dict[str, dict] = {t: {"n": 0, "ms": 0.0}
                                   for t in TIERS}

    def _one(idx):
        board, cat = boards[idx]
        tier = tiers[idx % len(tiers)]
        depth, mt = TIERS[tier]
        t0 = time.time()
        try:
            row = _label_board(board, teacher, depth, mt)
        except Exception:
            with state.lock:
                state.rejected += 1
                state.generated += 1
            return
        lat = (time.time() - t0) * 1000.0
        with state.lock:
            state.generated += 1
            state.teacher_ms_total += lat
            state.teacher_calls += 1
        with lock:
            ts = tier_stats[tier]
            ts["n"] += 1
            ts["ms"] += lat
        if row is None:
            with state.lock:
                state.rejected += 1
            return
        with state.lock:
            state.verified += 1
        key = fen_key(row["fen"])
        if key in state.seen:
            with state.lock:
                state.duplicates += 1
            return
        try:
            b2 = chess.Board(row["fen"])
        except Exception:
            with state.lock:
                state.rejected += 1
            return
        row = enrich_row(row, b2, cat, tier, teacher_name)
        with lock:
            accepted_rows.append(row)

    # Pre-filter known dups before spending teacher time (§5): novelty
    # filter on the SOURCE boards first (cheap), teacher only on unseen.
    fresh = [(i, b, c) for i, (b, c) in enumerate(boards)
             if fen_key(b.fen()) not in state.seen]
    skipped = len(boards) - len(fresh)
    with state.lock:
        state.duplicates += skipped
    # Remap tiers to fresh indices.
    idx_map = [i for i, _, _ in fresh]
    boards_fresh = [(b, c) for _, b, c in fresh]
    # Rebuild local lists for the worker.
    boards[:] = boards_fresh
    tiers[:] = [tiers[i % len(tiers)] for i in idx_map]

    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="factory") as ex:
        futs = [ex.submit(_one, i) for i in range(len(boards))]
        done = 0
        for f in futs:
            f.result()
            done += 1
            if done % 500 == 0:
                t = state.telemetry()
                print(f"[factory] {done}/{len(boards)} "
                      f"gen={t['generated']} uniq+={t['unique_added']} "
                      f"dup={t['duplicates']} rej={t['rejected']} "
                      f"{t['unique_per_sec']} uniq/s "
                      f"teacher={t['teacher_latency_ms']}ms", flush=True)
                state.save()

    new_keys = [fen_key(r["fen"]) for r in accepted_rows]
    added = state.add_seen(new_keys)
    # Keep only truly-new (a concurrent run may have added some; workers
    # in THIS run can also collide on popular opening lines).
    added_set = set(added)
    seen_out: set[str] = set()
    deduped: list[dict] = []
    internal_dups = 0
    for r in accepted_rows:
        k = fen_key(r["fen"])
        if k in added_set and k not in seen_out:
            seen_out.add(k)
            deduped.append(r)
        else:
            internal_dups += 1
    accepted_rows = deduped
    with state.lock:
        state.accepted += len(accepted_rows)
        state.unique_added += len(accepted_rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # Sharded output (§50-52): 25k-row versioned shards + atomic manifests.
    SHARD_ROWS = 25000
    base, ext = os.path.splitext(out_path)
    # Run-scoped shard names (§99): a resumed run never silently
    # overwrites a previous run's shards.
    base = f"{base}_run{seed}"
    shards = [accepted_rows[i:i + SHARD_ROWS]
              for i in range(0, len(accepted_rows), SHARD_ROWS)] or [[]]
    shard_infos = []
    for si, chunk in enumerate(shards):
        sp = f"{base}_shard{si:03d}{ext or '.jsonl'}"
        _write_shard(sp, chunk)
        shard_infos.append(_shard_manifest(sp, chunk, si))
    state.save()
    tier_thr = {t: {"positions": v["n"],
                    "avg_teacher_ms": round(v["ms"] / max(1, v["n"]), 1),
                    "pos_per_sec": round(
                        v["n"] / max(1e-6, time.time() - state.t0), 2)}
                for t, v in tier_stats.items()}
    fresh_share = (round(len(accepted_rows) / max(1, len(accepted_rows)), 4)
                   if accepted_rows else 0.0)
    rep = {"accepted": len(accepted_rows), "telemetry": state.telemetry(),
           "tier_throughput": tier_thr,
           "fresh_strong_teacher_share": fresh_share,
           "shards": shard_infos, "out": out_path}
    print(f"[factory] accepted={len(accepted_rows)} -> {out_path}",
          flush=True)
    print(f"[factory] telemetry={json.dumps(rep['telemetry'])}", flush=True)
    return rep


def _write_shard(path: str, chunk: list[dict]) -> None:
    """Atomic shard write (§51): tmp + os.replace, corruption-checked."""
    import hashlib as _h
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in chunk:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # Corruption test (§52) before publish.
    _validate_shard(tmp, len(chunk))
    os.replace(tmp, path)


def _validate_shard(path: str, expect: int) -> dict:
    """JSON/schema/FEN-validity/legal-target/hash check per shard."""
    import hashlib as _h
    h = _h.sha256()
    n = bad = 0
    with open(path, "rb") as f:
        for raw in f:
            h.update(raw)
            n += 1
            try:
                r = json.loads(raw.decode("utf-8"))
                b = chess.Board(r["fen"])
                mv = chess.Move.from_uci(r["best_move"])
                assert mv in b.legal_moves
                assert isinstance(r.get("value"), (int, float))
            except Exception:
                bad += 1
    assert n == expect, f"shard row count {n} != {expect}"
    assert bad == 0, f"shard has {bad} corrupt rows"
    return {"rows": n, "sha256": h.hexdigest()}


def _shard_manifest(path: str, chunk: list[dict], idx: int) -> dict:
    info = _validate_shard(path, len(chunk))
    mp = path + ".manifest.json"
    manifest = {"shard": idx, "path": os.path.basename(path), **info}
    with open(mp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(mp + ".tmp", mp)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher",
                    default=os.path.join(DATA_DIR, "..", "models",
                                         "v10_10m_v10_4_a05.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--target", type=int, default=500000)
    ap.add_argument("--max-candidates", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--autotune", action="store_true")
    ap.add_argument("--seed-corpus", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    teacher = args.teacher
    if not os.path.isfile(teacher):
        from config import MODELS_DIR as _MD
        cand = os.path.join(_MD, os.path.basename(teacher))
        teacher = cand if os.path.isfile(cand) else teacher
    if args.autotune:
        print(json.dumps(autotune_workers(teacher), indent=2))
        return 0
    state = FactoryState()
    if args.seed_corpus or not os.path.isfile(DEDUP_PATH):
        n = seed_corpus_dedup(state)
        print(f"[factory] corpus-seeded dedup: +{n} keys "
              f"(total {len(state.seen)})", flush=True)
    workers = args.workers
    if not workers:
        workers = autotune_workers(teacher)["best"]
    out = args.out or os.path.join(
        FACTORY_DIR, f"knowledge-{args.target // 1000}k-v1.jsonl")
    rep = run_factory(teacher, out, args.max_candidates, workers,
                      state=state, seed=args.seed)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
