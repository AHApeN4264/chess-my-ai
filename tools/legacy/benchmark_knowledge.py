"""Knowledge overhead benchmark (§48): OLD vs FAST vs HQ vs +NOVELTY/+HARD.

Compares on the same FEN set:
  OLD sequential      - per-position teacher analyse_single (depth 12)
  FAST build-only     - FEN + legal moves + features + hash + serialize + write
  HQ workers          - TeacherPool analyse at 1/2/4/8 workers (+auto-select)
  NEW + NOVELTY       - FAST + novelty/classify/model-uncertainty scoring
  NEW + HARD MINING   - full KnowledgeMiner pass (selective teacher, nn backend)

Writes reports/benchmark_knowledge.json. No stockfish required (nn teacher).
"""
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import time

import chess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

from engine.knowledge import features as F
from engine.knowledge import classify as C
from engine.knowledge import novelty as N
from engine.knowledge.config import KnowledgeConfig
from engine.knowledge.db import KnowledgeDB
from engine.knowledge.pipeline import KnowledgeMiner
from engine.knowledge.teachers import (TeacherPool, analyse_single,
                                       auto_select_workers)


def gen_fens(n: int, seed: int = 11) -> list:
    rng = random.Random(seed)
    out = []
    b = chess.Board()
    while len(out) < n:
        b.reset()
        plies = rng.randint(8, 80)
        for _ in range(plies):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over():
                break
            b.push(rng.choice(legal))
        if b.is_game_over() or not list(b.legal_moves):
            continue
        f = b.fen()
        if f not in out:
            out.append(f)
    return out


def bench_old_sequential(fens, model_path):
    t = time.time()
    for f in fens:
        analyse_single(f, 12, 150, None, model_path)
    dt = time.time() - t
    return len(fens) / dt, dt


def bench_fast_build(fens):
    t = time.time()
    buf = io.StringIO()
    n = 0
    for f in fens:
        b = chess.Board(f)
        lm = list(b.legal_moves)
        feats = F.extract(b)
        h = hashlib.blake2b(f.encode(), digest_size=8).hexdigest()
        buf.write(json.dumps({"fen": f, "moves": len(lm),
                              "fp": F.fingerprint(b, feats),
                              "hash": h}) + "\n")
        n += 1
    blob = buf.getvalue().encode()
    p = os.path.join(tempfile.gettempdir(), "kbench_shard.jsonl")
    with open(p, "wb") as fh:
        fh.write(blob)
    dt = time.time() - t
    return n / dt, dt


def bench_hash(fens):
    t = time.time()
    for f in fens:
        hashlib.blake2b(f.encode(), digest_size=8).hexdigest()
    return len(fens) / (time.time() - t)


def bench_hq(fens, model_path, workers):
    items = [(f, 12, 150) for f in fens]
    pool = TeacherPool(workers=workers, model_path=model_path)
    t = time.time()
    try:
        pool.analyse(items)
    finally:
        pool.close()
    dt = time.time() - t
    return len(fens) / dt, dt


def bench_novelty(fens, model_path):
    from engine.fast_evaluate import FastNNUEEvaluator
    ev = FastNNUEEvaluator(model_path, device="cpu")
    det = N.NoveltyDetector(None)
    t = time.time()
    scored = 0
    for f in fens:
        b = chess.Board(f)
        feats = F.extract(b)
        emb = F.embedding(b, feats)
        pred = N.model_predict(ev, b)
        det.score(b, feats, emb, F.pos_hash(f),
                  F.coarse_fingerprint(b, feats),
                  {"entropy": pred["entropy"], "gap": pred["gap"]})
        C.classify(b, feats)
        scored += 1
    dt = time.time() - t
    return scored / dt, dt


def bench_miner(fens, model_path, dbpath):
    cfg = KnowledgeConfig(select_top_k=32)
    db = KnowledgeDB(dbpath)
    miner = KnowledgeMiner(cfg, db, None, model_version="bench")
    t = time.time()
    stats = miner.mine_positions(fens, source="bench", model_path=model_path)
    dt = time.time() - t
    db.close()
    return len(fens) / dt, dt, stats


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fens", type=int, default=600)
    ap.add_argument("--teacher-subset", type=int, default=120)
    ap.add_argument("--model", default="models/v8_3m_strong.pt")
    a = ap.parse_args()
    model = a.model if os.path.isfile(a.model) else None
    print(f"[bench] generating {a.fens} FENs...", flush=True)
    fens = gen_fens(a.fens)
    sub = fens[:a.teacher_subset]
    rep = {"fens": len(fens), "teacher_subset": len(sub), "model": model}

    r = bench_hash(fens)
    rep["hash_blake2b8_pos_s"] = round(r, 1)
    print(f"[bench] hash blake2b-8: {r:,.0f} pos/s", flush=True)

    r, dt = bench_fast_build(fens)
    rep["fast_build_pos_s"] = round(r, 1)
    print(f"[bench] FAST build-only: {r:,.0f} pos/s", flush=True)

    r, dt = bench_old_sequential(sub, model)
    rep["old_sequential_pos_s"] = round(r, 1)
    rep["old_teacher_calls"] = len(sub)
    print(f"[bench] OLD sequential teacher: {r:,.1f} pos/s", flush=True)

    rates = {}
    for w in (1, 2, 4, 8):
        r, dt = bench_hq(sub, model, w)
        rates[w] = round(r, 1)
        print(f"[bench] HQ workers={w}: {r:,.1f} pos/s", flush=True)
    rep["hq_rates"] = rates
    best, _ = auto_select_workers(lambda n: dict(
        ((w, rates[w]) for w in rates))[n], tuple(rates))
    rep["auto_workers"] = best
    print(f"[bench] auto-selected workers: {best} (90%-of-peak rule)",
          flush=True)

    r, dt = bench_novelty(fens, model)
    rep["novelty_scoring_pos_s"] = round(r, 1)
    print(f"[bench] NEW + NOVELTY scoring: {r:,.0f} pos/s", flush=True)

    dbpath = os.path.join(tempfile.gettempdir(), "kbench_know.sqlite3")
    if os.path.isfile(dbpath):
        os.remove(dbpath)
    r, dt, stats = bench_miner(fens, model, dbpath)
    rep["hard_mining_pos_s"] = round(r, 1)
    rep["hard_mining_stats"] = stats
    saved = len(fens) - stats.get("teacher_calls", len(fens))
    rep["teacher_calls_saved"] = saved
    rep["teacher_calls_saved_pct"] = round(100.0 * saved / max(1, len(fens)),
                                           1)
    print(f"[bench] NEW + HARD MINING: {r:,.1f} pos/s, "
          f"teacher calls {stats.get('teacher_calls')}/{len(fens)} "
          f"(saved {rep['teacher_calls_saved_pct']}%)", flush=True)
    try:
        sz = os.path.getsize(dbpath)
    except Exception:
        sz = 0
    rep["knowledge_db_bytes"] = sz

    out = os.path.join(BASE_DIR, "reports", "benchmark_knowledge.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print(f"[bench] wrote {out}", flush=True)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
