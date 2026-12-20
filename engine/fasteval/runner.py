"""Orchestrator: presets, auto-tune, three-tier eval, train-eval, FAST->HQ.

- run_benchmark_fast: throughput-first, batch/parallel autotune.
- run_fast_eval: KNOWN / UNKNOWN / UNKNOWN-HARD + OVERALL, shared starts.
- run_train_eval: new model vs baseline on identical starts + regression gate.
All results persist to evaluation.sqlite3; long runs use JobManager resume.
"""
import hashlib
import itertools
import json
import os
import platform
import random
import time

import chess
import torch

from engine.fasteval.batch import BatchInferenceEngine
from engine.fasteval.sim import GamePool, PoolConfig
from engine.fasteval.store import EvalStore
from engine.fasteval import metrics as MX
from engine.fasteval.opponents import RandomPlayer, MaterialPlayer, ModelSpec

PRESETS = {"quick": 2000, "standard": 20000, "serious": 100000,
           "large": 1000000, "extreme": 10000000,
           "conversion": 10000, "generalization": 25000}


def hardware_info(device):
    info = {"platform": platform.platform(), "cpu_count": os.cpu_count(),
            "torch": torch.__version__, "device": device}
    if device == "cuda" and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    return info


def resolve_opponent(spec, models_dir):
    """(kind, path_or_None, display). kind in model/random/material."""
    from config import BEST_MODEL_PATH, CURRENT_MODEL_PATH
    s = (spec or "material").strip()
    low = s.lower()
    if low in ("random", "material"):
        return low, None, low
    if low in ("best", "current"):
        p = BEST_MODEL_PATH if low == "best" else CURRENT_MODEL_PATH
        return "model", p, f"{low}({os.path.basename(p)})"
    p = s if os.path.isabs(s) else os.path.join(models_dir, s)
    if os.path.isfile(p):
        return "model", p, os.path.basename(p)
    if os.path.isfile(s):
        return "model", s, os.path.basename(s)
    raise FileNotFoundError(f"Opponent not found: {spec}")


def cycle_starts(fens_with_buckets, seed, paired=False):
    """Seeded shuffled cycle. paired=True yields each start twice in a row
    so consecutive games swap colors on the SAME fen (§47 fair Elo)."""
    rng = random.Random(seed)
    items = list(fens_with_buckets)
    rng.shuffle(items)
    if paired:
        items = [x for pair in zip(items, items) for x in pair]
    return itertools.cycle(items)


def startpos_starts():
    return [("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
             "STARTPOS")]


def build_engine(model_path, opp_kind, opp_path, device, seed):
    engine = BatchInferenceEngine(device=device)
    baselines = {}
    loaded_a = engine.add_model("A", model_path)
    spec_a = ModelSpec("A", model_path, loaded_a.params, loaded_a.hash)
    if opp_kind == "model":
        loaded_b = engine.add_model("B", opp_path)
        spec_b = ModelSpec("B", opp_path, loaded_b.params, loaded_b.hash)
        b_key = "B"
    elif opp_kind == "random":
        baselines["random"] = RandomPlayer(seed)
        spec_b = ModelSpec("random", "", 0, "random")
        b_key = "random"
    else:
        baselines["material"] = MaterialPlayer(seed)
        spec_b = ModelSpec("material", "", 0, "material")
        b_key = "material"
    return engine, baselines, spec_a, spec_b, b_key


def benchmark_id_for(kind, cfg_dict):
    raw = json.dumps({"kind": kind, **cfg_dict}, sort_keys=True, default=str)
    return f"{kind}_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


def autotune_parallel(engine, a_key, baselines, spec_a, spec_b, b_key,
                      starts_fn, candidates=(512, 1024, 2048, 4096),
                      games_each=1500, batch_size=1024, seed=0,
                      peak_ratio=0.90):
    """Pick MINIMUM parallel_games reaching peak_ratio of peak games/sec."""
    table = {}
    for pg in candidates:
        cfg = PoolConfig(parallel_games=pg, batch_size=batch_size,
                         temperature=0.0, seed=seed, archive_mode="none")
        pool = GamePool(engine, a_key, b_key, spec_a.name, spec_b.name,
                        starts_fn(), cfg, None, None, baselines)
        tp = pool.run(games_each)
        table[pg] = round(tp["games_per_sec"], 2)
    peak = max(table.values())
    best = max(table)
    for pg in sorted(table):
        if table[pg] >= peak * peak_ratio:
            best = pg
            break
    return best, table


def run_tournament(engine, baselines, spec_a, spec_b, a_key, b_key, starts,
                   games, cfg, store, benchmark_id, progress_cb=None,
                   start_game_id=0, job=None):
    """Resume-safe: already-done games are skipped (same count, no restart
    from zero); new rows continue game ids so REPLACE never loses data."""
    pos0 = engine.positions
    inf0 = engine.inferences
    pool = GamePool(engine, a_key, b_key, spec_a.name, spec_b.name, starts,
                    cfg, store, benchmark_id, baselines,
                    start_game_id=start_game_id)

    def _cb(done, total, tp):
        if job is not None:
            try:
                from engine.checkpoint_manager import JobManager
                JobManager().update_job_status(
                    job["job_id"], "RUNNING",
                    completed=start_game_id + done)
            except Exception:
                pass
        if progress_cb is not None:
            progress_cb(done, total, tp)

    tp = pool.run(games, progress_cb=_cb if job is not None else progress_cb)
    if job is not None:
        try:
            from engine.checkpoint_manager import JobManager
            JobManager().update_job_status(
                job["job_id"], "RUNNING",
                completed=start_game_id + pool.games_done)
        except Exception:
            pass
    # per-run (not cumulative) inference counters: honest pos/sec (§37)
    tp = dict(tp)
    tp["positions"] = engine.positions - pos0
    tp["inferences"] = engine.inferences - inf0
    tp["positions_per_sec"] = tp["positions"] / max(1e-9, tp["elapsed_s"])
    return pool, tp


def summarize_side(pool, tp, batch_size, parallel_games):
    """A-perspective summary from pool counters (exact, no store needed).

    tp["positions"]/tp["inferences"] are per-run deltas (see run_tournament),
    so positions/sec reflects this tier only — never cumulative (§37).
    """
    sc = pool.score_a
    duel = MX.elo_duel(sc["wins"], sc["draws"], sc["losses"])
    wr = MX.winrate_stats(sc["wins"], sc["draws"], sc["losses"])
    avg_plies = (sum(b["plies"] for b in pool.bucket_stats.values()) /
                 max(1, pool.games_done))
    conv = conversion_stats(pool)
    dc = dict(getattr(pool, "draw_classes", {}))
    n = max(1, pool.games_done)
    bad_draw_rate = round(dc.get("BAD_DRAW", 0) / n * 100, 2)
    # term rate only: draw_classes LOOP_DRAW counts the same games again
    loop_rate = round(pool.term_counts.get("LOOP_DRAW", 0) / n * 100, 2)
    return {
        "wins_a": sc["wins"], "draws": sc["draws"], "wins_b": sc["losses"],
        "win_rate_a": wr["win_rate"], "win_rate_ci": wr["win_rate_ci"],
        "loss_rate": wr["loss_rate"], "draw_rate": wr["draw_rate"],
        "elo_a": duel["elo"], "elo_lo": duel["lo"], "elo_hi": duel["hi"],
        "elo_score": duel["score"], "avg_plies": round(avg_plies, 1),
        "plies": pool.plies_stats(),
        "terminations": pool.term_rates(),
        "draw_classes": dc,
        "bad_draw_rate": bad_draw_rate,
        "loop_rate": loop_rate,
        "conversion": conv,
        "win_before": MX.win_before_buckets(pool.won_plies_a),
        "decisive_rate": round(tp.get("decisive_rate", 0.0), 2),
        "max_plies_rate": round(tp.get("max_plies_rate", 0.0), 2),
        "decisions_per_sec": round(tp.get("decisions_per_sec", 0.0), 1),
        "active_games": tp.get("active_games", 0),
        "completed_games": tp.get("completed_games", pool.games_done),
        "games_per_sec": round(tp["games_per_sec"], 1),
        "moves_per_sec": round(tp["moves_per_sec"], 1),
        "positions_per_sec": round(tp["positions_per_sec"], 1),
        "inference_per_sec": round(
            tp["inferences"] / max(1e-9, tp["elapsed_s"]), 1),
        "elapsed_s": round(tp["elapsed_s"], 1),
        "batch_size": batch_size, "parallel_games": parallel_games,
    }


def accuracy_pass(engine, model_key, rows, batch_size=1024):
    """Best-move accuracy / value MAE / mate on teacher-labeled rows (§10-12).

    rows: [{fen, best_move, teacher_cp, mate_in}]. Only labeled rows count.
    """
    import numpy as np
    from model.features import board_to_features
    from engine.fasteval import masks as M

    lab = [r for r in rows if r.get("best_move")]
    if not lab:
        return {"n": 0}
    top1 = top3 = top5 = mate_ok = mate_n = 0
    val_errs = []
    confs, corrects = [], []
    for st in range(0, len(lab), batch_size):
        chunk = lab[st:st + batch_size]
        boards, legal = [], []
        for r in chunk:
            try:
                b = chess.Board(r["fen"])
                boards.append(b)
                legal.append(list(b.legal_moves))
            except Exception:
                boards.append(None)
                legal.append([])
        idx = [i for i, b in enumerate(boards) if b is not None]
        if not idx:
            continue
        feats = np.stack([board_to_features(boards[i]) for i in idx])
        v, pf, pt = engine.infer(feats, model_key)
        logits = (pf[:, :, None] + pt[:, None, :]).reshape(len(idx), 4096)
        mask = M.build_masks([legal[i] for i in idx])
        probs = M.masked_softmax(logits.astype(np.float32), mask)
        order = np.argsort(-probs, axis=1)
        for j, i in enumerate(idx):
            r = chunk[i]
            try:
                bm = chess.Move.from_uci(r["best_move"])
                bflat = bm.from_square * 64 + bm.to_square
            except Exception:
                continue
            ranked = [int(x) for x in order[j] if mask[j, x]][:5]
            if ranked and ranked[0] == bflat:
                top1 += 1
            if bflat in ranked[:3]:
                top3 += 1
            if bflat in ranked[:5]:
                top5 += 1
            confs.append(float(probs[j][ranked[0]]) if ranked else 0.0)
            corrects.append(bool(ranked and ranked[0] == bflat))
            if r.get("teacher_cp") is not None:
                # value head is STM-POV tanh; teacher_cp convert to STM tanh
                b = boards[i]
                tcp = float(r["teacher_cp"])
                if not b.turn == chess.WHITE:
                    tcp = -tcp
                import math
                tgt = math.tanh(tcp / 600.0)
                val_errs.append(abs(float(v[j]) - tgt))
            if r.get("mate_in") is not None:
                mate_n += 1
                if ranked and ranked[0] == bflat:
                    mate_ok += 1
    n = len([r for r in lab])
    out = {"n": n, "top1": MX.accuracy_stats(top1, n),
           "top3": MX.accuracy_stats(top3, n),
           "top5": MX.accuracy_stats(top5, n)}
    if val_errs:
        out["value_mae"] = round(sum(val_errs) / len(val_errs), 4)
    if mate_n:
        out["mate"] = MX.accuracy_stats(mate_ok, mate_n)
    if confs:
        cal = MX.ece_brier(confs, corrects)
        out.update({"ece": cal["ece"], "brier": cal["brier"],
                    "conf_buckets": MX.confidence_buckets(confs, corrects)})
    return out


def conversion_stats(pool):
    """Conversion v2: opportunities / success / failed / false signals (§5).

    conversion_rate is computed on REAL chances only
    (success / (success + failed)); collapsed spikes are reported
    separately as false_signals and never inflate the denominator.
    A noisy value head therefore cannot fake a good conversion rate,
    nor can it hide behind one."""
    opp = pool.conv_opportunities
    failed = pool.conv_failed
    false_sig = getattr(pool, "conv_false_signals", 0)
    success = getattr(pool, "conv_success", 0)
    real = success + failed
    return {"opportunities": opp, "converted": success, "failed": failed,
            "false_signals": false_sig,
            "conversion_rate": round(success / real * 100, 2) if real else 0.0,
            "failed_rate": round(failed / real * 100, 2) if real else 0.0,
            "false_rate": round(false_sig / opp * 100, 2) if opp else 0.0}


def print_dashboard(title, summary):
    print()
    print("=" * 64)
    print(title)
    tiers = summary.get("tiers", {})
    order = (["overall"] if isinstance(summary.get("overall"), dict)
             else []) + [t for t in ("known", "unknown", "unknown-hard",
                                     "conversion", "short") if t in tiers] \
        + [t for t in tiers if t not in ("known", "unknown", "unknown-hard",
                                         "conversion", "short")]
    for tier in order:
        t = tiers.get(tier) if tier != "overall" else summary.get("overall")
        if not isinstance(t, dict) or not t:
            continue
        n = t.get('wins_a', 0) + t.get('draws', 0) + t.get('wins_b', 0) or 1
        w = t.get('wins_a', 0) / n * 100
        l = t.get('wins_b', 0) / n * 100
        d = t.get('draws', 0) / n * 100
        print(f"{tier.upper():<12} Win {w:6.2f}% "
              f"Loss {l:6.2f}% "
              f"Draw {d:6.2f}% "
              f"Elo {t.get('elo_a', 0):7.1f} "
              f"n={n}")
    if summary.get("gap") is not None:
        print(f"GENERALIZATION GAP: {summary['gap']}%")
    if "understanding" in summary:
        u = summary["understanding"]
        print(f"CHESS UNDERSTANDING: {u['score']}")
        for k, v in u["components"].items():
            print(f"  {k:<15} {v}")
    if "regression" in summary:
        print(f"REGRESSION: {summary['regression']['verdicts']}")
    ov = summary.get("overall") if isinstance(summary.get("overall"),
                                              dict) else None
    if ov:
        pl = ov.get("plies", {})
        if pl:
            print(f"PLIES avg={pl.get('average_plies')} med={pl.get('median_plies')} "
                  f"p90={pl.get('p90')} p95={pl.get('p95')} p99={pl.get('p99')} "
                  f"[{pl.get('shortest')}-{pl.get('longest')}]")
            print(f"PLIES-HIST {pl.get('histogram')}")
        terms = ov.get("terminations", {})
        if terms:
            print("TERMINATIONS " + " ".join(
                f"{k}={v}%" for k, v in sorted(terms.items())))
        dc = ov.get("draw_classes", {})
        if dc:
            print("DRAW-CLASSES " + " ".join(
                f"{k}={v}" for k, v in sorted(dc.items())))
        conv = ov.get("conversion", {})
        if conv:
            print(f"CONVERSION opp={conv.get('opportunities')} "
                  f"ok={conv.get('converted')} failed={conv.get('failed')} "
                  f"false={conv.get('false_signals')} "
                  f"rate={conv.get('conversion_rate')}%")
        wb = ov.get("win_before", {})
        if wb and wb.get("n"):
            print(f"WIN-BEFORE n={wb['n']} <40:{wb['before_40']}% "
                  f"<60:{wb['before_60']}% <80:{wb['before_80']}% "
                  f"<120:{wb['before_120']}%")
        mate = ov.get("mate_delivery", {})
        if mate and mate.get("opportunities"):
            print(f"MATE opp={mate['opportunities']} "
                  f"delivered={mate['delivered']} "
                  f"acc={mate['accuracy']}%")
        dp = MX.decisive_play_score(
            ov.get("decisive_rate", 0), conv.get("conversion_rate", 0),
            ov.get("mate_delivery", {}).get("accuracy", 0),
            ov.get("bad_draw_rate", 0), ov.get("loop_rate", 0))
        print(f"DECISIVE_PLAY: {dp} | BAD_DRAW {ov.get('bad_draw_rate', 0)}% "
              f"| LOOP {ov.get('loop_rate', 0)}% "
              f"| MAX_PLIES {ov.get('max_plies_rate', 0)}%")
        summary.setdefault("decisive_play", dp)
    cats = (summary.get("overall") or {}).get("categories", {})
    if cats:
        print("CATEGORIES " + " ".join(
            f"{k}={v.get('win_rate', 0):.1f}%"
            for k, v in sorted(cats.items()) if v.get("n", 0) >= 5))
    if summary.get("conversion_overall"):
        co = summary["conversion_overall"]
        print(f"CONVERSION-ALL opp={co.get('opportunities')} "
              f"ok={co.get('converted')} failed={co.get('failed')} "
              f"rate={co.get('conversion_rate')}%")
    if summary.get("mate_overall"):
        mo = summary["mate_overall"]
        print(f"MATE-ALL opp={mo.get('opportunities')} "
              f"delivered={mo.get('delivered')} acc={mo.get('accuracy')}%")
    tp = summary.get("throughput", {})
    if tp:
        print(f"GAMES/SEC {tp.get('games_per_sec')} | MOVES/SEC "
              f"{tp.get('moves_per_sec')} | DECISIONS/SEC "
              f"{tp.get('decisions_per_sec')} | "
              f"POS/SEC {tp.get('positions_per_sec')} | "
              f"active={tp.get('active_games')} done={tp.get('completed_games')} "
              f"decisive={tp.get('decisive_rate')}% "
              f"batch {tp.get('batch_size')}")
    print("=" * 64)


# ================= entry points =================

def _ensure_job(operation, cfg_dict, target, seed):
    from engine.checkpoint_manager import JobManager
    jm = JobManager()
    job = jm.create_job(operation, cfg_dict, target=target, seed=seed)
    return jm, jm.get_job(job["job_id"])


def _tier_rows(tier, limit, version="v1"):
    from engine.fasteval import datasets as DS
    rows, _ = DS.load_tier(tier, version)
    return rows[:limit] if limit else rows


def mate_delivery(store, benchmark_id, label_map):
    """label_map: fen -> (mate_in, stm_is_white). Delivered if STM side mates
    within 2*mate_in plies."""
    try:
        rows = store.conn.execute(
            "SELECT start_fen,result,plies FROM game_results "
            "WHERE benchmark_id=?", (benchmark_id,)).fetchall()
    except Exception:
        return {"opportunities": 0, "delivered": 0, "accuracy": 0.0}
    opp = hit = 0
    for r in rows:
        fen = r[0]
        if fen not in label_map:
            continue
        mate_in, stm_white = label_map[fen]
        opp += 1
        winner_white = (r[1] == "1-0")
        if winner_white == stm_white and r[2] <= 2 * int(mate_in) + 6:
            hit += 1
    return {"opportunities": opp, "delivered": hit,
            "accuracy": round(hit / opp * 100, 2) if opp else 0.0}


def hq_verify(suspicious, stockfish_path=None, model_path=None,
              max_items=200, depth=16, time_ms=300, kinds=None,
              model_version="fasteval"):
    """FAST->HQ v2 (§21-§22, §51): deep-verify top suspicious positions.

    Only the top slice (suspicious() already applies the 0.1-1% frac).
    Confirmed errors -> knowledge DB (existing tables only):
      failed conversions / high-conf losses -> hard + model_error,
      loops -> pattern_seen LOOP:* + hard replay,
      teacher-confirmed wins (mate or |cp|>=600 @quality>=0.7) ->
        winning archive (never gold without this proof, §20/§35).
    """
    out = []
    try:
        from engine.knowledge import teachers as KT
    except Exception:
        return out
    items = [s for s in suspicious[:max_items]
             if not kinds or set(s.get("kinds", [])) & set(kinds)]
    for item in items:
        try:
            target = item.get("peak_fen") or item["fen"]
            r = KT.analyse_single(target, depth, time_ms,
                                  stockfish_path, model_path)
            out.append({**item, "hq_move": r.get("move"),
                        "hq_cp": r.get("cp"), "hq_engine": r.get("engine"),
                        "hq_quality": r.get("quality", 0.0),
                        "hq_mate": r.get("mate_in"),
                        "hq_fen": target})
        except Exception:
            continue
    try:
        from engine.knowledge.db import KnowledgeDB
        from engine.knowledge import features as KF
        db = KnowledgeDB()
        for v in out:
            try:
                ph = KF.pos_hash(v["hq_fen"])
                db.insert_position(ph, v["hq_fen"])
                ks = set(v.get("kinds", []))
                if "loop" in ks:
                    db.pattern_seen(f"LOOP:{v.get('bucket', '?')}", False)
                    db.replay_add(ph, "hard", 0.7)
                if "failed_conversion" in ks or "high_conf_loss" in ks \
                        or "value_draw" in ks:
                    db.add_hard(ph, v["hq_fen"], 0.85,
                                {"from": "fast_hq",
                                 "kinds": sorted(ks),
                                 "hq_cp": v.get("hq_cp")})
                    db.record_error(ph, model_version,
                                    pred_move="", best_move=v.get("hq_move"),
                                    cp_loss=abs(float(v.get("hq_cp") or 0)),
                                    conf=1.0 - float(v.get("min_conf", 0)),
                                    tags=["FAST_HQ"] + sorted(ks))
                    db.replay_add(ph, "model_error", 0.9)
                hq_cp = abs(float(v.get("hq_cp") or 0))
                if v.get("hq_mate") is not None or (
                        hq_cp >= 600 and float(v.get("hq_quality", 0))
                        >= 0.7):
                    db.add_winning(ph, v["hq_fen"], v.get("hq_move"),
                                   v.get("hq_cp"), v.get("hq_mate"),
                                   tier="HQ_CONFIRMED", hard=0.8,
                                   win_prob=0.95, source_game="fast_hq",
                                   teacher_quality=float(
                                       v.get("hq_quality", 0)))
            except Exception:
                continue
        db.close()
    except Exception:
        pass
    return out


def _play_tier(engine, baselines, spec_a, spec_b, a_key, b_key, rows,
               games, cfg, store, benchmark_id, tier, seed, progress_cb,
               done=0, job=None, paired=False):
    fens = [(r["fen"], r.get("bucket", "MIDDLEGAME")) for r in rows]
    if not fens:
        fens = startpos_starts()
    cyc = cycle_starts(fens, seed, paired=paired)
    for _ in range(max(0, int(done))):
        try:
            next(cyc)
        except StopIteration:
            break
    games = max(0, games - int(done))
    if games <= 0:
        # tier already complete: reload summary from store
        return _stored_tier_summary(store, f"{benchmark_id}:{tier}")
    pool, tp = run_tournament(
        engine, baselines, spec_a, spec_b, "A", b_key, cyc, games, cfg,
        store, f"{benchmark_id}:{tier}", progress_cb=progress_cb,
        start_game_id=int(done), job=job)
    summary = summarize_side(pool, tp, cfg.batch_size, cfg.parallel_games)
    # category win rates from buckets (A perspective)
    cats = {}
    for cat, v in pool.bucket_a.items():
        n = v["n"]
        cats[cat] = {"win_rate": round(v["wa"] / n * 100, 2) if n else 0.0,
                     "n": n, "wa": v["wa"], "d": v["d"], "wb": v["wb"]}
    summary["categories"] = cats
    summary["conversion"] = conversion_stats(pool)
    if store:
        store.put_result(f"{benchmark_id}:{tier}", tier, summary)
        store.put_categories(f"{benchmark_id}:{tier}", tier,
                             {c: v for c, v in
                              ((k, {"wa": x["wa"], "d": x["d"],
                                    "wb": x["wb"],
                                    "plies": 0, "n": x["n"]})
                               for k, x in pool.bucket_a.items())})
    summary["_pool"] = pool
    summary["_played"] = pool.games_done
    summary["_fresh"] = True
    return summary


def _stored_tier_summary(store, tier_bid):
    """Rebuild tier summary from persisted rows (resume path, no replay)."""
    try:
        r = store.conn.execute(
            "SELECT result_json FROM benchmark_results WHERE benchmark_id=? "
            "AND tier != 'overall' ORDER BY rowid DESC LIMIT 1",
            (tier_bid,)).fetchone()
        # tier bid embeds tier; benchmark_results keyed by (benchmark_id)
        if r and r[0]:
            import json as _j
            return _j.loads(r[0])
    except Exception:
        pass
    return None


def _accuracy_for_tier(engine, rows):
    acc = accuracy_pass(engine, "A", rows)
    mate_rows = [r for r in rows if r.get("mate_in") is not None]
    return acc, {r["fen"]: (r["mate_in"],
                            chess.Board(r["fen"]).turn == chess.WHITE)
                 for r in mate_rows if r.get("best_move")}


def run_fast_eval(model_path, opponent="material", games=100000,
                  tiers=("known", "unknown", "unknown-hard"),
                  batch_size=1024, parallel_games=2048, temperature=0.0,
                  seed=20260914, device=None, archive="summary",
                  max_plies=160, hq_verify_n=200, stockfish_path=None,
                  tier_games=None, version="v1", progress_cb=None,
                  paired=False, tier_games_map=None):
    """Three-tier + overall evaluation. Returns persistent summary dict."""
    from config import MODELS_DIR
    from engine.fasteval import datasets as DS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    opp_kind, opp_path, opp_name = resolve_opponent(opponent, MODELS_DIR)
    engine, baselines, spec_a, spec_b, b_key = build_engine(
        model_path, opp_kind, opp_path, device, seed)
    store = EvalStore()
    cfg_all = {"model": model_path, "opp": opp_name, "games": games,
               "tiers": list(tiers), "temp": temperature, "seed": seed,
               "max_plies": max_plies, "version": version,
               "batch": batch_size, "pg": parallel_games, "paired": paired}
    bid = benchmark_id_for("fasteval", cfg_all)
    jm, job = _ensure_job("fast_benchmark", cfg_all, games, seed)
    hw = hardware_info(device)
    store.create_benchmark({
        "benchmark_id": bid, "kind": "fast-eval", "preset": "",
        "seed": seed, "model_a": spec_a.name, "model_b": spec_b.name,
        "model_a_hash": spec_a.hash, "model_b_hash": spec_b.hash,
        "params_a": spec_a.params, "params_b": spec_b.params,
        "games_target": games, "batch_size": batch_size,
        "parallel_games": parallel_games, "temperature": temperature,
        "max_plies": max_plies, "dataset_version": version,
        "hardware_json": json.dumps(hw), "status": "RUNNING",
        "created_at": time.time(), "finished_at": None, "summary_json": None})
    cfg = PoolConfig(parallel_games=parallel_games, batch_size=batch_size,
                     max_plies=max_plies, temperature=temperature, seed=seed,
                     archive_mode=archive)
    summary = {"benchmark_id": bid,
               "model": os.path.basename(model_path),
               "opponent": spec_b.name, "params": spec_a.params,
               "model_hash": spec_a.hash, "tiers": {}}
    label_maps = {}
    try:
        details = json.loads(job.get("details_json") or "{}")
    except Exception:
        details = {}
    tiers_done = details.get("tiers_done", {})
    for tier in tiers:
        try:
            rows = _tier_rows(tier, None, version)
        except Exception:
            rows = []
        acc, mate_map = _accuracy_for_tier(engine, rows)
        label_maps[tier] = mate_map
        tg = (tier_games_map or {}).get(tier) or tier_games or max(
            100, games // max(1, len(tiers)))
        done = int(tiers_done.get(tier, 0))
        if done > 0:
            print(f"[resume] tier {tier}: {done:,}/{tg:,} already done, "
                  f"continuing...", flush=True)
        st = _play_tier(engine, baselines, spec_a, spec_b, "A", b_key,
                        rows, tg, cfg, store, bid, tier, seed + 1,
                        progress_cb, done=done, job=job)
        if st is None:
            st = {"wins_a": 0, "draws": 0, "wins_b": 0, "win_rate_a": 0.0,
                  "categories": {}, "conversion": {"conversion_rate": 0.0}}
        st.pop("_pool", None)
        tiers_done[tier] = done + int(st.pop("_played", 0))
        st.pop("_fresh", None)
        st["accuracy"] = acc
        st["mate_delivery"] = mate_delivery(store, f"{bid}:{tier}", mate_map)
        summary["tiers"][tier] = st
        jm.update_job_status(job["job_id"], "RUNNING",
                             details={"tiers_done": tiers_done})
    # OVERALL: mixed starts across tiers
    all_rows = []
    for tier in tiers:
        try:
            all_rows += _tier_rows(tier, 2000, version)
        except Exception:
            pass
    overall_done = int(details.get("overall_done", 0))
    if overall_done > 0:
        print(f"[resume] overall: {overall_done:,}/{games:,} already done, "
              f"continuing...", flush=True)
    overall = _play_tier(engine, baselines, spec_a, spec_b, "A", b_key,
                         all_rows, games, cfg, store, bid, "overall", seed,
                         progress_cb, done=overall_done, job=job,
                         paired=paired)
    if overall is None:
        overall = {}
    # Guarantee every key the summary/throughput writers touch exists, even
    # on the resume path where `overall` may come back from stored state
    # without the throughput/category keys. This prevents a KeyError crash
    # on an already-finished benchmark (seen with games_per_sec).
    overall.setdefault("wins_a", 0)
    overall.setdefault("draws", 0)
    overall.setdefault("wins_b", 0)
    overall.setdefault("win_rate_a", 0.0)
    overall.setdefault("loss_rate", 0.0)
    overall.setdefault("draw_rate", 0.0)
    overall.setdefault("elo_a", 0.0)
    overall.setdefault("categories", {})
    overall.setdefault("conversion", {"conversion_rate": 0.0})
    overall.setdefault("games_per_sec", 0.0)
    overall.setdefault("moves_per_sec", 0.0)
    overall.setdefault("decisions_per_sec", 0.0)
    overall.setdefault("positions_per_sec", 0.0)
    overall.setdefault("inference_per_sec", 0.0)
    overall.setdefault("active_games", 0)
    overall.setdefault("completed_games", 0)
    overall.setdefault("decisive_rate", 0.0)
    overall.setdefault("max_plies_rate", 0.0)
    overall.setdefault("batch_size", 0)
    pool_all = overall.pop("_pool", None)
    jm.update_job_status(
        job["job_id"], "RUNNING",
        details={"tiers_done": tiers_done,
                 "overall_done": overall_done + int(
                     overall.pop("_played", 0))})
    overall.pop("_fresh", None)
    summary["overall"] = overall
    tw = {t: summary["tiers"][t]["win_rate_a"] for t in tiers
          if t in summary["tiers"]}
    summary["known"] = tw.get("known", 0)
    summary["unknown"] = tw.get("unknown", 0)
    summary["unknown_hard"] = tw.get("unknown-hard", 0)
    if "known" in tw and "unknown" in tw:
        summary["gap"] = MX.generalization_gap(summary["known"],
                                               summary["unknown"])
    else:
        summary["gap"] = None
    # understanding components (§42)
    acc_all = accuracy_pass(engine, "A",
                            [r for t in tiers
                             for r in _safe_rows(t, version)])
    comp = {
        "recognition": summary["tiers"].get("known", {}).get(
            "accuracy", {}).get("top1", {}).get("acc", 0),
        "generalization": summary["tiers"].get("unknown", {}).get(
            "accuracy", {}).get("top1", {}).get("acc", 0),
        "reasoning": summary["tiers"].get("unknown-hard", {}).get(
            "accuracy", {}).get("top1", {}).get("acc", 0),
        "tactics": overall["categories"].get("TACTICAL", {}).get(
            "win_rate", 0),
        "king_attack": overall["categories"].get("KING_ATTACK", {}).get(
            "win_rate", 0),
        "conversion": overall["conversion"]["conversion_rate"],
        "endgame": overall["categories"].get("ENDGAME", {}).get(
            "win_rate", 0),
        "mate": acc_all.get("mate", {}).get("acc", 0),
        "calibration": max(0.0, 100.0 * (1.0 - acc_all.get("ece", 1.0))),
    }
    summary["understanding"] = MX.understanding_score(comp)
    summary["throughput"] = {k: overall[k] for k in
                             ("games_per_sec", "moves_per_sec",
                              "decisions_per_sec", "positions_per_sec",
                              "active_games", "completed_games",
                              "decisive_rate", "draw_rate", "max_plies_rate",
                              "batch_size")
                             if k in overall}
    summary["throughput"]["parallel_games"] = parallel_games
    # calibration on overall labeled rows
    if acc_all.get("conf_buckets"):
        store.put_calibration(bid, "overall", acc_all.get("ece", 0),
                              acc_all.get("brier", 0),
                              acc_all.get("n", 0),
                              acc_all.get("conf_buckets", []))
    # NOTE: `overall` comes from a resume dict when the job is already
    # complete, and that dict does not necessarily carry the throughput
    # keys. The previous direct indexing raised KeyError('games_per_sec')
    # and crashed the whole command on an already-finished benchmark.
    store.put_throughput(bid, {"batch_size": batch_size,
                               "parallel_games": parallel_games,
                               "games_per_sec": overall.get("games_per_sec",
                                                            0.0),
                               "moves_per_sec": overall.get("moves_per_sec",
                                                            0.0),
                               "positions_per_sec":
                               overall.get("positions_per_sec", 0.0),
                               "inference_per_sec":
                               overall.get("inference_per_sec", 0.0),
                               "vram_gb": engine.vram_info().get("used_gb"),
                               "cpu_pct": 0.0, "gpu_pct": 0.0})
    # FAST -> HQ suspicious mining (§26)
    susp = pool_all.suspicious() if pool_all is not None else []
    summary["suspicious"] = len(susp)
    if hq_verify_n > 0 and susp:
        verified = hq_verify(susp, stockfish_path, model_path,
                             hq_verify_n)
        summary["hq_verified"] = len(verified)
    store.put_result(bid, "overall", overall)
    store.create_benchmark({**_bm_row(bid, store), "status": "COMPLETE",
                            "games_done": games, "finished_at": time.time(),
                            "summary_json": json.dumps(summary,
                                                       ensure_ascii=False)})
    jm.update_job_status(job["job_id"], "COMPLETE", completed=games)
    print_dashboard(f"MODEL: {summary['model']} PARAMS: {spec_a.params}",
                    summary)
    return summary


def _safe_rows(tier, version):
    try:
        return _tier_rows(tier, 2000, version)
    except Exception:
        return []


def _bm_row(bid, store):
    r = store.conn.execute("SELECT * FROM benchmarks WHERE benchmark_id=?",
                           (bid,)).fetchone()
    return dict(r) if r else {"benchmark_id": bid}


def run_benchmark_fast(model_path, opponent="material", games=100000,
                       batch=1024, parallel_games=0, auto=False, seed=0,
                       device=None, max_plies=120, progress_cb=None,
                       paired=False, mode="games"):
    """Throughput benchmark with optional auto-tuning (§33)."""
    from config import MODELS_DIR
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    opp_kind, opp_path, opp_name = resolve_opponent(opponent, MODELS_DIR)
    engine, baselines, spec_a, spec_b, b_key = build_engine(
        model_path, opp_kind, opp_path, device, seed)
    store = EvalStore()
    tune = {}
    if auto or not batch:
        batch, table = engine.autotune_batch()
        tune["batch_table"] = table
    if auto or not parallel_games:
        best_pg, pg_table = autotune_parallel(
            engine, "A", baselines, spec_a, spec_b, b_key,
            lambda: cycle_starts(startpos_starts(), seed),
            games_each=1500, batch_size=batch, seed=seed)
        tune["pg_table"] = pg_table
        parallel_games = best_pg
    cfg_all = {"model": model_path, "opp": opp_name, "games": games,
               "batch": batch, "pg": parallel_games, "seed": seed,
               "auto": auto, "max_plies": max_plies, "paired": paired,
               "mode": mode}
    bid = benchmark_id_for("benchfast", cfg_all)
    jm, job = _ensure_job("fast_throughput", cfg_all, games, seed)
    done0 = min(games, int(job.get("completed") or 0))
    if done0 >= games:
        stored = store.get_summary(bid)
        print(f"[resume] benchmark {bid} already COMPLETE "
              f"({games:,} games). Reusing stored results.", flush=True)
        if stored:
            print(f"[benchmark-fast] games/sec={stored.get('games_per_sec')} "
                  f"moves/sec={stored.get('moves_per_sec')} "
                  f"positions/sec={stored.get('positions_per_sec')}")
            return stored
    if done0 > 0:
        print(f"[resume] benchmark-fast: {done0:,}/{games:,} already done, "
              f"continuing...", flush=True)
    cfg = PoolConfig(parallel_games=parallel_games, batch_size=batch,
                     max_plies=max_plies, seed=seed, archive_mode="none")
    store.create_benchmark({
        "benchmark_id": bid, "kind": "benchmark-fast", "preset": "",
        "seed": seed, "model_a": spec_a.name, "model_b": spec_b.name,
        "model_a_hash": spec_a.hash, "model_b_hash": spec_b.hash,
        "params_a": spec_a.params, "params_b": spec_b.params,
        "games_target": games, "batch_size": batch,
        "parallel_games": parallel_games, "temperature": 0.0,
        "max_plies": max_plies, "dataset_version": "",
        "hardware_json": json.dumps(hardware_info(device)),
        "status": "RUNNING", "created_at": time.time(),
        "finished_at": None, "summary_json": None})
    cyc = cycle_starts(startpos_starts(), seed, paired=paired)
    for _ in range(done0):
        try:
            next(cyc)
        except StopIteration:
            break
    pool, tp = run_tournament(
        engine, baselines, spec_a, spec_b, "A", b_key, cyc,
        max(0, games - done0), cfg, store, bid,
        progress_cb=progress_cb, start_game_id=done0, job=job)
    summary = summarize_side(pool, tp, batch, parallel_games)
    summary.update({"benchmark_id": bid,
                    "model": os.path.basename(model_path),
                    "opponent": spec_b.name, "avg_game_plies":
                    summary.pop("avg_plies"), "tune": tune,
                    "vram": engine.vram_info()})
    store.put_result(bid, "overall", summary)
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=0.1)
    except Exception:
        cpu = 0.0
    store.put_throughput(bid, {"batch_size": batch,
                               "parallel_games": parallel_games,
                               **summary, "cpu_pct": cpu, "gpu_pct": 0.0})
    store.update_benchmark(bid, status="COMPLETE", games_done=games,
                           finished_at=time.time(),
                           summary_json=json.dumps(summary))
    jm.update_job_status(job["job_id"], "COMPLETE", completed=games)
    print(f"[benchmark-fast] games={games} games/sec={summary['games_per_sec']} "
          f"moves/sec={summary['moves_per_sec']} "
          f"positions/sec={summary['positions_per_sec']} "
          f"batch={batch} parallel={parallel_games} "
          f"avg_game={summary['avg_game_plies']} plies "
          f"vram={engine.vram_info()}")
    return summary


def run_decisive_eval(model_path, opponent="material", games=5000,
                      tiers=("conversion", "short"),
                      batch_size=1024, parallel_games=2048, temperature=0.0,
                      seed=20260914, device=None, archive="summary",
                      max_plies=160, stockfish_path=None, version="v1",
                      progress_cb=None, paired=False, hq_verify_n=100,
                      model_version="fasteval"):
    """Diagnostic conversion/short-game benchmark (§8-§10).

    Starts are already-nearly-won. Measures conversion rate, moves to
    conversion/mate, failed conversions, draws from winning positions.
    Explicitly NOT an Elo benchmark (flagged diagnostic in storage).
    """
    from config import MODELS_DIR
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    opp_kind, opp_path, opp_name = resolve_opponent(opponent, MODELS_DIR)
    engine, baselines, spec_a, spec_b, b_key = build_engine(
        model_path, opp_kind, opp_path, device, seed)
    store = EvalStore()
    cfg_all = {"model": model_path, "opp": opp_name, "games": games,
               "tiers": list(tiers), "temp": temperature, "seed": seed,
               "max_plies": max_plies, "version": version,
               "batch": batch_size, "pg": parallel_games, "paired": paired,
               "diagnostic": True}
    bid = benchmark_id_for("decisive", cfg_all)
    jm, job = _ensure_job("fast_decisive", cfg_all, games, seed)
    cfg = PoolConfig(parallel_games=parallel_games, batch_size=batch_size,
                     max_plies=max_plies, temperature=temperature, seed=seed,
                     archive_mode=archive)
    store.create_benchmark({
        "benchmark_id": bid, "kind": "fast-decisive-eval", "preset": "",
        "seed": seed, "model_a": spec_a.name, "model_b": spec_b.name,
        "model_a_hash": spec_a.hash, "model_b_hash": spec_b.hash,
        "params_a": spec_a.params, "params_b": spec_b.params,
        "games_target": games, "batch_size": batch_size,
        "parallel_games": parallel_games, "temperature": temperature,
        "max_plies": max_plies, "dataset_version": version,
        "hardware_json": json.dumps(hardware_info(device)),
        "status": "RUNNING", "created_at": time.time(),
        "finished_at": None, "summary_json": None})
    try:
        details = json.loads(job.get("details_json") or "{}")
    except Exception:
        details = {}
    tiers_done = details.get("tiers_done", {})
    summary = {"benchmark_id": bid, "diagnostic": True,
               "model": os.path.basename(model_path),
               "opponent": spec_b.name, "params": spec_a.params,
               "model_hash": spec_a.hash, "tiers": {}}
    pools = []
    for tier in tiers:
        try:
            rows = _tier_rows(tier, None, version)
        except Exception:
            rows = []
        tg = max(100, games // max(1, len(tiers)))
        done = int(tiers_done.get(tier, 0))
        if done > 0:
            print(f"[resume] decisive tier {tier}: {done:,}/{tg:,} done...",
                  flush=True)
        st = _play_tier(engine, baselines, spec_a, spec_b, "A", b_key,
                        rows, tg, cfg, store, bid, tier, seed + 1,
                        progress_cb, done=done, job=job, paired=paired)
        if st is None:
            st = {"wins_a": 0, "draws": 0, "wins_b": 0, "win_rate_a": 0.0,
                  "categories": {}, "conversion": {"conversion_rate": 0.0}}
        pool = st.pop("_pool", None)
        if pool is not None:
            pools.append(pool)
        tiers_done[tier] = done + int(st.pop("_played", 0))
        st.pop("_fresh", None)
        acc, mate_map = _accuracy_for_tier(engine, rows)
        st["accuracy"] = acc
        st["mate_delivery"] = mate_delivery(store, f"{bid}:{tier}", mate_map)
        summary["tiers"][tier] = st
        jm.update_job_status(job["job_id"], "RUNNING",
                             details={"tiers_done": tiers_done})
    # aggregate diagnostic (never Elo-ranked)
    tot_opp = sum(t.get("conversion", {}).get("opportunities", 0)
                  for t in summary["tiers"].values())
    tot_ok = sum(t.get("conversion", {}).get("converted", 0)
                 for t in summary["tiers"].values())
    tot_fail = sum(t.get("conversion", {}).get("failed", 0)
                   for t in summary["tiers"].values())
    summary["conversion_overall"] = {
        "opportunities": tot_opp, "converted": tot_ok, "failed": tot_fail,
        "conversion_rate": round(tot_ok / tot_opp * 100, 2) if tot_opp else 0.0}
    tot_mo = sum(t.get("mate_delivery", {}).get("opportunities", 0)
                 for t in summary["tiers"].values())
    tot_md = sum(t.get("mate_delivery", {}).get("delivered", 0)
                 for t in summary["tiers"].values())
    summary["mate_overall"] = {"opportunities": tot_mo, "delivered": tot_md,
                               "accuracy": round(tot_md / tot_mo * 100, 2)
                               if tot_mo else 0.0}
    store.put_result(bid, "overall", summary["tiers"].get(
        tiers[0], {}) if tiers else {})
    # FAST -> HQ on decisive suspicious positions (§51 loop)
    susp = []
    for p in pools:
        try:
            susp.extend(p.suspicious())
        except Exception:
            pass
    summary["suspicious"] = len(susp)
    if hq_verify_n > 0 and susp:
        verified = hq_verify(susp, stockfish_path, model_path,
                             hq_verify_n, model_version=model_version)
        summary["hq_verified"] = len(verified)
    store.create_benchmark({**_bm_row(bid, store), "status": "COMPLETE",
                            "games_done": games, "finished_at": time.time(),
                            "summary_json": json.dumps(summary,
                                                       ensure_ascii=False)})
    jm.update_job_status(job["job_id"], "COMPLETE", completed=games)
    print_dashboard(f"DECISIVE-DIAG (not Elo): {summary['model']}", summary)
    return summary


def throughput_breakdown(model_path, batch=1024, device=None, seed=0,
                         iters=5):
    """Component benchmark (§46): NN inference vs movegen/features/masks vs
    full simulation, measured separately. Returns dict (also printed)."""
    import numpy as np
    import time
    import random
    from model.features import board_to_features
    from engine.fasteval import masks as M
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    engine = BatchInferenceEngine(device=device)
    engine.add_model("A", model_path)
    rng = random.Random(seed)
    boards = []
    b = chess.Board()
    while len(boards) < batch:
        b = chess.Board()
        for _ in range(rng.randint(10, 80)):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over():
                break
            b.push(rng.choice(legal))
        if not b.is_game_over() and list(b.legal_moves):
            boards.append(b)
    out = {"batch": batch, "device": device}
    # 1) pure NN inference
    feats = np.stack([board_to_features(x) for x in boards])
    engine.infer(feats, "A")
    t0 = time.perf_counter()
    for _ in range(iters):
        engine.infer(feats, "A")
    dt = (time.perf_counter() - t0) / iters
    out["nn_positions_per_sec"] = round(batch / max(dt, 1e-9), 1)
    out["nn_latency_s"] = round(dt, 4)
    # 2) movegen + features (CPU state update path)
    t0 = time.perf_counter()
    for _ in range(iters):
        fl = [list(x.legal_moves) for x in boards]
        fs = np.stack([board_to_features(x) for x in boards])
    dt = (time.perf_counter() - t0) / iters
    out["sim_positions_per_sec"] = round(batch / max(dt, 1e-9), 1)
    # 3) legal masks + gathered selection
    t0 = time.perf_counter()
    for _ in range(iters):
        lf = [[m.from_square * 64 + m.to_square for m in lm] for lm in fl]
        M.build_masks(fl)
        M.legal_softmax_conf(
            np.random.RandomState(0).randn(len(fl), 4096).astype(np.float32),
            lf)
    dt = (time.perf_counter() - t0) / iters
    out["mask_positions_per_sec"] = round(batch / max(dt, 1e-9), 1)
    out["vram"] = engine.vram_info()
    print(f"[throughput] batch={batch} device={device} "
          f"NN={out['nn_positions_per_sec']:,.0f} pos/s | "
          f"sim-state={out['sim_positions_per_sec']:,.0f} pos/s | "
          f"mask={out['mask_positions_per_sec']:,.0f} pos/s")
    return out


def run_train_eval(model_path, opponent="material", games=100000,
                   baseline_benchmark=None, gate_threshold=0.0,
                   gate_weights=None, **kw):
    """Train acceptance: run eval, compare vs previous, gate promotion (§32)."""
    summary = run_fast_eval(model_path, opponent=opponent, games=games,
                            **kw)
    store = EvalStore()
    prev = None
    if baseline_benchmark:
        prev = store.get_summary(baseline_benchmark)
    else:
        rows = store.conn.execute(
            "SELECT benchmark_id, summary_json FROM benchmarks WHERE kind="
            "'fast-eval' AND status='COMPLETE' AND "
            "model_a_hash != ? ORDER BY finished_at DESC LIMIT 5",
            (summary["model_hash"],)).fetchall()
        for r in rows:
            try:
                prev = json.loads(r[1])
                break
            except Exception:
                continue
    if prev:
        old = {"overall": prev.get("overall", {}).get("win_rate_a", 0),
               "known": prev.get("known", 0), "unknown": prev.get("unknown", 0),
               "unknown_hard": prev.get("unknown_hard", 0)}
        new = {"overall": summary["overall"]["win_rate_a"],
               "known": summary["known"], "unknown": summary["unknown"],
               "unknown_hard": summary["unknown_hard"]}
        reg = MX.classify_regression(old, new)
        summary["regression"] = reg
        store.add_regression(summary["benchmark_id"],
                             prev.get("benchmark_id", ""), reg["verdicts"],
                             reg["delta"])
    new_score = MX.acceptance_score(
        {"overall": summary["overall"]["win_rate_a"],
         "known": summary["known"], "unknown": summary["unknown"],
         "unknown_hard": summary["unknown_hard"]}, gate_weights)
    summary["acceptance_score"] = new_score
    # v2 gate (§50): conversion + mate must not drop; all key metrics up
    new_full = {"overall": summary["overall"]["win_rate_a"],
                "known": summary["known"], "unknown": summary["unknown"],
                "unknown-hard": summary["unknown_hard"],
                "conversion": summary["overall"].get(
                    "conversion", {}).get("conversion_rate", 0.0),
                "mate": summary["overall"].get("mate_delivery", {}).get(
                    "accuracy", 0.0)}
    if prev:
        old_full = {"overall": prev.get("overall", {}).get("win_rate_a", 0),
                    "known": prev.get("known", 0),
                    "unknown": prev.get("unknown", 0),
                    "unknown-hard": prev.get("unknown_hard", 0),
                    "conversion": prev.get("overall", {}).get(
                        "conversion", {}).get("conversion_rate", 0.0),
                    "mate": prev.get("overall", {}).get(
                        "mate_delivery", {}).get("accuracy", 0.0)}
        gate_ok, gate_fails = MX.promotion_gate(new_full, old_full)
    else:
        gate_ok, gate_fails = True, []
    summary["gate_v2"] = {"pass": bool(gate_ok), "failures": gate_fails,
                          "new": new_full}
    summary["promote"] = bool(new_score >= gate_threshold and gate_ok)
    store.update_benchmark(summary["benchmark_id"],
                           summary_json=json.dumps(summary))
    print_dashboard(f"TRAIN-EVAL: {summary['model']} "
                    f"score={new_score} gate_v2={summary['gate_v2']} "
                    f"promote={summary['promote']}",
                    summary)
    return summary

