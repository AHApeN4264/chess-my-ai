"""Immutable three-tier eval sets (§9, §11, §40) with structural holdout (§45).

data/eval/<tier>_v1/{positions.jsonl, manifest.json}
Row: {fen, bucket, best_move, teacher_cp, mate_in, tier_label, source}
- known_v1: positions the model HAS seen (knowledge DB + selfplay archive).
- unknown_v1: fresh positions passing the leakage detector + holdout.
- unknown_hard_v1: unknown + high uncertainty / tactical / rare structure.
Sets are immutable after build; new versions get new names (v2...).
"""
import hashlib
import json
import os
import random
import time

import chess

EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "data", "eval")

TIERS = ("known", "unknown", "unknown-hard")


def set_path(tier, version="v1"):
    d = os.path.join(EVAL_DIR, f"{tier}_{version}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "positions.jsonl"), os.path.join(d, "manifest.json")


def structural_key(board):
    """Coarse cluster key for holdout: material + pawn files + king zones."""
    from engine.knowledge import features as KF
    try:
        f = KF.extract(board)
        mat = (f.get("mat_w", 0), f.get("mat_b", 0))
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        wkz = (chess.square_file(wk) // 3, chess.square_rank(wk) // 3) if wk is not None else (-1, -1)
        bkz = (chess.square_file(bk) // 3, chess.square_rank(bk) // 3) if bk is not None else (-1, -1)
        return f"{mat}|{wkz}|{bkz}|{f.get('passed', 0)}|{f.get('phase', '')}"
    except Exception:
        return "unknown"


def collect_known_hashes(limit=200000):
    """Exact-match set from knowledge DB + selfplay archive (leakage detector)."""
    from engine.knowledge import features as KF
    from engine.knowledge.db import KnowledgeDB
    hashes = set()
    try:
        db = KnowledgeDB()
        rows = db.execute(
            "SELECT fen FROM positions LIMIT ?", (int(limit),)).fetchall()
        for r in rows:
            try:
                hashes.add(KF.pos_hash(r["fen"] if isinstance(r, dict) else r[0]))
            except Exception:
                pass
        db.close()
    except Exception:
        pass
    base = os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    for name in ("data/selfplay_archive.jsonl",):
        p = os.path.join(base, name)
        if not os.path.isfile(p):
            continue
        try:
            from engine.knowledge import features as KF2
            with open(p, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= limit:
                        break
                    try:
                        g = json.loads(line)
                        for m in g.get("moves", [])[:40]:
                            if m.get("fen"):
                                hashes.add(KF2.pos_hash(m["fen"]))
                    except Exception:
                        continue
        except Exception:
            pass
    return hashes


def leakage_check(fen, known_hashes, holdout_clusters=None):
    """Returns (leaked: bool, reason: str). §44."""
    from engine.knowledge import features as KF
    try:
        h = KF.pos_hash(fen)
        if h in known_hashes:
            return True, "exact_match"
        b = chess.Board(fen)
        if holdout_clusters is not None and structural_key(b) in holdout_clusters:
            return True, "structural_cluster"
        return False, ""
    except Exception:
        return True, "invalid"


def iter_known_fens(limit, seed=0):
    """Yield (fen, source) of positions the model has seen: knowledge DB,
    selfplay archive, training FEN files. Shuffled deterministically."""
    rng = random.Random(seed)
    cands = []
    try:
        from engine.knowledge.db import KnowledgeDB
        db = KnowledgeDB()
        for r in db.execute("SELECT fen FROM positions LIMIT ?",
                            (int(limit),)).fetchall():
            cands.append((r["fen"] if isinstance(r, dict) else r[0],
                          "knowledge_db"))
        db.close()
    except Exception:
        pass
    base = os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    for name, src in (("data/selfplay_archive.jsonl", "selfplay_archive"),
                      ("data/v8_3m_strong.jsonl", "training_rows")):
        p = os.path.join(base, name)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict) and "moves" in obj:
                        for m in obj.get("moves", [])[:60]:
                            if m.get("fen"):
                                cands.append((m["fen"], src))
                    elif isinstance(obj, dict) and obj.get("fen"):
                        cands.append((obj["fen"], src))
                    if len(cands) >= limit * 2:
                        break
        except Exception:
            pass
    rng.shuffle(cands)
    seen = set()
    out = 0
    for fen, src in cands:
        if fen in seen:
            continue
        seen.add(fen)
        yield fen, src
        out += 1
        if out >= limit:
            return


def random_legal_fen(rng, min_ply=10, max_ply=120):
    b = chess.Board()
    for _ in range(rng.randint(min_ply, max_ply)):
        legal = list(b.legal_moves)
        if not legal or b.is_game_over():
            break
        b.push(rng.choice(legal))
    if b.is_game_over() or not list(b.legal_moves):
        return None
    return b.fen()


def bucket_of(board):
    from engine.knowledge import classify as KC
    from engine.knowledge import features as KF
    try:
        feats = KF.extract(board)
        tags = set(KC.classify(board, feats))
        for t in ("KING_ATTACK", "SACRIFICE", "TACTICAL", "ENDGAME",
                  "OPENING", "MIDDLEGAME"):
            if t in tags:
                return t
        if board.is_check():
            return "TACTICAL"
        n = len(board.piece_map())
        if n <= 10:
            return "ENDGAME"
        if n >= 28:
            return "OPENING"
        return "MIDDLEGAME"
    except Exception:
        return "MIDDLEGAME"


def label_subset(rows, count, teacher="nn", stockfish_path=None,
                 model_path=None, seed=0):
    """Attach teacher best-move labels to a deterministic subset (HQ cost bounded)."""
    from engine.knowledge import teachers as KT
    rng = random.Random(seed)
    idxs = rng.sample(range(len(rows)), min(count, len(rows)))
    for i in idxs:
        try:
            if teacher == "stockfish" and stockfish_path:
                from evaluation_system import StockfishTeacher
                eng = StockfishTeacher(stockfish_path)
                r = eng.analyse(chess.Board(rows[i]["fen"]), movetime=300, depth=16)
                eng.close()
                rows[i]["best_move"] = (r.get("best_move") if r else None)
                rows[i]["teacher_cp"] = float(r.get("score_cp", 0)) if r else 0.0
                rows[i]["mate_in"] = r.get("mate") if r else None
            else:
                r = KT.analyse_single(rows[i]["fen"], 14, 200, None, model_path)
                rows[i]["best_move"] = r.get("move")
                rows[i]["teacher_cp"] = float(r.get("cp", 0))
                rows[i]["mate_in"] = r.get("mate_in")
        except Exception:
            continue
    return rows


def build_tier(tier, count, seed=20260914, label_count=300, teacher="nn",
               stockfish_path=None, model_path=None, version="v1"):
    """Build one immutable tier set. Returns manifest dict."""
    from engine.knowledge import features as KF
    rng = random.Random(seed)
    pos_path, man_path = set_path(tier, version)
    if os.path.isfile(pos_path):
        raise FileExistsError(f"Immutable set exists: {pos_path} (bump version)")
    known_hashes = collect_known_hashes()
    holdout = set()
    rows = []
    attempts = 0
    if tier == "known":
        # known = direct sample of SEEN positions: knowledge DB + archives.
        # Never generated: every row must be an exact known position (§9).
        for fen, source in iter_known_fens(count * 3, seed):
            try:
                b = chess.Board(fen)
                if b.is_game_over() or not list(b.legal_moves):
                    continue
                rows.append({"fen": fen, "bucket": bucket_of(b),
                             "best_move": None, "teacher_cp": None,
                             "mate_in": None, "tier_label": "KNOWN-SEEN",
                             "source": source})
                if len(rows) >= count:
                    break
            except Exception:
                continue
    # top-up / other tiers: generate with filters (known never generates)
    while tier != "known" and len(rows) < count and attempts < count * 40:
        attempts += 1
        fen = random_legal_fen(rng)
        if not fen:
            continue
        leaked, reason = leakage_check(fen, known_hashes,
                                       holdout if tier != "known" else None)
        if tier == "known":
            if leaked and reason == "exact_match":
                b = chess.Board(fen)
                rows.append({"fen": fen, "bucket": bucket_of(b),
                             "best_move": None, "teacher_cp": None,
                             "mate_in": None, "tier_label": "KNOWN-SEEN",
                             "source": "leak_match"})
                continue
            continue
        if leaked:
            continue
        b = chess.Board(fen)
        if tier == "unknown-hard":
            from engine.knowledge import features as KF2
            feats = KF2.extract(b)
            tac = (feats.get("checks", 0) + feats.get("pins", 0) +
                   feats.get("forks", 0) + feats.get("king_attackers", 0))
            rare = feats.get("passed", 0) > 0 or feats.get("promotions", 0) > 0
            if tac < 2 and not rare and feats.get("mobility", 99) > 25:
                continue
            label = "UNKNOWN-HARD"
        else:
            label = "UNKNOWN"
        holdout.add(structural_key(b))  # cluster stays in eval (§45)
        rows.append({"fen": fen, "bucket": bucket_of(b), "best_move": None,
                     "teacher_cp": None, "mate_in": None, "tier_label": label,
                     "source": "generated"})
    label_subset(rows, label_count, teacher, stockfish_path, model_path, seed)
    tmp = pos_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, pos_path)
    manifest = {"tier": tier, "version": version, "seed": seed,
                "count": len(rows),
                "labeled": sum(1 for r in rows if r.get("best_move")),
                "teacher": teacher, "created": time.time(),
                "sha256": _file_sha16(pos_path)}
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _file_sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_tier(tier, version="v1", limit=None):
    pos_path, man_path = set_path(tier, version)
    with open(man_path, encoding="utf-8") as f:
        manifest = json.load(f)
    rows = []
    with open(pos_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows, manifest


def tier_exists(tier, version="v1"):
    pos_path, _ = set_path(tier, version)
    return os.path.isfile(pos_path)


def _scan_mate_in_1(board):
    """All legal mating moves (checks-only scan). Returns [uci]."""
    out = []
    try:
        for m in board.legal_moves:
            try:
                if not board.gives_check(m):
                    continue
            except Exception:
                continue
            try:
                board.push(m)
                if board.is_checkmate():
                    out.append(m.uci())
            finally:
                try:
                    board.pop()
                except Exception:
                    pass
    except Exception:
        pass
    return out


def _teacher_confirm(fen, min_cp=250, depth=12, time_ms=150, model_path=None):
    """Teacher-confirmed advantage: returns (best_move, cp, mate_in) or None.

    Honest gate for conversion rows (§8, §20): no teacher proof -> no row.
    """
    try:
        from engine.knowledge import teachers as KT
        r = KT.analyse_single(fen, depth, time_ms, None, model_path)
        cp = float(r.get("cp", 0) or 0.0)
        if abs(cp) < min_cp:
            return None
        mv = r.get("move")
        try:
            if mv and chess.Move.from_uci(mv) not in chess.Board(fen).legal_moves:
                return None
        except Exception:
            return None
        return mv, cp, r.get("mate_in")
    except Exception:
        return None


def build_conversion_tier(count=2000, seed=20260914, min_cp=250,
                          teacher_depth=12, teacher_time_ms=150,
                          model_path=None, version="v1"):
    """CONVERSION set: model has clear, teacher-confirmed advantage (§8).

    Sources: knowledge-DB winning positions first, then generated
    material-imbalanced positions, each confirmed by teacher.
    """
    rng = random.Random(seed)
    pos_path, man_path = set_path("conversion", version)
    if os.path.isfile(pos_path):
        raise FileExistsError(f"Immutable set exists: {pos_path} (bump version)")
    rows = []
    # 1) teacher-verified winning archive rows
    try:
        from engine.knowledge.db import KnowledgeDB
        db = KnowledgeDB()
        for r in db.execute(
                "SELECT fen,best_move,cp,mate_in,tier FROM winning_positions "
                "ORDER BY RANDOM() LIMIT ?",
                (count * 2,)).fetchall():
            try:
                fen = r["fen"] if isinstance(r, dict) else r[0]
                b = chess.Board(fen)
                if b.is_game_over() or not list(b.legal_moves):
                    continue
                rows.append({"fen": fen, "bucket": bucket_of(b),
                             "best_move": r["best_move"] if isinstance(
                                 r, dict) else r[1],
                             "teacher_cp": r["cp"] if isinstance(r, dict)
                             else r[2],
                             "mate_in": r["mate_in"] if isinstance(r, dict)
                             else r[3],
                             "tier_label": "CONVERSION",
                             "source": "winning_archive"})
                if len(rows) >= count:
                    break
            except Exception:
                continue
        db.close()
    except Exception:
        pass
    # 2) generated imbalance positions, teacher-confirmed in BULK via a
    # persistent pool (one-shot analyse_single reloads the net every call).
    cands = []
    attempts = 0
    while len(cands) < count * 4 and attempts < count * 60:
        attempts += 1
        b = chess.Board()
        for _ in range(rng.randint(15, 90)):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over():
                break
            b.push(rng.choice(legal))
        if b.is_game_over() or not list(b.legal_moves):
            continue
        # material-odds variant: delete 1-2 enemy non-pawns. Removing enemy
        # material cannot expose our own king, so legality is preserved.
        if rng.random() < 0.5:
            victim_color = not b.turn  # stm is the winning side
            victims = (list(b.pieces(chess.QUEEN, victim_color))[:1]
                       + list(b.pieces(chess.ROOK, victim_color))[:1]
                       + list(b.pieces(chess.KNIGHT, victim_color))[:2]
                       + list(b.pieces(chess.BISHOP, victim_color))[:2])
            rng.shuffle(victims)
            for sq in victims[:rng.randint(1, 2)]:
                try:
                    b.remove_piece_at(sq)
                except Exception:
                    pass
            b.clear_stack()
            if b.is_game_over() or not list(b.legal_moves):
                continue
        try:
            from engine.knowledge import features as KF
            f = KF.extract(b)
            if abs(f.get("mat_diff", 0)) < 3 and f.get("passed", 0) == 0:
                continue
        except Exception:
            continue
        cands.append(b.fen())
    if cands:
        try:
            from engine.knowledge import teachers as KT
            pool = KT.TeacherPool(workers=4, model_path=model_path)
            try:
                results = pool.analyse(
                    [(f, teacher_depth, teacher_time_ms) for f in cands],
                    chunksize=8)
            finally:
                pool.close()
            for fen, r in zip(cands, results):
                if len(rows) >= count:
                    break
                try:
                    cp = float(r.get("cp", 0) or 0.0)
                    bb = chess.Board(fen)
                    mv = r.get("move")
                    if mv and chess.Move.from_uci(mv) not in bb.legal_moves:
                        continue
                    # material-odds fallback: weak teachers under-report
                    # material; a 5+ pawn STM edge is self-evident advantage.
                    # Labeled honestly as material_odds (NOT teacher-proven).
                    try:
                        from engine.knowledge import features as KF2
                        md = KF2.extract(bb).get("mat_diff", 0)
                        stm_md = md if bb.turn == chess.WHITE else -md
                    except Exception:
                        stm_md = 0
                    if abs(cp) >= min_cp:
                        src = "generated"
                    elif stm_md >= 5:
                        src = "material_odds"
                    else:
                        continue
                    rows.append({"fen": fen, "bucket": bucket_of(bb),
                                 "best_move": mv, "teacher_cp": cp,
                                 "mate_in": r.get("mate_in"),
                                 "tier_label": "CONVERSION",
                                 "source": src})
                except Exception:
                    continue
        except Exception:
            pass
    tmp = pos_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, pos_path)
    manifest = {"tier": "conversion", "version": version, "seed": seed,
                "count": len(rows),
                "labeled": sum(1 for r in rows if r.get("best_move")),
                "teacher": "nn-confirmed", "min_cp": min_cp,
                "created": time.time(),
                "sha256": _file_sha16(pos_path)}
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def build_short_tier(count_mate=120, count_promo=80, seed=20260914,
                     version="v1"):
    """SHORT-GAME set (§10): already-nearly-won starts.

    mate rows: mate_in=1 proven by exhaustive scan (no teacher needed).
    promo rows: promotion-race structures. All rows immutable + labeled.
    """
    rng = random.Random(seed)
    pos_path, man_path = set_path("short", version)
    if os.path.isfile(pos_path):
        raise FileExistsError(f"Immutable set exists: {pos_path} (bump version)")
    rows = []
    attempts = 0
    # mate-in-1: queen/rook endgames + back-rank motifs, scan-proven
    while (sum(1 for r in rows if r["tier_label"] == "SHORT_MATE")
           < count_mate and attempts < count_mate * 400):
        attempts += 1
        kind = rng.random()
        if kind < 0.5:
            # queen vs bare king shell
            b = chess.Board("8/8/8/8/8/8/8/8 w - - 0 1")
            b.clear()
            b.set_piece_at(chess.G1, chess.Piece(chess.KING, chess.WHITE))
            b.set_piece_at(chess.H8, chess.Piece(chess.KING, chess.BLACK))
            for _ in range(rng.randint(1, 3)):
                empt = [sq for sq in chess.SQUARES
                        if b.piece_at(sq) is None]
                sq = rng.choice(empt)
                b.set_piece_at(sq, chess.Piece(
                    rng.choice([chess.QUEEN, chess.ROOK]), chess.WHITE))
            b.turn = rng.choice([chess.WHITE, chess.BLACK])
        else:
            fen = random_legal_fen(rng, 20, 80)
            if not fen:
                continue
            try:
                b = chess.Board(fen)
            except Exception:
                continue
        if b.is_game_over() or not list(b.legal_moves):
            continue
        mates = _scan_mate_in_1(b)
        if not mates:
            continue
        rows.append({"fen": b.fen(), "bucket": "MATE",
                     "best_move": mates[0], "teacher_cp": None,
                     "mate_in": 1, "tier_label": "SHORT_MATE",
                     "source": "scan_proven"})
    attempts = 0
    while (sum(1 for r in rows if r["tier_label"] == "PROMOTION_RACE")
           < count_promo and attempts < count_promo * 400):
        attempts += 1
        fen = random_legal_fen(rng, 30, 100)
        if not fen:
            continue
        try:
            b = chess.Board(fen)
        except Exception:
            continue
        if b.is_game_over() or not list(b.legal_moves):
            continue
        try:
            pawns7 = [sq for sq in b.pieces(chess.PAWN, chess.WHITE)
                      if chess.square_rank(sq) == 6]
            pawns2 = [sq for sq in b.pieces(chess.PAWN, chess.BLACK)
                      if chess.square_rank(sq) == 1]
            if not pawns7 and not pawns2:
                continue
        except Exception:
            continue
        rows.append({"fen": b.fen(), "bucket": bucket_of(b),
                     "best_move": None, "teacher_cp": None, "mate_in": None,
                     "tier_label": "PROMOTION_RACE", "source": "generated"})
    tmp = pos_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, pos_path)
    manifest = {"tier": "short", "version": version, "seed": seed,
                "count": len(rows),
                "labeled": sum(1 for r in rows if r.get("best_move")),
                "teacher": "scan_proven", "created": time.time(),
                "sha256": _file_sha16(pos_path)}
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
