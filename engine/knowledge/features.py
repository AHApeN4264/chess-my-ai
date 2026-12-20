"""Cheap board feature extraction: fingerprint, embedding, tactical detectors.

Budget: no engine calls, bounded python-chess use. Target >>10k pos/s per
process so the FAST build pipeline stays fast (§34).
"""
import hashlib
import chess
import numpy as np

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
EMBEDDING_DIM = 64


def normalize_fen(fen: str) -> str:
    """Drop halfmove/fullmove clocks (noise for identity)."""
    try:
        parts = fen.split()
        return " ".join(parts[:4])
    except Exception:
        return fen


def pos_hash(fen: str) -> str:
    """blake2b-8 exact identity hash of a position."""
    return hashlib.blake2b(normalize_fen(fen).encode("utf-8"),
                           digest_size=8).hexdigest()


def _king_zone(king_sq: int) -> int:
    f = chess.square_file(king_sq)
    r = chess.square_rank(king_sq)
    zf = 0 if f <= 2 else (1 if f <= 5 else 2)
    zr = 0 if r <= 1 else (1 if r <= 5 else 2)
    return zr * 3 + zf


def extract(board: chess.Board) -> dict:
    """Single-pass cheap features. Never raises; fills defaults on error."""
    f = {}
    try:
        stm = board.turn
        f["stm"] = 1 if stm == chess.WHITE else 0
        f["in_check"] = 1 if board.is_check() else 0
        # --- material / phase ---
        mat_w = mat_b = 0
        pawns_w = pawns_b = 0
        knights = bishops = rooks = queens = 0
        pm = board.piece_map()
        for sq, p in pm.items():
            v = PIECE_VALUES[p.piece_type]
            if p.color == chess.WHITE:
                mat_w += v
            else:
                mat_b += v
            if p.piece_type == chess.PAWN:
                if p.color == chess.WHITE:
                    pawns_w += 1
                else:
                    pawns_b += 1
            elif p.piece_type == chess.KNIGHT:
                knights += 1
            elif p.piece_type == chess.BISHOP:
                bishops += 1
            elif p.piece_type == chess.ROOK:
                rooks += 1
            elif p.piece_type == chess.QUEEN:
                queens += 1
        f["mat_w"] = mat_w
        f["mat_b"] = mat_b
        f["mat_diff"] = mat_w - mat_b
        f["pieces"] = len(pm)
        f["phase"] = min(1.0, max(0.0, (len(pm) - 8) / 24.0))
        # --- kings ---
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        f["wk"] = wk if wk is not None else -1
        f["bk"] = bk if bk is not None else -1
        f["wk_zone"] = _king_zone(wk) if wk is not None else -1
        f["bk_zone"] = _king_zone(bk) if bk is not None else -1
        # --- castling / ep ---
        f["castle"] = (1 if board.has_kingside_castling_rights(chess.WHITE) else 0) | \
                      (2 if board.has_queenside_castling_rights(chess.WHITE) else 0) | \
                      (4 if board.has_kingside_castling_rights(chess.BLACK) else 0) | \
                      (8 if board.has_queenside_castling_rights(chess.BLACK) else 0)
        f["ep"] = 1 if board.ep_square is not None else 0
        # --- pawn structure (cheap) ---
        wp_files = [0] * 8
        bp_files = [0] * 8
        for sq, p in pm.items():
            if p.piece_type == chess.PAWN:
                fl = chess.square_file(sq)
                if p.color == chess.WHITE:
                    wp_files[fl] += 1
                else:
                    bp_files[fl] += 1
        f["doubled"] = sum(max(0, c - 1) for c in wp_files + bp_files)
        f["isolated"] = sum(
            1 for i in range(8)
            for c in (wp_files, bp_files)
            if c[i] and (i == 0 or not c[i - 1]) and (i == 7 or not c[i + 1]))
        # passed pawns (no enemy pawn ahead on same/adjacent files)
        passed = 0
        for sq, p in pm.items():
            if p.piece_type != chess.PAWN:
                continue
            fl = chess.square_file(sq)
            rk = chess.square_rank(sq)
            enemy = bp_files if p.color == chess.WHITE else wp_files
            rng = range(rk + 1, 8) if p.color == chess.WHITE else range(rk - 1, -1, -1)
            blocked = False
            for r2 in rng:
                for df in (-1, 0, 1):
                    ff = fl + df
                    if 0 <= ff < 8 and enemy[ff]:
                        blocked = True
                        break
                if blocked:
                    break
            if not blocked:
                passed += 1
        f["passed"] = passed
        # --- mobility / legal move structure ---
        legal = list(board.legal_moves)
        f["mobility"] = len(legal)
        n_checks = n_caps = n_promos = 0
        for m in legal:
            if board.gives_check(m):
                n_checks += 1
            if board.is_capture(m):
                n_caps += 1
            if m.promotion:
                n_promos += 1
        f["checks"] = n_checks
        f["captures"] = n_caps
        f["promotions"] = n_promos
        # --- attacks on kings (king attack signal) ---
        f["king_attackers"] = _count_king_attackers(board, not stm)
        f["king_defenders"] = _count_king_attackers(board, stm, defensive=True)
        # --- hanging pieces (en prise) ---
        f["hanging"] = _count_hanging(board, stm)
        f["opp_hanging"] = _count_hanging(board, not stm)
        # --- pins / forks / skewers / discoveries (bounded) ---
        tac = _tactical_motifs(board, legal, stm)
        f.update(tac)
    except Exception:
        pass
    _fill_defaults(f)
    return f


def _fill_defaults(f: dict) -> None:
    defaults = {"stm": 0, "in_check": 0, "mat_w": 0, "mat_b": 0, "mat_diff": 0,
                "pieces": 0, "phase": 0.0, "wk": -1, "bk": -1, "wk_zone": -1,
                "bk_zone": -1, "castle": 0, "ep": 0, "doubled": 0, "isolated": 0,
                "passed": 0, "mobility": 0, "checks": 0, "captures": 0,
                "promotions": 0, "king_attackers": 0, "king_defenders": 0,
                "hanging": 0, "opp_hanging": 0, "pins": 0, "forks": 0,
                "skewers": 0, "discoveries": 0, "xray": 0}
    for k, v in defaults.items():
        f.setdefault(k, v)


def _count_king_attackers(board: chess.Board, by_color: bool,
                           defensive: bool = False) -> int:
    try:
        king_sq = board.king(by_color if defensive else (not by_color))
        if king_sq is None:
            return 0
        n = 0
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p is None or p.color != by_color or p.piece_type == chess.KING:
                continue
            if king_sq in board.attacks(sq):
                # pawn attacks only forward; board.attacks handles it
                n += 1
        return n
    except Exception:
        return 0


def _count_hanging(board: chess.Board, color: bool) -> int:
    """Own pieces attacked by enemy but not defended (cheap approx)."""
    try:
        n = 0
        for sq, p in board.piece_map().items():
            if p.color != color or p.piece_type == chess.KING:
                continue
            if board.is_attacked_by(not color, sq) and not board.is_attacked_by(
                    color, sq):
                n += 1
        return n
    except Exception:
        return 0


def _tactical_motifs(board: chess.Board, legal: list, stm: bool) -> dict:
    out = {"pins": 0, "forks": 0, "skewers": 0, "discoveries": 0, "xray": 0}
    try:
        # pins: own pieces that cannot move without exposing king
        for color in (True, False):
            for sq in list(board.pieces(chess.KNIGHT, color))[:4] + \
                    list(board.pieces(chess.BISHOP, color))[:4] + \
                    list(board.pieces(chess.ROOK, color))[:4] + \
                    list(board.pieces(chess.QUEEN, color))[:4]:
                try:
                    if board.is_pinned(color, sq):
                        out["pins"] += 1
                        if out["pins"] >= 4:
                            break
                except Exception:
                    continue
        # forks: knight/pawn moves attacking 2+ valuable enemy pieces
        # (bounded: push/pop + attack scans are the hottest cost here)
        checked = 0
        for m in legal:
            if checked > 10:
                break
            p = board.piece_at(m.from_square)
            if p is None or p.piece_type not in (chess.KNIGHT, chess.PAWN):
                continue
            checked += 1
            try:
                board.push(m)
                hits = 0
                for sq in (list(board.pieces(chess.QUEEN, not stm))[:2] +
                           list(board.pieces(chess.ROOK, not stm))[:2]):
                    if board.is_attacked_by(stm, sq):
                        hits += 1
                ksq = board.king(not stm)
                if ksq is not None and board.is_attacked_by(stm, ksq):
                    hits += 1
                if hits >= 2:
                    out["forks"] += 1
                board.pop()
            except Exception:
                try:
                    board.pop()
                except Exception:
                    pass
        # skewers/xray: slider aligned with enemy king through one piece
        try:
            ksq = board.king(not stm)
            if ksq is not None:
                for sq in list(board.pieces(chess.ROOK, stm))[:2] + \
                        list(board.pieces(chess.BISHOP, stm))[:2] + \
                        list(board.pieces(chess.QUEEN, stm))[:2]:
                    if chess.square_file(sq) == chess.square_file(ksq) or \
                       chess.square_rank(sq) == chess.square_rank(ksq) or \
                       abs(chess.square_file(sq) - chess.square_file(ksq)) == \
                       abs(chess.square_rank(sq) - chess.square_rank(ksq)):
                        out["xray"] += 1
                out["skewers"] = 1 if out["xray"] >= 2 else 0
        except Exception:
            pass
        # discoveries: own piece blocks a slider attack on valuable target
        out["discoveries"] = 1 if (out["xray"] >= 1 and out["checks"] >= 1) else 0
    except Exception:
        pass
    return out


def fingerprint(board: chess.Board, feats: dict = None) -> str:
    """Fine fingerprint: exact-ish identity incl. structural signals."""
    try:
        f = feats or extract(board)
        parts = [board.piece_placement(), "w" if board.turn else "b",
                 board.castling_xfen(), str(board.ep_square or "-"),
                 str(f.get("wk", -1)), str(f.get("bk", -1)),
                 str(f.get("mat_w", 0)), str(f.get("mat_b", 0)),
                 str(f.get("passed", 0)), str(f.get("mobility", 0))]
        return hashlib.blake2b("|".join(parts).encode("utf-8"),
                               digest_size=8).hexdigest()
    except Exception:
        try:
            return pos_hash(board.fen())
        except Exception:
            return "0" * 16


def coarse_fingerprint(board: chess.Board, feats: dict = None) -> str:
    """Structural similarity key: material + phase + pawn skeleton + king zones."""
    try:
        f = feats or extract(board)
        phase = "o" if f.get("pieces", 32) >= 26 else (
            "e" if f.get("pieces", 32) <= 10 else "m")
        parts = [str(f.get("mat_diff", 0)), phase,
                 str(f.get("wk_zone", -1)), str(f.get("bk_zone", -1)),
                 str(f.get("passed", 0)), str(f.get("doubled", 0)),
                 str(1 if f.get("in_check") else 0),
                 "w" if board.turn else "b"]
        return hashlib.blake2b("|".join(parts).encode("utf-8"),
                               digest_size=8).hexdigest()
    except Exception:
        return "0" * 16


def embedding(board: chess.Board, feats: dict = None) -> np.ndarray:
    """Fixed 64-dim normalized embedding for ANN novelty search."""
    f = feats or extract(board)
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    try:
        v[0] = f.get("mat_diff", 0) / 20.0
        v[1] = (f.get("mat_w", 0) + f.get("mat_b", 0)) / 78.0
        v[2] = f.get("phase", 0.0)
        v[3] = f.get("stm", 0)
        v[4] = f.get("in_check", 0)
        v[5] = f.get("pieces", 0) / 32.0
        v[6] = (f.get("wk_zone", 4)) / 8.0
        v[7] = (f.get("bk_zone", 4)) / 8.0
        v[8] = f.get("castle", 0) / 15.0
        v[9] = f.get("ep", 0)
        v[10] = f.get("doubled", 0) / 8.0
        v[11] = f.get("isolated", 0) / 8.0
        v[12] = f.get("passed", 0) / 8.0
        v[13] = f.get("mobility", 0) / 60.0
        v[14] = f.get("checks", 0) / 10.0
        v[15] = f.get("captures", 0) / 15.0
        v[16] = f.get("promotions", 0) / 4.0
        v[17] = f.get("king_attackers", 0) / 6.0
        v[18] = f.get("king_defenders", 0) / 6.0
        v[19] = f.get("hanging", 0) / 6.0
        v[20] = f.get("opp_hanging", 0) / 6.0
        v[21] = f.get("pins", 0) / 4.0
        v[22] = f.get("forks", 0) / 4.0
        v[23] = f.get("skewers", 0) / 2.0
        v[24] = f.get("discoveries", 0)
        v[25] = f.get("xray", 0) / 4.0
        # piece-square coarse occupancy: 12 piece kinds x 3 zones = 36 dims
        try:
            pm = board.piece_map()
            zone_counts = {}
            for sq, p in pm.items():
                zf = 0 if chess.square_file(sq) <= 2 else (
                    1 if chess.square_file(sq) <= 5 else 2)
                key = (p.piece_type, p.color, zf)
                zone_counts[key] = zone_counts.get(key, 0) + 1
            i = 26
            for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK,
                       chess.QUEEN, chess.KING):
                for col in (chess.WHITE, chess.BLACK):
                    for zf in range(3):
                        if i >= EMBEDDING_DIM:
                            break
                        v[i] = zone_counts.get((pt, col, zf), 0) / 8.0
                        i += 1
        except Exception:
            pass
    except Exception:
        pass
    n = float(np.linalg.norm(v))
    if n > 1e-9:
        v /= n
    return v
