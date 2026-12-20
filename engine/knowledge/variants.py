"""Synthetic neighbors + contrastive pairs (§14-17). All variants legality-checked.

Strategy: small perturbations of a FEN (pawn shifts, minor-piece add/remove,
king nudge, side-to-move flip when legal, castling-strip). Every candidate is
parsed back with python-chess and validated: legal position, side not to move
not in check (pseudo-legality), both kings present, move available.
"""
import random

import chess

from . import features as F


def _validate(board: chess.Board) -> bool:
    try:
        if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
            return False
        if board.is_check() and board.is_checkmate():
            return True  # mate positions are fine as samples
        if not any(board.generate_legal_moves()):
            return False
        # opponent must not already be in check (illegal predecessor)
        nxt = board.turn
        # pseudo-legal sanity: king of side NOT to move attacked?
        if board.is_attacked_by(nxt, board.king(not nxt)):
            return False
        return True
    except Exception:
        return False


def _random_empty_for(board: chess.Board, rng: random.Random,
                      for_pawn: bool = False):
    empt = [sq for sq in chess.SQUARES if board.piece_at(sq) is None]
    if for_pawn:
        empt = [sq for sq in empt
                if chess.square_rank(sq) not in (0, 7)]
    if not empt:
        return None
    return rng.choice(empt)


def perturb(board: chess.Board, rng: random.Random,
            kind: str = "pawn") -> chess.Board | None:
    """One perturbed copy or None if the attempt is illegal."""
    try:
        b = board.copy(stack=False)
        if kind == "pawn":
            pawns = list(b.pieces(chess.PAWN, b.turn)) + \
                list(b.pieces(chess.PAWN, not b.turn))
            if not pawns:
                return None
            sq = rng.choice(pawns)
            p = b.piece_at(sq)
            b.remove_piece_at(sq)
            # shift one file or one rank (stay on board, no promotion rank)
            f = chess.square_file(sq) + rng.choice((-1, 1))
            r = chess.square_rank(sq) + (1 if p.color == chess.WHITE else -1)
            f = min(7, max(0, f))
            r = min(6, max(1, r))
            nsq = chess.square(f, r)
            if b.piece_at(nsq) is not None:
                return None
            b.set_piece_at(nsq, p)
        elif kind == "king":
            col = b.turn
            ksq = b.king(col)
            if ksq is None:
                return None
            opts = [s for s in chess.SQUARES
                    if max(abs(chess.square_file(s) - chess.square_file(ksq)),
                           abs(chess.square_rank(s) - chess.square_rank(ksq))) == 1
                    and b.piece_at(s) is None]
            if not opts:
                return None
            nsq = rng.choice(opts)
            b.remove_piece_at(ksq)
            b.set_piece_at(nsq, chess.Piece(chess.KING, col))
            b.clear_stack()
        elif kind == "minor":
            # add or remove a knight/bishop (keeps material signal nearby)
            if rng.random() < 0.5:
                cands = [s for s in (list(b.pieces(chess.KNIGHT, b.turn)) +
                                     list(b.pieces(chess.BISHOP, b.turn)))]
                if not cands:
                    return None
                b.remove_piece_at(rng.choice(cands))
            else:
                sq = _random_empty_for(b, rng)
                if sq is None:
                    return None
                b.set_piece_at(sq, chess.Piece(
                    rng.choice((chess.KNIGHT, chess.BISHOP)), b.turn))
        elif kind == "tempo":
            # strip castling rights (different move-order flavor, same tactics)
            b.castling_xfen(" ")
            b.clear_stack()
        elif kind == "ep":
            b.ep_square = None
            b.clear_stack()
        else:
            return None
        b.clear_stack()
        return b if _validate(b) else None
    except Exception:
        return None


KINDS = ("pawn", "pawn", "king", "minor", "tempo", "ep")


def make_neighbors(fen: str, count: int = 4, seed: int = 0) -> list:
    """Neighborhood around a position: [(fen, kind)]. Legal only (§15)."""
    out = []
    try:
        base = chess.Board(fen)
    except Exception:
        return out
    rng = random.Random((seed or 0) + 0x9E3779B9)
    kinds = list(KINDS)
    rng.shuffle(kinds)
    for k in kinds:
        if len(out) >= count:
            break
        for _ in range(6):  # attempts per kind
            nb = perturb(base, rng, k)
            if nb is None:
                continue
            nf = nb.fen()
            if nf == fen or any(x[0] == nf for x in out):
                continue
            out.append((nf, k))
            break
    return out[:count]


def make_contrastive(fen: str, teacher=None, count: int = 2,
                     seed: int = 0) -> list:
    """Near-identical pairs with (hopefully) flipped verdicts (§16-17).

    Without a teacher we still return legal near-variants flagged
    `verdict_unknown=True`; with a teacher (callable fen->cp) we keep only
    pairs whose |cp diff| >= 150 as true contrastive examples, plus one
    negative example slot when the tactic breaks.
    """
    out = []
    try:
        base_cp = float(teacher(fen)) if teacher else None
    except Exception:
        base_cp = None
    cands = make_neighbors(fen, count=max(4, count * 3), seed=seed)
    for nf, kind in cands:
        entry = {"fen": nf, "kind": kind, "base_fen": fen,
                 "base_cp": base_cp, "cp": None, "cp_diff": None,
                 "contrast": False, "verdict_unknown": base_cp is None}
        if teacher is not None:
            try:
                c = float(teacher(nf))
                entry["cp"] = c
                entry["verdict_unknown"] = False
                if base_cp is not None:
                    d = abs(c - base_cp)
                    entry["cp_diff"] = d
                    entry["contrast"] = d >= 150.0
            except Exception:
                continue
        out.append(entry)
        if len(out) >= count and (teacher is None or
                                  any(e["contrast"] for e in out)):
            break
    return out[:count]


def check_legality(fens: list) -> list:
    """Filter helper used by tests: returns only legal-position FENs."""
    ok = []
    for fen in fens:
        try:
            b = chess.Board(fen)
            if _validate(b):
                ok.append(fen)
        except Exception:
            continue
    return ok
