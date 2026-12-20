"""Canonical policy coordinate mapper — ONE source of truth (§17).

Two conventions:
  legacy_raw_policy     — from/to in BOARD coordinates for both colors.
                          Matches all released weights (V10.3 and earlier):
                          V8Dataset targets + search.py inference both raw.
  stm_aligned_policy_v2 — from/to in STM coordinates (mirrored ^56 when
                          black to move), consistent with the STM-mirrored
                          trunk features. Opt-in for V10.4 attempts only.

Rules:
  * training, inference, search Top-K and Council MUST use one convention
    per checkpoint (coherent fix, §89).
  * checkpoint metadata carries policy_coordinate_system; engine routing
    reads it, never filename-guesses (§18).
  * V10.3 inference stays legacy_raw_policy (frozen baseline compat).

The 4096 move id is from*64+to in the convention's frame. Promotions alias
to the same id (target space is from/to only); the legal mask is built in
the same frame so promotions never alias each other out of existence.
"""
import chess

LEGACY_RAW_POLICY = "legacy_raw_policy"
STM_ALIGNED_POLICY_V2 = "stm_aligned_policy_v2"
KNOWN_CONVENTIONS = (LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2)

DEFAULT_CONVENTION = LEGACY_RAW_POLICY


def mirror_sq(sq: int) -> int:
    return int(sq) ^ 56


def frame_squares(board: chess.Board, move: chess.Move,
                  convention: str = DEFAULT_CONVENTION) -> tuple:
    """(from_sq, to_sq) of move in convention frame for board.turn."""
    if convention not in KNOWN_CONVENTIONS:
        raise ValueError("unknown policy convention %r" % (convention,))
    f, t = int(move.from_square), int(move.to_square)
    if convention == STM_ALIGNED_POLICY_V2 and board.turn == chess.BLACK:
        return mirror_sq(f), mirror_sq(t)
    return f, t


def move_id(board: chess.Board, move: chess.Move,
            convention: str = DEFAULT_CONVENTION) -> int:
    f, t = frame_squares(board, move, convention)
    return f * 64 + t


def legal_ids(board: chess.Board,
              convention: str = DEFAULT_CONVENTION) -> set:
    return {move_id(board, m, convention) for m in board.legal_moves}


def decode_move(board: chess.Board, move_id_: int,
                convention: str = DEFAULT_CONVENTION):
    """Best-effort inverse: first legal move whose framed id matches.

    Returns chess.Move or None. Promotion disambiguation: prefers queen,
    then rook/bishop/knight — all share one id, so any matched promotion
    is a correct decode of the target square pair.
    """
    f, t = int(move_id_) // 64, int(move_id_) % 64
    cands = []
    for m in board.legal_moves:
        mf, mt = frame_squares(board, m, convention)
        if mf == f and mt == t:
            cands.append(m)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    for promo in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
        for m in cands:
            if m.promotion == promo:
                return m
    return cands[0]


def convention_for_checkpoint(ckpt: dict) -> str:
    """Read policy convention from checkpoint metadata (never guess)."""
    try:
        c = (ckpt or {}).get("policy_coordinate_system") or ""
        if c in KNOWN_CONVENTIONS:
            return c
    except Exception:
        pass
    return LEGACY_RAW_POLICY


def feature_convention_for_checkpoint(ckpt: dict) -> str:
    try:
        c = (ckpt or {}).get("feature_coordinate_system") or ""
        if c:
            return c
    except Exception:
        pass
    return "stm_mirrored_v1"


def value_pov_for_checkpoint(ckpt: dict) -> str:
    try:
        c = (ckpt or {}).get("value_pov") or ""
        if c:
            return c
    except Exception:
        pass
    return "stm"
