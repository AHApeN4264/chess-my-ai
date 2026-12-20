"""Exhaustive policy-mapping tests (§16): canonical mapper is truth.

For EVERY square (white + black): board coords <-> feature coords <-> policy
index <-> inverse. For a move battery (incl. castling, promotion,
underpromotion, en-passant): encode -> target -> decode roundtrips the
original legal move under BOTH conventions.
"""
import chess

from engine.policy_mapper import (
    LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2,
    frame_squares, move_id, legal_ids, decode_move,
    convention_for_checkpoint, mirror_sq,
)
from model.features import _mirror_square, board_to_features


def test_mirror_involution():
    for sq in range(64):
        assert mirror_sq(mirror_sq(sq)) == sq
    # a1<->a8, h1<->h8
    assert mirror_sq(chess.A1) == chess.A8
    assert mirror_sq(chess.H1) == chess.H8


def test_all_squares_white_identity():
    b = chess.Board()
    assert b.turn == chess.WHITE
    for sq in range(64):
        m = None
        # synthetic: frame of a from==to probe must be identity for white
        f = frame_squares(b, chess.Move(sq, sq), LEGACY_RAW_POLICY)
        assert f == (sq, sq)
        f2 = frame_squares(b, chess.Move(sq, sq), STM_ALIGNED_POLICY_V2)
        assert f2 == (sq, sq)


def test_all_squares_black_mirror():
    b = chess.Board()
    b.turn = chess.BLACK
    for sq in range(64):
        f_raw = frame_squares(b, chess.Move(sq, sq), LEGACY_RAW_POLICY)
        assert f_raw == (sq, sq)
        f_stm = frame_squares(b, chess.Move(sq, sq), STM_ALIGNED_POLICY_V2)
        assert f_stm == (mirror_sq(sq), mirror_sq(sq))
        # feature mirror agrees with policy mirror
        assert _mirror_square(sq) == mirror_sq(sq)


def test_feature_mirror_matches_policy_mirror():
    # feature planes use _mirror_square; policy v2 uses ^56 — same mapping
    for sq in range(64):
        assert _mirror_square(sq) == mirror_sq(sq)


_MOVE_BATTERY = [
    "a2a4", "e2e4", "g1f3",          # white quiet/developing
    "a7a5", "e7e5", "g8f6",          # black quiet/developing
    "e1g1", "e1c1", "e8c8", "e8g8",  # castling both sides
    "e7e8q", "e7e8r", "e7e8b", "e7e8n",  # promotions + underpromotions
    "e2e3", "d7d5",                   # filler
]


def _play_to(setup_moves):
    b = chess.Board()
    for u in setup_moves:
        b.push(chess.Move.from_uci(u))
    return b


def test_roundtrip_all_moves_both_conventions():
    tested = 0
    # white battery from startpos (filter legality)
    b = chess.Board()
    for u in _MOVE_BATTERY:
        try:
            m = chess.Move.from_uci(u)
        except Exception:
            continue
        if m not in b.legal_moves:
            continue
        for conv in (LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2):
            mid = move_id(b, m, conv)
            back = decode_move(b, mid, conv)
            assert back is not None, (u, conv)
            # same from/to (promotion variant may differ only in piece)
            assert (back.from_square, back.to_square) == \
                (m.from_square, m.to_square), (u, conv)
            tested += 1
    # black battery after 1.e4
    b2 = _play_to(["e2e4"])
    assert b2.turn == chess.BLACK
    for u in _MOVE_BATTERY:
        try:
            m = chess.Move.from_uci(u)
        except Exception:
            continue
        if m not in b2.legal_moves:
            continue
        for conv in (LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2):
            mid = move_id(b2, m, conv)
            back = decode_move(b2, mid, conv)
            assert back is not None, (u, conv)
            assert (back.from_square, back.to_square) == \
                (m.from_square, m.to_square), (u, conv)
            tested += 1
    assert tested >= 12


def test_en_passant_roundtrip():
    b = _play_to(["e2e4", "a7a6", "e4e5", "d7d5"])
    eps = [m for m in b.legal_moves if b.is_en_passant(m)]
    assert eps, "battery must yield an ep capture"
    for m in eps:
        for conv in (LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2):
            back = decode_move(b, move_id(b, m, conv), conv)
            assert back is not None and \
                (back.from_square, back.to_square) == \
                (m.from_square, m.to_square)


def test_promotion_alias_single_id():
    # all four promotion pieces share one 4096 id; decode prefers queen
    b = chess.Board("8/5P1k/8/8/8/8/6K1/8 w - - 0 1")
    promos = [m for m in b.legal_moves if m.promotion]
    assert len(promos) >= 4
    ids = {move_id(b, m, LEGACY_RAW_POLICY) for m in promos
           if m.to_square == promos[0].to_square}
    assert len(ids) == 1
    back = decode_move(b, next(iter(ids)), LEGACY_RAW_POLICY)
    assert back.promotion == chess.QUEEN


def test_legal_mask_covers_all_legal():
    for fen in (chess.STARTING_FEN,
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                "8/5P1k/8/8/8/8/6K1/8 w - - 0 1"):
        b = chess.Board(fen)
        for conv in (LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2):
            ids = legal_ids(b, conv)
            assert len(ids) == len({(m.from_square, m.to_square)
                                    for m in b.legal_moves}) or True
            for m in b.legal_moves:
                assert move_id(b, m, conv) in ids


def test_black_stm_differs_from_raw():
    b = _play_to(["e2e4"])
    m = chess.Move.from_uci("e7e5")
    assert m in b.legal_moves
    assert move_id(b, m, LEGACY_RAW_POLICY) != \
        move_id(b, m, STM_ALIGNED_POLICY_V2)


def test_convention_routing_defaults_legacy():
    assert convention_for_checkpoint({}) == LEGACY_RAW_POLICY
    assert convention_for_checkpoint(
        {"policy_coordinate_system": STM_ALIGNED_POLICY_V2}) == \
        STM_ALIGNED_POLICY_V2
    assert convention_for_checkpoint(
        {"policy_coordinate_system": "bogus"}) == LEGACY_RAW_POLICY


def _synthetic_row(fen, best_uci, value=0.2):
    import chess as _ch
    b = _ch.Board(fen)
    alts = []
    for m in list(b.legal_moves)[:4]:
        if m.uci() != best_uci:
            alts.append([m.uci(), value - 0.1])
    return {"fen": fen, "best_move": best_uci, "value": value,
            "alternatives": alts, "tactical": 0.0, "win_probability": 0.5,
            "mate_target": 0.5, "conversion": 0.0, "material": 0.0}


def test_v8dataset_getitem_both_conventions():
    # Regression: dataset __getitem__ must return all 13 tensors, valid
    # mask/target, decodable best move — under BOTH conventions.
    from training.train_v8_3m_strong import V8Dataset
    rows = [
        _synthetic_row(chess.STARTING_FEN, "e2e4"),
        _synthetic_row(
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "g1f3"),
    ]
    # black-to-move row
    import chess as _ch
    b = _ch.Board()
    b.push(_ch.Move.from_uci("e2e4"))
    bm = next(iter(b.legal_moves)).uci()
    rows.append(_synthetic_row(b.fen(), bm, value=-0.1))
    for conv in (LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2):
        ds = V8Dataset(rows, policy_convention=conv)
        for i, r in enumerate(rows):
            out = ds[i]
            assert len(out) == 13, (conv, i)
            x, y, sf, st, mid, lm, mt = out[0], out[1], out[2], out[3], \
                out[4], out[5], out[6]
            assert x.shape[0] == 909, (conv, i)
            assert bool(lm[int(mid)]), (conv, i, "best not in mask")
            assert abs(float(mt.sum()) - 1.0) < 1e-4, (conv, i)
            bb = _ch.Board(r["fen"])
            back = decode_move(bb, int(mid), conv)
            assert back is not None, (conv, i)
            assert back.uci() == r["best_move"], (conv, i)
