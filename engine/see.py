"""Static Exchange Evaluation: swap-sequence SEE for capture
ordering/analysis. Standard algorithm on attack boards. Returns net
material gain (cp) for the side to move playing `move` (a capture).

Approximations (documented, same class as MVV-LVA):
  * pinned pieces are not excluded from the attacker search;
  * king recaptures are skipped (kings never count as attackers);
  * en passant returns a flat +100.
Pruning on SEE alone is NOT recommended (see reports/see_ab.json).
"""
import chess

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
       chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000}


def see(board: chess.Board, move: chess.Move) -> int:
    """Net gain for mover. Positive = winning exchange."""
    try:
        if not board.is_capture(move):
            return 0
        # en passant: victim pawn, special square
        if board.is_en_passant(move):
            return VAL[chess.PAWN]
        victim = board.piece_at(move.to_square)
        mover = board.piece_at(move.from_square)
        if victim is None or mover is None:
            return 0
        if victim.piece_type == chess.KING:
            return 0  # king capture is illegal; legality veto owns it
        # Occupancy without the moving piece. The target square stays
        # occupied (the capturer lands on it) so slider x-rays behave.
        occ = board.occupied ^ (1 << move.from_square)
        gains = [VAL[victim.piece_type]]
        # Value of the piece currently standing on the target square
        # (first: our mover — it is what the first recapture wins).
        on_target = VAL[mover.piece_type]
        stm = board.turn
        side = not stm  # side to recapture first
        sq = move.to_square
        while True:
            # least valuable attacker of `sq` from `side` on current occ.
            # The mover's origin and the target square are excluded: the
            # mover is gone from its origin, and nobody else can stand on
            # the target in this static-board model (only the victim was
            # there, and it is captured).
            best = None
            best_val = 0
            for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP,
                       chess.ROOK, chess.QUEEN):
                for s in board.pieces(pt, side) & occ:
                    if s == move.from_square or s == sq:
                        continue
                    if _attacks(board, s, sq, occ):
                        best = s
                        best_val = VAL[pt]
                        break
                if best is not None:
                    break
            if best is None:
                break
            # Our recapture adds the captured value; the opponent's
            # recapture subtracts what they take from us.
            if side == stm:
                gains.append(gains[-1] + on_target)
            else:
                gains.append(gains[-1] - on_target)
            on_target = best_val
            occ ^= (1 << best)
            side = not side
            if len(gains) > 32:
                break
        # minimax over the swap sequence from the mover's perspective:
        # odd plies (opponent replies) minimize our net, even maximize.
        cur = gains[0]
        for i in range(1, len(gains)):
            if i % 2 == 1:
                cur = min(cur, gains[i])
            else:
                cur = max(cur, gains[i])
        return cur
    except Exception:
        return 0


def _attacks(board, frm, to, occ):
    """Does the piece on `frm` attack `to` given occupancy `occ`?"""
    try:
        pc = board.piece_at(frm)
        if pc is None:
            return False
        pt = pc.piece_type
        mask = chess.BB_SQUARES[to]
        if pt == chess.PAWN:
            return (mask & chess.BB_PAWN_ATTACKS[pc.color][frm]) != 0
        if pt == chess.KNIGHT:
            return (mask & chess.BB_KNIGHT_ATTACKS[frm]) != 0
        if pt == chess.KING:
            return (mask & chess.BB_KING_ATTACKS[frm]) != 0
        # sliders: walk the ray
        df = chess.square_file(to) - chess.square_file(frm)
        dr = chess.square_rank(to) - chess.square_rank(frm)
        if pt == chess.BISHOP and abs(df) != abs(dr):
            return False
        if pt == chess.ROOK and (df != 0 and dr != 0):
            return False
        if pt == chess.QUEEN and (df != 0 and dr != 0) \
                and abs(df) != abs(dr):
            return False
        step_f = (df > 0) - (df < 0)
        step_r = (dr > 0) - (dr < 0)
        f, r = chess.square_file(frm) + step_f, chess.square_rank(
            frm) + step_r
        while (f, r) != (chess.square_file(to), chess.square_rank(to)):
            if occ & chess.BB_SQUARES[chess.square(f, r)]:
                return False
            f += step_f
            r += step_r
        return True
    except Exception:
        return False
