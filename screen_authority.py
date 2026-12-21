import chess


def material_verdict(board):
    if board is None or not board.is_valid():
        return False, "invalid-board"
    if len(board.piece_map()) > 32:
        return False, "too-many-pieces"
    for color, name in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        counts = {piece_type: len(board.pieces(piece_type, color))
                  for piece_type in chess.PIECE_TYPES}
        if counts[chess.KING] != 1:
            return False, f"{name}-king-count"
        if counts[chess.PAWN] > 8 or sum(counts.values()) > 16:
            return False, f"{name}-piece-count"
        missing_pawns = 8 - counts[chess.PAWN]
        promoted = (max(0, counts[chess.KNIGHT] - 2)
                    + max(0, counts[chess.BISHOP] - 2)
                    + max(0, counts[chess.ROOK] - 2)
                    + max(0, counts[chess.QUEEN] - 1))
        if promoted > missing_pawns:
            return False, f"{name}-impossible-promotions"
    return True, "material-plausible"


def reconcile_reconstruction(confirmed, candidate, turn_is_hint=False):
    validation_candidate = candidate
    if candidate is not None and confirmed is not None and turn_is_hint:
        turns = ([confirmed.turn] if candidate.board_fen() == confirmed.board_fen()
                 else [candidate.turn, not candidate.turn,
                       confirmed.turn, not confirmed.turn])
        for turn in dict.fromkeys(turns):
            probe = candidate.copy(stack=False)
            probe.turn = turn
            if material_verdict(probe)[0]:
                validation_candidate = probe
                break
    plausible, reason = material_verdict(validation_candidate)
    if not plausible:
        return None, reason
    if confirmed is None:
        return candidate.copy(stack=True), "initial-position"
    if not confirmed.is_valid():
        return None, "confirmed-board-invalid"
    if candidate.board_fen() == confirmed.board_fen():
        if candidate.turn != confirmed.turn and not turn_is_hint:
            return None, "turn-mismatch"
        return confirmed.copy(stack=True), "confirmed-placement"
    if candidate.turn == confirmed.turn and not turn_is_hint:
        return None, "same-turn-difference"
    matches = []
    for move in confirmed.legal_moves:
        successor = confirmed.copy(stack=True)
        successor.push(move)
        if (successor.board_fen() == candidate.board_fen()
                and (turn_is_hint or successor.turn == candidate.turn)):
            matches.append((move, successor))
            if len(matches) > 1:
                return None, "ambiguous-legal-transition"
    if not matches:
        if turn_is_hint:
            catchups = []
            for first in confirmed.legal_moves:
                after_first = confirmed.copy(stack=True)
                after_first.push(first)
                for second in after_first.legal_moves:
                    after_second = after_first.copy(stack=True)
                    after_second.push(second)
                    if after_second.board_fen() == candidate.board_fen():
                        catchups.append((first, second, after_second))
                        if len(catchups) > 1:
                            return None, "ambiguous-legal-catchup"
            if len(catchups) == 1:
                first, second, after_second = catchups[0]
                if material_verdict(after_second)[0]:
                    return after_second, (
                        f"legal-catchup:{first.uci()},{second.uci()}")
        return None, ("same-turn-difference" if candidate.turn == confirmed.turn
                      else "no-legal-transition")
    move, successor = matches[0]
    return successor, f"legal-transition:{move.uci()}"