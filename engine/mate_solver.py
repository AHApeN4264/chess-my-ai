"""Specialized mate solver (§66): mate-in-1 + cheap bounded mate-in-2.

Runs BEFORE the general heavy search. Mate-in-1 is a single pass over
checking moves. Mate-in-2 is bounded: only checking first moves, only
legal replies, early exit on first forced mate, hard node cap.
Returns (move | None, nodes_used). Never raises, never searches deep.
"""
import chess

DEFAULT_MATE2_NODE_BUDGET = 4000
DEFAULT_MAX_CHECKS = 24


def mate_in_1(board: chess.Board):
    """All mate-delivering moves (usually 0-2 of them)."""
    mates = []
    for m in board.legal_moves:
        try:
            if not board.gives_check(m):
                continue
            board.push(m)
            try:
                if board.is_checkmate():
                    mates.append(m)
            finally:
                board.pop()
        except Exception:
            try:
                while board.move_stack and board.peek() == m:
                    board.pop()
                    break
            except Exception:
                pass
    return mates


def mate_in_2(board: chess.Board, node_budget: int = DEFAULT_MATE2_NODE_BUDGET,
              max_checks: int = DEFAULT_MAX_CHECKS):
    """Find a forced mate in 2. Returns (move | None, nodes_used).

    For each checking move (ordered: captures first, capped): if every
    legal reply allows a mate-in-1, the move forces mate in 2.
    """
    nodes = [0]

    def reply_has_mate(stm_board):
        for r in stm_board.legal_moves:
            nodes[0] += 1
            if nodes[0] > node_budget:
                return None  # unknown: budget exhausted
            try:
                if not stm_board.gives_check(r):
                    continue
                stm_board.push(r)
                try:
                    if stm_board.is_checkmate():
                        return True
                finally:
                    stm_board.pop()
            except Exception:
                continue
        return False

    try:
        checks = [m for m in board.legal_moves if board.gives_check(m)]
    except Exception:
        return None, nodes[0]
    # captures first: most likely to force
    try:
        checks.sort(key=lambda m: board.is_capture(m), reverse=True)
    except Exception:
        pass
    for m in checks[:max(1, max_checks)]:
        nodes[0] += 1
        if nodes[0] > node_budget:
            break
        try:
            board.push(m)
        except Exception:
            continue
        try:
            if board.is_stalemate() or board.is_insufficient_material():
                continue
            forced = True
            for reply in board.legal_moves:
                nodes[0] += 1
                if nodes[0] > node_budget:
                    forced = False
                    break
                try:
                    board.push(reply)
                except Exception:
                    continue
                try:
                    if board.is_stalemate():
                        forced = False
                        break
                    if not reply_has_mate(board):
                        forced = False
                        break
                finally:
                    try:
                        board.pop()
                    except Exception:
                        pass
                if not forced:
                    break
            if forced:
                return m, nodes[0]
        finally:
            try:
                board.pop()
            except Exception:
                pass
    return None, nodes[0]
