import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

HASH_MOVE_SCORE = 10_000_000
CHECK_SCORE = 900_000
WIN_CAPTURE_SCORE = 1_100_000
CAPTURE_BASE_SCORE = 1_000_000
PROMOTION_BASE_SCORE = 800_000
KILLER_SCORE_1 = 700_000
KILLER_SCORE_2 = 690_000
COUNTER_MOVE_SCORE = 600_000
QUIET_BASE_SCORE = 0


class MoveOrderer:
    def __init__(self, killer_slots=2):
        self.killer_slots = killer_slots
        self.killers = {}
        self.history = {}
        self.counter_moves = {}                          

    def clear(self):
        self.killers.clear()
        self.history.clear()
        self.counter_moves.clear()

    def clear_killers(self):
        """Per-search reset: killers are search-local, history/counters
        persist between moves for reuse (spec §11)."""
        self.killers.clear()

    def add_killer(self, ply, move):
        slots = self.killers.setdefault(ply, [])
        if move in slots:
            return
        slots.insert(0, move)
        if len(slots) > self.killer_slots:
            slots.pop()

    def is_killer(self, ply, move):
        slots = self.killers.get(ply)
        if not slots:
            return -1
        if len(slots) > 0 and slots[0] == move:
            return 0
        if len(slots) > 1 and slots[1] == move:
            return 1
        return -1

    def update_counter_move(self, prev_move, response_move):
        """Track counter-moves: the best response to the previous move."""
        if prev_move is not None:
            self.counter_moves[prev_move] = response_move

    def update_history(self, piece_type, to_square, depth, color):
        key = (color, piece_type, to_square)
        self.history[key] = self.history.get(key, 0) + depth * depth

    def penalize_history(self, piece_type, to_square, depth, color):
        key = (color, piece_type, to_square)
        self.history[key] = max(-20000, self.history.get(key, 0) - depth * depth)

    def get_history(self, piece_type, to_square, color):
        return self.history.get((color, piece_type, to_square), 0)

    def mvv_lva(self, board, move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if victim is None or attacker is None:
            return 0
        return PIECE_VALUES[victim.piece_type] * 100 - PIECE_VALUES[attacker.piece_type]

    def score_move(self, board, move, ply, hash_move, color,
                     is_capture=None, gives_check=None):
        """Score a move for ordering. Fast — avoids push/pop.

        Callers may pass precomputed is_capture/gives_check flags so the
        hot loop evaluates each move ONCE (spec §1: no repeated movegen).
        Order: hash > mate handled by TT > checks > winning captures >
        promotions > killers/counters > quiet history (spec §3).
        """
        if hash_move is not None and move == hash_move:
            return HASH_MOVE_SCORE

        if is_capture is None:
            is_capture = board.is_capture(move)
        if is_capture:
            # SEE-style: winning/equal captures first (MVV-LVA delta).
            see = self.mvv_lva(board, move)
            base = WIN_CAPTURE_SCORE if see >= 0 else CAPTURE_BASE_SCORE
            score = base + see
            if move.promotion:
                score += PIECE_VALUES.get(move.promotion, 0)
            return score

        if move.promotion:
            score = PROMOTION_BASE_SCORE + PIECE_VALUES.get(move.promotion, 0)
            return score

        if gives_check is None:
            try:
                gives_check = board.gives_check(move)
            except Exception:
                gives_check = False
        if gives_check:
            return CHECK_SCORE

        killer_idx = self.is_killer(ply, move)
        if killer_idx == 0:
            return KILLER_SCORE_1
        if killer_idx == 1:
            return KILLER_SCORE_2

        if board.move_stack:
            prev = board.peek()
            cm = self.counter_moves.get(prev)
            if cm is not None and cm == move:
                return COUNTER_MOVE_SCORE

        piece = board.piece_at(move.from_square)
        piece_type = piece.piece_type if piece else chess.PAWN
        hist = self.get_history(piece_type, move.to_square, color)
        score = QUIET_BASE_SCORE + hist

        to_file = chess.square_file(move.to_square)
        to_rank = chess.square_rank(move.to_square)
        center_dist = abs(to_file - 3.5) + abs(to_rank - 3.5)
        score += max(0, int((7 - center_dist) * 5))

        return score

    def order_moves(self, board, moves, ply, hash_move, color):
        # Single pass: precompute capture/check flags once per move,
        # then score without any further board queries.
        flags = []
        for m in moves:
            try:
                cap = board.is_capture(m)
            except Exception:
                cap = False
            chk = False
            if not cap and not m.promotion:
                try:
                    chk = board.gives_check(m)
                except Exception:
                    chk = False
            flags.append((cap, chk))
        scored = [(self.score_move(board, m, ply, hash_move, color,
                                   is_capture=c, gives_check=k), m)
                  for m, (c, k) in zip(moves, flags)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def order_captures(self, board, moves):
        scored = [(self.mvv_lva(board, m), m) for m in moves]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]
