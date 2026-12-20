import chess
import chess.polyglot
import weakref

_HISTORY_MASK = (1 << 64) - 1
_HISTORY_MIX_A = 0xBF58476D1CE4E5B9
_HISTORY_MIX_B = 0x94D049BB133111EB


def _mix_history64(value):
    value &= _HISTORY_MASK
    value = ((value ^ (value >> 30)) * _HISTORY_MIX_A) & _HISTORY_MASK
    value = ((value ^ (value >> 27)) * _HISTORY_MIX_B) & _HISTORY_MASK
    return (value ^ (value >> 31)) & _HISTORY_MASK


EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2


class TTEntry:
    __slots__ = ("key", "depth", "score", "flag", "move", "age")

    def __init__(self, key, depth, score, flag, move, age):
        self.key = key
        self.depth = depth
        self.score = score
        self.flag = flag
        self.move = move
        self.age = age


class TranspositionTable:
    def __init__(self, size_mb=128, entry_bytes=24):
        self.entry_bytes = entry_bytes
        self.capacity = max(1, (size_mb * 1024 * 1024) // entry_bytes)
        self.table = {}
        self.age = 0
        self.hits = 0
        self.stores = 0
        self._history_contexts = weakref.WeakKeyDictionary()

    def __len__(self):
        return len(self.table)

    def usage(self) -> float:
        return len(self.table) / max(1, self.capacity)

    def clear(self):
        self.table.clear()
        self._history_contexts.clear()
        self.age = 0

    def new_search(self):
        self.age += 1

    def zobrist(self, board):
        ep_code = 0 if board.ep_square is None else int(board.ep_square) + 1
        halfmove = min(int(board.halfmove_clock), 150)
        return (chess.polyglot.zobrist_hash(board) << 15) | (ep_code << 8) | halfmove

    def search_key(self, board, position_key=None):
        if position_key is None:
            position_hash = chess.polyglot.zobrist_hash(board)
            ep_code = 0 if board.ep_square is None else int(board.ep_square) + 1
            halfmove = min(int(board.halfmove_clock), 150)
            position_key = (position_hash << 15) | (ep_code << 8) | halfmove
        else:
            position_hash = int(position_key) >> 15
        if not board.move_stack:
            return position_key

        marker = board._stack[-1]
        context = self._history_contexts.get(marker)
        if context is None or context[2] != position_hash:
            parent_marker = board._stack[-2] if len(board._stack) > 1 else None
            parent_context = (self._history_contexts.get(parent_marker)
                              if parent_marker is not None else None)
            move = board.peek()
            if parent_context is not None:
                previous_board = type(board)(None, chess960=board.chess960)
                marker.restore(previous_board)
                irreversible = (
                    move != chess.Move.null()
                    and previous_board.is_irreversible(move))
                if irreversible:
                    context = ({}, 0, position_hash, False)
                else:
                    parent_counts, parent_history, parent_position, parent_null = parent_context
                    counts = parent_counts.copy()
                    old_count = counts.get(parent_position, 0)
                    history = parent_history
                    if old_count:
                        history ^= _mix_history64(
                            parent_position ^ (old_count * 0x9E3779B97F4A7C15))
                    new_count = min(4, old_count + 1)
                    counts[parent_position] = new_count
                    history ^= _mix_history64(
                        parent_position ^ (new_count * 0x9E3779B97F4A7C15))
                    context = (
                        counts,
                        history & _HISTORY_MASK,
                        position_hash,
                        parent_null or move == chess.Move.null())
            else:
                cursor = type(board)(None, chess960=board.chess960)
                counts = {}
                null_move_seen = False
                for index in range(len(board.move_stack) - 1, -1, -1):
                    historical_move = board.move_stack[index]
                    board._stack[index].restore(cursor)
                    if historical_move == chess.Move.null():
                        null_move_seen = True
                    if (historical_move != chess.Move.null()
                            and cursor.is_irreversible(historical_move)):
                        break
                    repetition_key = chess.polyglot.zobrist_hash(cursor)
                    counts[repetition_key] = min(
                        4, counts.get(repetition_key, 0) + 1)
                history = 0
                for repetition_key, count in counts.items():
                    history ^= _mix_history64(
                        repetition_key ^ (count * 0x9E3779B97F4A7C15))
                context = (
                    counts,
                    history & _HISTORY_MASK,
                    position_hash,
                    null_move_seen)
            self._history_contexts[marker] = context

        _counts, history, _current_position, null_move_seen = context
        if not history and not null_move_seen:
            return position_key
        return (position_key << 65) | (history << 1) | int(null_move_seen)

    def evaluation_key(self, board):
        ep_code = 0 if board.ep_square is None else int(board.ep_square) + 1
        return (chess.polyglot.zobrist_hash(board) << 7) | ep_code

    def probe(self, key):
        entry = self.table.get(key)
        if entry is not None:
            self.hits += 1
        return entry

    def store(self, key, depth, score, flag, move):
        existing = self.table.get(key)
        # Replace policy: deeper wins for current age; always replace
        # stale-age entries so new searches refresh the table.
        if existing is not None and existing.age == self.age \
                and existing.depth > depth:
            return
        if len(self.table) >= self.capacity and key not in self.table:
            self._evict()
        self.table[key] = TTEntry(key, depth, score, flag, move, self.age)
        self.stores += 1

    def _evict(self):
        evict_count = max(1, self.capacity // 64)
        keys_to_delete = [k for k, _ in zip(self.table, range(evict_count))]
        for k in keys_to_delete:
            self.table.pop(k, None)
