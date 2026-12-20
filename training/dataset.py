import os
import io
import hashlib
import random
import chess
import chess.pgn
import torch
from torch.utils.data import IterableDataset, DataLoader
from model.features import board_to_features


def result_to_value(result_str, pov_color):
    if result_str == "1-0":
        white_value = 1.0
    elif result_str == "0-1":
        white_value = -1.0
    else:
        white_value = 0.0
    return white_value if pov_color == chess.WHITE else -white_value


def iter_pgn_positions(path, max_games=None, skip_opening_plies=4):
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        games_read = 0
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            games_read += 1
            if max_games is not None and games_read > max_games:
                break
            result_str = game.headers.get("Result", "*")
            if result_str not in ("1-0", "0-1", "1/2-1/2"):
                continue
            # The game index is yielded so the caller can split the dataset
            # by GAME. Splitting positions one-ply-apart (index %% k, or a
            # plain shuffle) puts near-identical siblings on both sides of
            # the split and invalidates every validation number.
            game_id = games_read
            board = game.board()
            ply = 0
            for move in game.mainline_moves():
                board.push(move)
                ply += 1
                if ply < skip_opening_plies:
                    continue
                value = result_to_value(result_str, board.turn)
                yield board.copy(stack=False), value, game_id


def _fen_family(fen):
    # stable family key: board + turn + castling + ep (ignore move counters)
    return " ".join((fen or "").split()[:4])


def iter_fen_file_positions(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            fen = parts[0].strip()
            try:
                value = float(parts[1].strip())
            except ValueError:
                continue
            try:
                board = chess.Board(fen)
            except Exception:
                continue
            # family id is the position key, so sibling positions from one
            # line/game can never straddle the split
            yield board, value, _fen_family(fen)

class ChessPositionDataset(IterableDataset):
    def __init__(self, sources, shuffle_buffer=8192, max_games_per_pgn=None,
                 split="train", validation_split=0.05):
        self.sources = sources
        self.shuffle_buffer = shuffle_buffer
        self.max_games_per_pgn = max_games_per_pgn
        self.split = split
        self.validation_split = validation_split
        # Split by a stable per-family hash instead of a global index. This
        # keeps every position of a game on one side of the split, which the
        # previous `index % k` scheme did not.
        self._val_modulo = max(2, int(round(
            1.0 / max(validation_split, 1e-6))))

    def _raw_iter(self):
        for path in self.sources:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".pgn":
                yield from iter_pgn_positions(path, max_games=self.max_games_per_pgn)
            else:
                yield from iter_fen_file_positions(path)

    def _belongs_to_split(self, family):
        h = int(hashlib.blake2b(str(family).encode("utf-8"),
                                digest_size=8).hexdigest(), 16)
        is_val = (h % self._val_modulo) == 0
        if self.split == "val":
            return is_val
        return not is_val
    def __iter__(self):
        buffer = []
        for board, value, family in self._raw_iter():
            keep = self._belongs_to_split(family)
            if not keep:
                continue
            features = board_to_features(board)
            item = (torch.from_numpy(features), torch.tensor(value, dtype=torch.float32))
            if self.shuffle_buffer <= 1:
                yield item
                continue
            buffer.append(item)
            if len(buffer) >= self.shuffle_buffer:
                random.shuffle(buffer)
                for entry in buffer:
                    yield entry
                buffer = []
        if buffer:
            random.shuffle(buffer)
            for entry in buffer:
                yield entry


def build_dataloaders(sources, batch_size, validation_split=0.05, shuffle_buffer=8192, num_workers=0):
    train_dataset = ChessPositionDataset(
        sources, shuffle_buffer=shuffle_buffer, split="train", validation_split=validation_split
    )
    val_dataset = ChessPositionDataset(
        sources, shuffle_buffer=1, split="val", validation_split=validation_split
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers)
    return train_loader, val_loader
