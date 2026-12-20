import chess
import numpy as np
import torch

PIECE_TO_INDEX = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}

FEATURE_DIM = 12 * 64 + 4 + 1 + 8 + 64 + 64

def _mirror_square(square):
    return chess.square(chess.square_file(square), 7 - chess.square_rank(square))

def board_to_features(board):
    features = np.zeros(FEATURE_DIM, dtype=np.float32)
    stm = board.turn
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue
        sq = square if stm == chess.WHITE else _mirror_square(square)
        color = piece.color if stm == chess.WHITE else (not piece.color)
        idx = PIECE_TO_INDEX[(piece.piece_type, color)]
        features[idx * 64 + sq] = 1.0
    offset = 12 * 64
    features[offset + 0] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    features[offset + 1] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    features[offset + 2] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    features[offset + 3] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    offset += 4
    features[offset] = 1.0 if stm == chess.WHITE else 0.0
    offset += 1
    if board.ep_square is not None:
        ep_file = chess.square_file(board.ep_square)
        features[offset + ep_file] = 1.0
    offset += 8
    white_king = board.king(chess.WHITE)
    black_king = board.king(chess.BLACK)
    if white_king is not None:
        wk = white_king if stm == chess.WHITE else _mirror_square(white_king)
        features[offset + wk] = 1.0
    offset += 64
    if black_king is not None:
        bk = black_king if stm == chess.WHITE else _mirror_square(black_king)
        features[offset + bk] = 1.0
    return features

def board_to_tensor(board, device="cpu", dtype=torch.float32):
    feats = board_to_features(board)
    return torch.from_numpy(feats).to(device=device, dtype=dtype)

def batch_boards_to_tensor(boards, device="cpu", dtype=torch.float32):
    arr = np.stack([board_to_features(b) for b in boards], axis=0)
    return torch.from_numpy(arr).to(device=device, dtype=dtype)
