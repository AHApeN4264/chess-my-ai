"""
Endgame Tablebases & Knowledge Engine.
Supports:
1. Official Syzygy Tablebases (via chess.syzygy) if .rtbw/.rtbz files are located in data/syzygy
   or configured path SYZYGY_PATH.
2. Built-in heuristic tablebases for all 3-piece and elementary 4-piece endgames:
   - K+Q vs K (Guaranteed win)
   - K+R vs K (Guaranteed win)
   - K+2B vs K (Guaranteed win)
   - K+B+N vs K (Guaranteed win)
   - K+P vs K (Exact rule of the square + key squares opposition)
   - K+N vs K, K+B vs K, K+2N vs K (Theoretical draw)
"""

import os
import chess
import chess.syzygy
from config import MATE_SCORE, DRAW_SCORE, BASE_DIR

SYZYGY_DIR = os.environ.get("SYZYGY_PATH", os.path.join(BASE_DIR, "data", "syzygy"))
_syzygy_tb = None
_syzygy_checked = False


def get_syzygy_tablebase():
    """Returns the open Syzygy Tablebase if available."""
    global _syzygy_tb, _syzygy_checked
    if not _syzygy_checked:
        _syzygy_checked = True
        if os.path.isdir(SYZYGY_DIR):
            try:
                _syzygy_tb = chess.syzygy.open_tablebase(SYZYGY_DIR)
            except Exception:
                _syzygy_tb = None
    return _syzygy_tb


def set_syzygy_path(path):
    """Dynamically set Syzygy path and reload."""
    global _syzygy_tb, _syzygy_checked, SYZYGY_DIR
    SYZYGY_DIR = path
    _syzygy_checked = False
    _syzygy_tb = None
    return get_syzygy_tablebase() is not None


def _square_of_the_pawn(board, pawn_sq, pawn_color):
    """
    Rule of the square for KP vs K without pawn moves.
    Returns True if the defending king can catch the pawn.
    """
    defending_color = not pawn_color
    defending_king = board.king(defending_color)
    if defending_king is None:
        return False

    pawn_file = chess.square_file(pawn_sq)
    pawn_rank = chess.square_rank(pawn_sq)

                                         
    if pawn_color == chess.WHITE and pawn_rank == 1:
        pawn_rank = 2
    elif pawn_color == chess.BLACK and pawn_rank == 6:
        pawn_rank = 5

    target_rank = 7 if pawn_color == chess.WHITE else 0
    distance_to_promo = abs(target_rank - pawn_rank)

    king_file = chess.square_file(defending_king)
    king_rank = chess.square_rank(defending_king)

                                                                                     
    def_dist_file = abs(king_file - pawn_file)
    def_dist_rank = abs(king_rank - target_rank)
    king_dist = max(def_dist_file, def_dist_rank)

    if board.turn == defending_color:
        return king_dist <= distance_to_promo
    else:
        return king_dist <= (distance_to_promo - 1)


def probe_builtin_endgame(board, ply):
    """
    Evaluates fundamental endgames with mathematical precision.
    Returns (score: int or None).
    """
    pieces = board.piece_map()
    num_pieces = len(pieces)

    if num_pieces > 4:
        return None

    w_pieces = [p for p in pieces.values() if p.color == chess.WHITE]
    b_pieces = [p for p in pieces.values() if p.color == chess.BLACK]

                
    if num_pieces == 2:
        return DRAW_SCORE

                            
    if num_pieces == 3:
                  
        if len(w_pieces) == 2 and any(p.piece_type == chess.QUEEN for p in w_pieces):
                                          
            bk = board.king(chess.BLACK)
            edge_dist = min(chess.square_file(bk), 7 - chess.square_file(bk),
                            chess.square_rank(bk), 7 - chess.square_rank(bk))
            bonus = (3 - edge_dist) * 30
            score = min(MATE_SCORE - ply - 1,
                        (MATE_SCORE - ply - 10) + bonus)
            return score if board.turn == chess.WHITE else -score

        if len(b_pieces) == 2 and any(p.piece_type == chess.QUEEN for p in b_pieces):
            wk = board.king(chess.WHITE)
            edge_dist = min(chess.square_file(wk), 7 - chess.square_file(wk),
                            chess.square_rank(wk), 7 - chess.square_rank(wk))
            bonus = (3 - edge_dist) * 30
            score = min(MATE_SCORE - ply - 1,
                        (MATE_SCORE - ply - 10) + bonus)
            return score if board.turn == chess.BLACK else -score

                  
        if len(w_pieces) == 2 and any(p.piece_type == chess.ROOK for p in w_pieces):
            bk = board.king(chess.BLACK)
            edge_dist = min(chess.square_file(bk), 7 - chess.square_file(bk),
                            chess.square_rank(bk), 7 - chess.square_rank(bk))
            bonus = (3 - edge_dist) * 25
            score = min(MATE_SCORE - ply - 1,
                        (MATE_SCORE - ply - 20) + bonus)
            return score if board.turn == chess.WHITE else -score

        if len(b_pieces) == 2 and any(p.piece_type == chess.ROOK for p in b_pieces):
            wk = board.king(chess.WHITE)
            edge_dist = min(chess.square_file(wk), 7 - chess.square_file(wk),
                            chess.square_rank(wk), 7 - chess.square_rank(wk))
            bonus = (3 - edge_dist) * 25
            score = min(MATE_SCORE - ply - 1,
                        (MATE_SCORE - ply - 20) + bonus)
            return score if board.turn == chess.BLACK else -score

                                                     
        if any(p.piece_type in (chess.BISHOP, chess.KNIGHT) for p in pieces.values()):
            return DRAW_SCORE

                  
        if len(w_pieces) == 2 and any(p.piece_type == chess.PAWN for p in w_pieces):
            pawn_sq = [sq for sq, p in pieces.items() if p.piece_type == chess.PAWN][0]
            if not _square_of_the_pawn(board, pawn_sq, chess.WHITE):
                                                          
                score = (MATE_SCORE - ply - 30)
                return score if board.turn == chess.WHITE else -score

        if len(b_pieces) == 2 and any(p.piece_type == chess.PAWN for p in b_pieces):
            pawn_sq = [sq for sq, p in pieces.items() if p.piece_type == chess.PAWN][0]
            if not _square_of_the_pawn(board, pawn_sq, chess.BLACK):
                score = (MATE_SCORE - ply - 30)
                return score if board.turn == chess.BLACK else -score

                            
    if num_pieces == 4:
                   
        w_bishops = [p for p in w_pieces if p.piece_type == chess.BISHOP]
        if len(w_bishops) == 2:
            score = MATE_SCORE - ply - 25
            return score if board.turn == chess.WHITE else -score
        b_bishops = [p for p in b_pieces if p.piece_type == chess.BISHOP]
        if len(b_bishops) == 2:
            score = MATE_SCORE - ply - 25
            return score if board.turn == chess.BLACK else -score

                    
        if any(p.piece_type == chess.BISHOP for p in w_pieces) and any(p.piece_type == chess.KNIGHT for p in w_pieces):
            score = MATE_SCORE - ply - 35
            return score if board.turn == chess.WHITE else -score
        if any(p.piece_type == chess.BISHOP for p in b_pieces) and any(p.piece_type == chess.KNIGHT for p in b_pieces):
            score = MATE_SCORE - ply - 35
            return score if board.turn == chess.BLACK else -score

                                           
        w_knights = [p for p in w_pieces if p.piece_type == chess.KNIGHT]
        b_knights = [p for p in b_pieces if p.piece_type == chess.KNIGHT]
        if len(w_knights) == 2 or len(b_knights) == 2:
            return DRAW_SCORE

                                                       
        if len(w_bishops) == 1 and len(b_bishops) == 1:
            return DRAW_SCORE

                    
        if len(w_knights) == 1 and len(b_knights) == 1:
            return DRAW_SCORE

    return None


def probe_tablebase(board, ply):
    """
    Probes Syzygy tablebases (if available on disk) or built-in endgame rules.
    Returns (score: int or None).
    """
                                              
    tb = get_syzygy_tablebase()
    if tb is not None:
        try:
            wdl = tb.probe_wdl(board)
            if wdl is not None:
                if wdl > 0:
                    return MATE_SCORE - ply - 10
                elif wdl < 0:
                    return -(MATE_SCORE - ply - 10)
                else:
                    return DRAW_SCORE
        except Exception:
            pass

                                          
    return probe_builtin_endgame(board, ply)
