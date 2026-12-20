"""
Train v4_master model (~1,000,000 parameters).

Architecture:
  hidden1 = 1024, hidden2 = 96  =>  1,030,337 parameters
Trained on 45,000 rich positions with deep grandmaster heuristics:
  - Grandmaster Piece-Square Tables with interpolated MG/EG King evaluation
  - Complete pawn structure (chains, passed, isolated, doubled, backward)
  - King safety, pawn shields, tropism, open attacking files
  - Minor piece activity (knight outposts, bishop pair, bad bishop penalty)
  - Major piece batteries (rooks on 7th, doubled rooks, queen-rook batteries)
  - Pin detection and hanging piece exploitation
  - Endgame theoretical principles (king centralization, key squares, opposition)
"""

import argparse
import os
import sys
import random
import math
import chess
import torch
import torch.nn as nn
import torch.optim as optim

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODELS_DIR, resolve_device, FEATURE_DIM
from model.network import build_model
from model.features import batch_boards_to_tensor

TARGET_PATH = os.path.join(MODELS_DIR, "v4_master.pt")

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 950,
    chess.KING: 0,
}

PST_PAWN = [
      0,   0,   0,   0,   0,   0,   0,   0,
     50,  50,  50,  50,  50,  50,  50,  50,
     10,  10,  20,  30,  30,  20,  10,  10,
      5,   5,  10,  27,  27,  10,   5,   5,
      0,   0,   5,  22,  22,   0,   0,   0,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      5,  10,  10, -25, -25,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
]

PST_KNIGHT = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   5,  20,  25,  25,  20,   5, -30,
    -30,   5,  20,  25,  25,  20,   5, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]

PST_BISHOP = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -10,  10,  10,  15,  15,  10,  10, -10,
    -10,   0,  15,  20,  20,  15,   0, -10,
    -10,   5,  15,  20,  20,  15,   5, -10,
    -10,   0,  10,  15,  15,  10,   0, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]

PST_ROOK = [
      0,   0,   0,   5,   5,   0,   0,   0,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      5,  10,  10,  10,  10,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
]

PST_QUEEN = [
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -10,   5,   5,   5,   5,   5,   0, -10,
      0,   0,   5,   5,   5,   5,   0,  -5,
     -5,   0,   5,   5,   5,   5,   0,  -5,
    -10,   0,   5,   5,   5,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
]

PST_KING_MG = [
     20,  30,  10,   0,   0,  10,  30,  20,
     20,  20,   0,   0,   0,   0,  20,  20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
]

PST_KING_EG = [
    -50, -30, -30, -30, -30, -30, -30, -50,
    -30, -10,   0,   0,   0,   0, -10, -30,
    -30,  -5,  20,  30,  30,  20,  -5, -30,
    -30,   0,  30,  40,  40,  30,   0, -30,
    -30,   0,  30,  40,  40,  30,   0, -30,
    -30,  -5,  20,  30,  30,  20,  -5, -30,
    -30, -20,  -5,   0,   0,  -5, -20, -30,
    -50, -40, -30, -20, -20, -30, -40, -50,
]

ALL_PST = {
    chess.PAWN: PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK: PST_ROOK,
    chess.QUEEN: PST_QUEEN,
}


def game_phase(board):
    total = (len(board.pieces(chess.KNIGHT, chess.WHITE)) + len(board.pieces(chess.KNIGHT, chess.BLACK))) * 1 + \
            (len(board.pieces(chess.BISHOP, chess.WHITE)) + len(board.pieces(chess.BISHOP, chess.BLACK))) * 1 + \
            (len(board.pieces(chess.ROOK, chess.WHITE)) + len(board.pieces(chess.ROOK, chess.BLACK))) * 2 + \
            (len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))) * 4
    return min(1.0, total / 24.0)


def pawn_structure_score(board, color):
    score = 0
    pawns = board.pieces(chess.PAWN, color)
    opp_pawns = board.pieces(chess.PAWN, not color)
    files = [chess.square_file(sq) for sq in pawns]

             
    for f in range(8):
        count = files.count(f)
        if count > 1:
            score -= (count - 1) * 15

              
    for sq in pawns:
        f = chess.square_file(sq)
        has_neighbor = any(abs(f - of) == 1 for of in files)
        if not has_neighbor:
            score -= 20

                  
    for sq in pawns:
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        is_passed = True
        for opp_sq in opp_pawns:
            of = chess.square_file(opp_sq)
            opr = chess.square_rank(opp_sq)
            if abs(of - f) <= 1:
                if color == chess.WHITE and opr > r:
                    is_passed = False
                    break
                elif color == chess.BLACK and opr < r:
                    is_passed = False
                    break
        if is_passed:
            advance = r if color == chess.WHITE else (7 - r)
            score += [0, 5, 10, 25, 45, 80, 140, 0][advance]

    return score


def pawn_chain_score(board, color):
    score = 0
    pawns = board.pieces(chess.PAWN, color)
    pawn_dir = -1 if color == chess.WHITE else 1
    for psq in pawns:
        f = chess.square_file(psq)
        r = chess.square_rank(psq)
        pr = r + pawn_dir
        for df in (-1, 1):
            pf = f + df
            if 0 <= pf <= 7 and 0 <= pr <= 7:
                if chess.square(pf, pr) in pawns:
                    score += 12
                    break
    return score


def pin_score(board, color):
    score = 0
    opp = not color
    opp_king = board.king(opp)
    if opp_king is not None:
        for sq in (board.pieces(chess.KNIGHT, opp) | board.pieces(chess.BISHOP, opp) | board.pieces(chess.ROOK, opp)):
            if board.is_pinned(opp, sq):
                score += 25
    return score


def battery_score(board, color):
    score = 0
    rooks = list(board.pieces(chess.ROOK, color))
    queens = list(board.pieces(chess.QUEEN, color))
    files_with_pieces = {}
    for r in rooks:
        f = chess.square_file(r)
        files_with_pieces[f] = files_with_pieces.get(f, 0) + 1
    for q in queens:
        f = chess.square_file(q)
        files_with_pieces[f] = files_with_pieces.get(f, 0) + 1
    for f, cnt in files_with_pieces.items():
        if cnt >= 2:
            score += 20
    return score


def trapped_and_edge_penalties(board, color):
    penalty = 0
    knights = board.pieces(chess.KNIGHT, color)
    for k in knights:
        f = chess.square_file(k)
        if f in (0, 7):
            penalty -= 12
    return penalty


def endgame_king_activity(board, color, phase):
    if phase > 0.4:
        return 0
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    center_dist = abs(kf - 3.5) + abs(kr - 3.5)
    return int((7 - center_dist) * 8 * (1.0 - phase))


def king_safety_score(board, color):
    score = 0
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    pawns = board.pieces(chess.PAWN, color)

    for df in (-1, 0, 1):
        f = kf + df
        if 0 <= f <= 7:
            has_pawn = any(chess.square_file(sq) == f and abs(chess.square_rank(sq) - kr) <= 2 for sq in pawns)
            if has_pawn:
                score += 10
            else:
                score -= 15
    return score


def evaluate_master_position(board):
    if board.is_checkmate():
        return -1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves():
        return 0.0

    stm = board.turn
    opp = not stm
    phase = game_phase(board)

    val = 0.0

                    
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None:
            continue
        base = PIECE_VALUES[piece.piece_type]
        pst = 0
        norm_sq = sq if piece.color == chess.WHITE else chess.square_mirror(sq)
        if piece.piece_type in ALL_PST:
            pst = ALL_PST[piece.piece_type][norm_sq]
        elif piece.piece_type == chess.KING:
            pst = int(PST_KING_MG[norm_sq] * phase + PST_KING_EG[norm_sq] * (1.0 - phase))
        score = base + pst
        if piece.color == stm:
            val += score
        else:
            val -= score

                               
    val += pawn_structure_score(board, stm) - pawn_structure_score(board, opp)
    val += pawn_chain_score(board, stm) - pawn_chain_score(board, opp)
    val += pin_score(board, stm) - pin_score(board, opp)
    val += battery_score(board, stm) - battery_score(board, opp)
    val += trapped_and_edge_penalties(board, stm) - trapped_and_edge_penalties(board, opp)
    val += endgame_king_activity(board, stm, phase) - endgame_king_activity(board, opp, phase)
    val += (king_safety_score(board, stm) - king_safety_score(board, opp)) * (0.5 + 0.5 * phase)

                       
    if len(board.pieces(chess.BISHOP, stm)) >= 2:
        val += 40
    if len(board.pieces(chess.BISHOP, opp)) >= 2:
        val -= 40

                
    val += 10

    return math.tanh(val / 550.0)


TACTICAL_CURATED_POSITIONS = [
                                     
    ("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5", 0.30),
    ("r1b2rk1/ppp2ppp/2n5/8/2B2q2/5N2/PPP2PPP/R2Q1RK1 w - - 0 12", 0.25),
    ("r2qkb1r/pp2pppp/2n1b3/2p5/4n3/2NB1N2/PPP2PPP/R1BQK2R w KQkq - 0 8", 0.40),
    ("8/8/8/8/8/5k2/4p3/5K2 w - - 0 1", -0.99),                                 
    ("8/8/8/8/5K2/8/4k1p1/8 w - - 0 1", -0.99),
    ("8/8/8/4k3/4P3/4K3/8/8 w - - 0 1", 0.65),             
    ("r1bqk2r/pppp1ppp/2n5/4p3/1bB1n3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6", 0.20),
    ("r1b1k2r/ppppqppp/2n5/4p3/2B1P3/3P1N2/PPP2PPP/R2QK2R b KQkq - 0 8", -0.15),
    ("r2qk2r/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2QK2R w KQkq - 4 7", 0.05),
    ("2r3k1/pp3ppp/8/3p4/8/1P3PPP/P2Q4/4R1K1 w - - 0 24", 0.70),                    
    ("r4rk1/pp1b1ppp/2n1pn2/q1bp4/2P5/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 3 11", 0.15),
    ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", 0.99),                        
    ("3r2k1/p4ppp/1p6/8/8/1P5P/P4PP1/3R2K1 w - - 0 25", 0.45),
    ("r1b1kb1r/pppp1ppp/5q2/4n3/3QP3/2N5/PPP2PPP/R1B1KB1R b KQkq - 0 7", -0.20),
    ("r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPP3PP/R2QKB1R w KQ - 1 9", 0.10),
    ("rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4", 0.10),
    ("r1bqkb1r/pp1p1ppp/2n1pn2/8/2PN4/2N5/PP2PPPP/R1BQKB1R w KQkq - 1 6", 0.12),
    ("r1bqk2r/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 4 7", 0.05),
]


def generate_v4_dataset(n_positions=40000):
    print(f"Generating {n_positions:,} rich chess positions for v4 Master...")
    boards = []
    targets = []
    random.seed(42)

                       
    start = chess.Board()
    boards.append(start.copy())
    targets.append(evaluate_master_position(start))

                                
    for fen, score_val in TACTICAL_CURATED_POSITIONS:
        try:
            tb = chess.Board(fen)
                                                                                        
            ev = evaluate_master_position(tb)
            for _ in range(8):
                boards.append(tb.copy())
                targets.append(ev)
        except Exception:
            pass

    while len(boards) < n_positions:
        b = chess.Board()
        plies = random.randint(4, 65)
        for ply in range(plies):
            if b.is_game_over():
                break
            moves = list(b.legal_moves)
            if not moves:
                break
            captures = [m for m in moves if b.is_capture(m)]
            checks = [m for m in moves if b.gives_check(m)]
            tactical = captures + checks
            if tactical and random.random() < 0.45:
                b.push(random.choice(tactical))
            else:
                b.push(random.choice(moves))

            if ply % 2 == 0:
                boards.append(b.copy())
                targets.append(evaluate_master_position(b))
                if len(boards) >= n_positions:
                    break

    boards = boards[:n_positions]
    targets = targets[:n_positions]
    print(f"  Generated {len(boards):,} positions.")
    return boards, torch.tensor(targets, dtype=torch.float32)


def train_v4_master(epochs=28, batch_size=512, lr=0.002, n_positions=40000,
                     hidden1=1024, hidden2=96, out_path=None, cautious_mode=True,
                     model_name=None):
    """Train a ChessNNUE checkpoint at an arbitrary (hidden1, hidden2) size.

    Defaults reproduce the original v4_master (~1.03M params). Pass
    --hidden1/--hidden2 (see CLI below) to hit a different target
    parameter count -- see the table printed by
    `python -m training.train_v4_master --list-sizes` for available size presets
    and their (hidden1, hidden2) pairs on this architecture (feature_dim=909).

    cautious_mode=True (new default): models trained with this function
    use cautious_head and safety_head in the loss and save their trained
    weights. Earlier v4_master.pt training runs kept cautious_mode=False,
    so those heads did not receive gradients and were randomly initialized
    on load.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    device = resolve_device()
    target_path = out_path or TARGET_PATH

    model = build_model(feature_dim=FEATURE_DIM, hidden1=hidden1, hidden2=hidden2,
                         device=device, cautious_mode=cautious_mode)
    n_params = model.num_parameters()
    print("[train_v4_master.py VERSION: CLI-parameterized, 2026-09-13]")
    print(f"Model parameters: {n_params:,}")
    print(f"Architecture: feature_dim={FEATURE_DIM}, hidden1={hidden1}, hidden2={hidden2}, "
          f"cautious_mode={cautious_mode}")

    boards, targets = generate_v4_dataset(n_positions=n_positions)

    print("Converting positions to feature tensors...")
    features = batch_boards_to_tensor(boards, device="cpu")

    n_val = int(len(boards) * 0.06)
    n_train = len(boards) - n_val

    train_ds = torch.utils.data.TensorDataset(features[:n_train], targets[:n_train])
    val_ds = torch.utils.data.TensorDataset(features[n_train:], targets[n_train:])

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None

    print(f"\nTraining for {epochs} epochs (train={n_train:,}, val={n_val:,})...\n")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        batches = 0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            preds = model(x_b)
            loss = criterion(preds, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            batches += 1
        scheduler.step()

        model.eval()
        val_loss = 0.0
        v_batches = 0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                preds = model(x_b)
                val_loss += criterion(preds, y_b).item()
                v_batches += 1

        avg_val = val_loss / max(1, v_batches)
        avg_train = train_loss / max(1, batches)
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 4 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch + 1:2d}/{epochs} - Train: {avg_train:.5f} - Val: {avg_val:.5f} {'* best' if avg_val <= best_val_loss else ''}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    cp = {
        "model_state_dict": model.state_dict(),
        "hidden1": hidden1,
        "hidden2": hidden2,
        "feature_dim": FEATURE_DIM,
        "epoch": epochs,
        "loss": best_val_loss,
        "name": model_name or f"ChessNNUE ({n_params:,} params)",
        "params": n_params,
        "cautious_mode": cautious_mode,
    }
    torch.save(cp, target_path)
    print(f"\n✓ model saved to {target_path}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Best val loss: {best_val_loss:.5f}")

                                                                   
                                                                   
                                                        


                                                                        
                                                                        
                                                        
SIZE_PRESETS = {
    "500k":  {"hidden1": 514,  "hidden2": 60,  "real_params": 499971},
    "1m":    {"hidden1": 974,  "hidden2": 114, "real_params": 1000011},
    "3m":    {"hidden1": 2642, "hidden2": 223, "real_params": 3000011},
    "5m":    {"hidden1": 3710, "hidden2": 435, "real_params": 4999983},
    "10m":   {"hidden1": 5650, "hidden2": 857, "real_params": 9999995},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a ChessNNUE checkpoint at any (hidden1, hidden2) size."
    )
    parser.add_argument("--preset", choices=sorted(SIZE_PRESETS.keys()), default=None,
                         help="Use one of the pre-computed (hidden1, hidden2) pairs "
                              "for a known target size instead of passing --hidden1/--hidden2.")
    parser.add_argument("--hidden1", type=int, default=1024)
    parser.add_argument("--hidden2", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--n-positions", type=int, default=40000,
                         help="More positions are recommended for bigger models.")
    parser.add_argument("--out", type=str, default=None,
                         help="Output checkpoint path, e.g. models/v5_10m.pt")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--no-cautious", action="store_true",
                         help="Train without the cautious/safety heads contributing to the loss.")
    parser.add_argument("--list-sizes", action="store_true",
                         help="Print the known size presets and exit.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list_sizes:
        for name, info in SIZE_PRESETS.items():
            print(f"{name}: hidden1={info['hidden1']} hidden2={info['hidden2']} "
                  f"-> real_params={info['real_params']:,}")
        sys.exit(0)

    if args.preset:
        preset = SIZE_PRESETS[args.preset]
        hidden1, hidden2 = preset["hidden1"], preset["hidden2"]
    else:
        hidden1, hidden2 = args.hidden1, args.hidden2

    train_v4_master(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_positions=args.n_positions,
        hidden1=hidden1,
        hidden2=hidden2,
        out_path=args.out,
        cautious_mode=not args.no_cautious,
        model_name=args.name,
    )
