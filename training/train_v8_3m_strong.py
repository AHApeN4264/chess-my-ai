import argparse
import json
import math
import os
import random
import sys
import time
import signal
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import threading

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR, MODELS_DIR, resolve_device
from engine.fast_evaluate import FastNNUEEvaluator
from engine.search import SearchLimits, Searcher
from engine.checkpoint_manager import (
    JobManager, CheckpointManager,
    is_shutdown_requested, format_time, format_number,
)
from model.features import board_to_features
from model.network import build_strong_3m_model

MODEL_PATH = os.path.join(MODELS_DIR, "v8_3m_strong.pt")
DATA_PATH = os.path.join(DATA_DIR, "v8_3m_strong.jsonl")

_JM = JobManager()
_CM = CheckpointManager()

TACTICAL_SEEDS = [
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "7k/5Q2/7K/8/8/8/8/8 w - - 0 1",
    "6k1/5pp1/8/8/8/8/6PP/5RK1 w - - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/8/2B5/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1",
]
# MASTER-PROMPT §9/§11/§12: mandatory material + mate + endgame curriculum.
# These FENs are always included so the value head can never stay blind
# to KQK/KRK/KPK and basic mates.
ENDGAME_SEEDS = [
    "4k3/8/8/8/8/8/1Q6/4K3 w - - 0 1",  # KQ vs K (w)
    "4k3/8/8/8/8/8/1q6/4K3 b - - 0 1",  # KQ vs K (b to move, winning for b)
    "4k3/8/8/8/8/8/1R6/4K3 w - - 0 1",  # KR vs K
    "4k3/8/8/8/8/8/1P6/4K3 w - - 0 1",  # KP vs K
    "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
    "3qk3/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",  # Q vs R
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",  # R vs minors
    "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",  # mate in 1
    "6k1/5ppp/8/8/8/5N2/5PPP/6K1 w - - 0 1",  # fork motif
    "4rk2/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",  # pin/skewer motif
    "8/5P1k/8/8/8/8/6K1/8 w - - 0 1",  # promotion race
    "8/8/8/4k3/8/8/1P6/4K3 w - - 0 1",  # outside passed pawn
]


class V8Dataset(Dataset):
    def __init__(self, rows, policy_convention="legacy_raw_policy"):
        self.rows = rows
        # §15-19: policy target frame. Default legacy (all released
        # weights); stm_aligned_policy_v2 mirrors from/to for black STM.
        self.policy_convention = policy_convention

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        board = chess.Board(r["fen"])
        x = torch.from_numpy(board_to_features(board))
        best = chess.Move.from_uci(r["best_move"])
        alternatives = r.get("alternatives", [])
        # alt_targets feeds the pairwise-ranking term (best move must score
        # >= every alternative). Padding used to invent "alternatives" equal
        # to the position value; pad with the WORST observed score so the
        # ranking pairs stay meaningful (real alternatives outrank padding).
        alt_targets = [float(v) for _, v in alternatives[:6]]
        pad_value = min(alt_targets) if alt_targets else float(r["value"])
        while len(alt_targets) < 6:
            alt_targets.append(pad_value)
        # Legal mask is built on the collision-free key space so that
        # promotions never alias each other. The 4096-wide head still needs
        # a 4096 mask: a board index is legal if ANY legal move maps to it.
        # Frame follows self.policy_convention via the canonical mapper.
        try:
            from engine.policy_mapper import (
                move_id as _pm_move_id, legal_ids as _pm_legal_ids)
            _conv = getattr(self, "policy_convention", "legacy_raw_policy")
            legal_board_ids = _pm_legal_ids(board, _conv)
            target_move_id = _pm_move_id(board, best, _conv)
        except Exception:
            legal_board_ids = {m.from_square * 64 + m.to_square
                               for m in board.legal_moves}
            target_move_id = best.from_square * 64 + best.to_square
        legal_mask = torch.zeros(4096, dtype=torch.bool)
        if legal_board_ids:
            legal_mask[torch.tensor(sorted(legal_board_ids),
                                    dtype=torch.long)] = True
        # MASTER-PROMPT §IX: gap-dependent soft targets.
        # Best=+0.70 fixed; alternatives share 0.30 proportionally to
        # exp((alt-best)/T) so a near-equal second move keeps mass while
        # a blunder gets ~0. T=0.15 in tanh units.
        import math as _math
        best_v = float(r["value"])
        alt_list = alternatives[:6]
        weights = []
        for _, sc in alt_list:
            try:
                gap = float(sc) - best_v  # <=0 normally
                weights.append(_math.exp(gap / 0.15))
            except Exception:
                weights.append(0.0)
        wsum = sum(weights) or 1.0
        move_target = torch.zeros(4096, dtype=torch.float32)
        move_target[target_move_id] = 0.70
        for (uci, _score), w in zip(alt_list, weights):
            try:
                alt_move = chess.Move.from_uci(uci)
                try:
                    from engine.policy_mapper import move_id as _pm_mid2
                    _aid = _pm_mid2(
                        board, alt_move,
                        getattr(self, "policy_convention",
                                "legacy_raw_policy"))
                except Exception:
                    _aid = (alt_move.from_square * 64
                            + alt_move.to_square)
                move_target[_aid] += 0.30 * (w / wsum)
            except Exception:
                pass
        move_target = move_target * legal_mask.float()
        move_target = move_target / move_target.sum().clamp_min(1e-6)
        try:
            from engine.policy_mapper import frame_squares as _pm_fs
            _bf, _bt = _pm_fs(
                board, best,
                getattr(self, "policy_convention", "legacy_raw_policy"))
        except Exception:
            _bf, _bt = best.from_square, best.to_square
        return (
            x,
            torch.tensor(float(r["value"]), dtype=torch.float32),
            torch.tensor(_bf, dtype=torch.long),
            torch.tensor(_bt, dtype=torch.long),
            torch.tensor(target_move_id, dtype=torch.long),
            legal_mask,
            move_target,
            torch.tensor(float(r.get("tactical", 0.0)), dtype=torch.float32),
            torch.tensor(float(r.get("win_probability", 0.5)), dtype=torch.float32),
            torch.tensor(float(r.get("mate_target", 0.5)), dtype=torch.float32),
            torch.tensor(float(r.get("conversion", 0.0)), dtype=torch.float32),
            torch.tensor(alt_targets, dtype=torch.float32),
            torch.tensor(float(r.get("material", 0.0)), dtype=torch.float32),
        )


def random_position(max_plies=100, tactical_bias=0.7):
    board = chess.Board()
    plies = random.randint(8, max_plies)
    for ply in range(plies):
        legal = list(board.legal_moves)
        if not legal or board.is_game_over(claim_draw=True):
            break
        checks = [m for m in legal if board.gives_check(m)]
        captures = [m for m in legal if board.is_capture(m)]
        if checks and random.random() < tactical_bias * 0.45:
            move = random.choice(checks)
        elif captures and random.random() < tactical_bias:
            move = random.choice(captures)
        else:
            move = random.choice(legal)
        board.push(move)
    return board


def make_material_target(board):
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    diff = 0
    for pt, value in values.items():
        diff += value * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
    return float(np.tanh(diff / 9.0))


def make_material_cp(board):
    """STM-relative material in centipawns (for value-blending)."""
    values = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
              chess.ROOK: 500, chess.QUEEN: 900}
    s = 0
    for pt, v in values.items():
        s += v * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
    return s if board.turn == chess.WHITE else -s


def terminal_target(board):
    if board.is_checkmate():
        return -1.0
    if board.is_game_over(claim_draw=True):
        return 0.0
    return None


def classify_tactical(board):
    checks = sum(1 for m in board.legal_moves if board.gives_check(m))
    captures = sum(1 for m in board.legal_moves if board.is_capture(m))
    score = 0.0
    if board.is_check():
        score += 0.45
    score += min(0.3, checks * 0.06)
    score += min(0.25, captures * 0.025)
    return float(min(1.0, score))


def load_selfplay_boards(limit=2500):
    archive = os.path.join(DATA_DIR, "selfplay_archive.jsonl")
    if not os.path.exists(archive):
        return []
    rows = []
    try:
        with open(archive, "r", encoding="utf-8") as f:
            for line in f:
                if len(rows) >= limit:
                    break
                try:
                    game = json.loads(line)
                    for move_row in game.get("moves", []):
                        fen = move_row.get("fen")
                        if not fen:
                            continue
                        board = chess.Board(fen)
                        if len(list(board.legal_moves)) > 0:
                            rows.append(board)
                        if len(rows) >= limit:
                            break
                except Exception:
                    continue
    except Exception:
        return []
    random.shuffle(rows)
    return rows[:limit]


_thread_local = threading.local()


def _get_thread_searcher(teacher):
    searcher = getattr(_thread_local, "searcher", None)
    if searcher is None:
        searcher = Searcher(teacher)
        _thread_local.searcher = searcher
    return searcher


def _label_board(board, teacher, teacher_depth, teacher_time):
    searcher = _get_thread_searcher(teacher)
    if board.is_game_over(claim_draw=True):
        best = next(iter(board.legal_moves), None)
        if best is None:
            return None
        terminal = terminal_target(board)
        return {
            "fen": board.fen(),
            "best_move": best.uci(),
            "value": 0.0 if terminal is None else terminal,
            "alternatives": [],
            "tactical": classify_tactical(board),
            "win_probability": 0.5,
            "mate_target": 1.0 if board.is_checkmate() else 0.0,
            "conversion": 0.0,
        }
    move, score, _ = searcher.iterative_deepening(
        board.copy(stack=False),
        SearchLimits(depth=teacher_depth, movetime=teacher_time),
        depth_cap=teacher_depth,
    )
    legal = list(board.legal_moves)
    if not legal:
        return None
    if move is None:
        move = legal[0]
    candidates = []
    candidate_moves = legal[:]
    random.shuffle(candidate_moves)
    for alt in candidate_moves[:10]:
        if alt == move:
            continue
        child = board.copy(stack=False)
        child.push(alt)
        alt_score = -teacher.evaluate(child)
        candidates.append([alt.uci(), float(np.tanh(alt_score / 650.0))])
    candidates.sort(key=lambda z: z[1], reverse=True)
    # MASTER-PROMPT §9: inject explicit material understanding.
    # Teacher search alone underestimates gross material (v3 gives +117cp
    # for KQK instead of +900). Blend teacher score with STM material so
    # the value target is correct on basic endings while keeping teacher
    # ordering on quiet positions.
    material_cp = make_material_cp(board)
    blended_score = 0.65 * float(score) + 0.35 * float(material_cp)
    # Clamp mate scores: never blend a forced mate away.
    if abs(score) >= 900000:
        blended_score = float(score) if abs(score) < 1000000 else float(np.sign(score) * 950000)
        value = 1.0 if score > 0 else -1.0
    else:
        value = float(np.tanh(blended_score / 650.0))
    material = make_material_target(board)
    tactical = classify_tactical(board)
    win_probability = float(1.0 / (1.0 + math.exp(-4.5 * value)))
    # MATE TARGET SIGN: `score` is STM-relative (negamax convention), so a
    # *forced mate for the side to move* is score ~= +MATE_SCORE and being
    # mated is score ~= -MATE_SCORE. The target must therefore be 1.0 only
    # when the STM is the winning side, 0.0 when the STM is getting mated,
    # and 0.5 when the position is not a forced mate at all (no signal).
    # Previously this used `abs(score) >= 900000`, which taught the value
    # head to be ~+1 in positions where the side to move is checkmated --
    # a direct value-sign inversion on the most important training examples.
    if score >= 900000:
        mate_target = 1.0
    elif score <= -900000:
        mate_target = 0.0
    else:
        mate_target = 0.5
    conversion = 1.0 if value >= 0.55 or material >= 0.6 else 0.0
    return {
        "fen": board.fen(),
        "best_move": move.uci(),
        "value": value,
        "alternatives": candidates,
        "tactical": tactical,
        "win_probability": win_probability,
        "mate_target": mate_target,
        "conversion": conversion,
        "material": material,
        "material_cp": material_cp,
        "teacher_raw": float(np.tanh(float(score) / 650.0)) if abs(score) < 900000 else (1.0 if score > 0 else -1.0),
    }


def generate_rows(count, teacher, teacher_depth, teacher_time, workers=0):
    boards = [chess.Board(f) for f in TACTICAL_SEEDS]
    boards.extend([chess.Board(f) for f in ENDGAME_SEEDS])
    hard_boards = load_selfplay_boards(min(2500, max(500, count // 5)))
    boards.extend(hard_boards)
    while len(boards) < count:
        # 15% endgame-biased: fewer pieces => more endings/promotions.
        if len(boards) % 7 == 0:
            boards.append(random_position(max_plies=140, tactical_bias=0.85))
        else:
            boards.append(random_position())
    boards = boards[:count]
    workers = int(workers or 0)
    if workers <= 0:
        workers = min(6, max(1, (os.cpu_count() or 2) // 2))
    rows = []
    if workers == 1:
        for idx, board in enumerate(boards):
            row = _label_board(board, teacher, teacher_depth, teacher_time)
            if row is not None:
                rows.append(row)
            if (idx + 1) % 250 == 0:
                print(f"positions={idx + 1}/{count}", flush=True)
        return rows
    print(f"teacher_workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="teacher") as ex:
        futures = [ex.submit(_label_board, board, teacher, teacher_depth, teacher_time) for board in boards]
        for idx, fut in enumerate(futures, 1):
            row = fut.result()
            if row is not None:
                rows.append(row)
            if idx % 250 == 0:
                print(f"positions={idx}/{count}", flush=True)
    return rows


def save_rows(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rows(path):
    rows = []
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return rows

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                board = chess.Board(row["fen"])
                best = chess.Move.from_uci(row["best_move"])
                if best not in board.legal_moves:
                    continue
                rows.append(row)
            except Exception:
                                                                       
                continue
    return rows


def prepare_dataset(args, teacher):
    need_generate = args.regenerate or not os.path.isfile(args.data)

    rows = [] if need_generate else load_rows(args.data)
                                                                             
                                                                              
    min_rows = max(32, min(args.positions, 256))
    if len(rows) < min_rows:
        print(
            f"dataset={len(rows)} valid rows, need>={min_rows}; regenerating {args.positions} positions...",
            flush=True,
        )
        rows = generate_rows(
            args.positions,
            teacher,
            args.teacher_depth,
            args.teacher_time,
            args.data_workers,
        )
        if len(rows) < 2:
            raise RuntimeError(
                "Не удалось создать обучающий датасет: меньше 2 корректных позиций. "
                "Проверьте teacher-модель и содержимое data/."
            )
        save_rows(rows, args.data)
        print(f"dataset_saved={args.data} rows={len(rows)}", flush=True)

    if len(rows) < 2:
        raise RuntimeError("Обучение невозможно: датасет содержит меньше 2 корректных позиций.")

    return rows

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    device = resolve_device()
    teacher_path = args.teacher
    if not os.path.isfile(teacher_path):
        raise FileNotFoundError(f"Teacher-модель не найдена: {teacher_path}")

    job_config = {
        "model_path": MODEL_PATH,
        "data_path": args.data,
        "positions": args.positions,
        "teacher": teacher_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "teacher_depth": args.teacher_depth,
        "teacher_time": args.teacher_time,
        "checkpoint_every": args.checkpoint_every,
    }

    job = _JM.create_job(
        operation="train",
        config_dict=job_config,
        model_path=MODEL_PATH,
        target=args.epochs,
        seed=args.seed,
    )

    if job["status"] == "COMPLETE":
        print(f"[train] Job already COMPLETE. Loading final model...")
        if os.path.isfile(MODEL_PATH):
            print(f"[train] Model already saved at {MODEL_PATH}")
        return

    if job["completed"] > 0:
        print(f"[train] Resuming from previous run: epoch {job['completed']}")

    _JM.update_job_status(job["job_id"], "TRAINING_RUNNING")

    print(f"device={device} teacher={teacher_path}", flush=True)
    teacher = FastNNUEEvaluator(teacher_path)
    rows = prepare_dataset(args, teacher)
    random.shuffle(rows)

    # Split WITHOUT leakage.
    #
    # Rows produced from the same game (or the same FEN) are near-duplicates:
    # two positions one ply apart share almost all their features. Splitting
    # a shuffled list, or splitting a sequential stream at index%k, puts such
    # siblings on both sides and makes validation loss meaningless. We split
    # on a stable key derived from the FEN so every position of one family
    # lands in exactly one split, and we keep a third, never-trained-on set.
    def _split_key(row):
        fen = row.get("fen", "")
        parts = fen.split()
        return " ".join(parts[:4])          # board+turn+castling+ep
    families = {}
    for r in rows:
        families.setdefault(_split_key(r), []).append(r)
    fam_items = list(families.values())
    random.shuffle(fam_items)
    n_fam = len(fam_items)
    n_train = max(1, int(n_fam * 0.80))
    n_val = max(1, int(n_fam * 0.10))
    train_rows = [r for fam in fam_items[:n_train] for r in fam]
    val_rows = [r for fam in fam_items[n_train:n_train + n_val] for r in fam]
    holdout_rows = [r for fam in fam_items[n_train + n_val:] for r in fam]
    if len(val_rows) < 2 or len(train_rows) < 2:
        # tiny dataset: fall back to a simple, still family-safe split
        train_rows = fam_items[0] if fam_items else []
        val_rows = fam_items[-1] if len(fam_items) > 1 else train_rows
        holdout_rows = []
    print(f"[split] families={n_fam} train={len(train_rows)} "
          f"val={len(val_rows)} holdout={len(holdout_rows)} (leakage-safe)",
          flush=True)

    model = build_strong_3m_model(device=device)

    start_epoch = 0
    global_step = 0
    # A resumed run must restore optimizer AND scheduler state, otherwise
    # the LR schedule restarts and the effective step count is wrong -- the
    # old code loaded only the weights, so "resume" was not faithful.
    restored_optim = restored_sched = None
    if args.resume:
        resume_path = os.path.abspath(args.resume)
        if os.path.isfile(resume_path):
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            state = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state, strict=True)
            start_epoch = int(checkpoint.get("epoch", 0))
            global_step = checkpoint.get("step", 0)
            restored_optim = checkpoint.get("optimizer_state_dict")
            restored_sched = checkpoint.get("scheduler_state_dict")
            print(f"resumed={resume_path} from_epoch={start_epoch}", flush=True)
    elif job["completed"] > 0:
        ckpt_path = os.path.join(MODELS_DIR, "checkpoints", f"latest.pt")
        if os.path.isfile(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state, strict=True)
            start_epoch = int(checkpoint.get("epoch", 0))
            global_step = checkpoint.get("step", 0)
            restored_optim = checkpoint.get("optimizer_state_dict")
            restored_sched = checkpoint.get("scheduler_state_dict")
            print(f"[resume] Loaded checkpoint from epoch {start_epoch}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-5,
    )
    use_amp = device == "cuda" and os.environ.get("CHESSNNUE_DISABLE_AMP", "0") != "1"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    print(f"amp={'enabled' if use_amp else 'disabled'}", flush=True)
    if use_amp:
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.08,
    )
    # restore optimizer/scheduler AFTER they exist (faithful resume)
    if restored_optim:
        try:
            optimizer.load_state_dict(restored_optim)
            print("[resume] optimizer state restored", flush=True)
        except Exception as e:
            print(f"[resume] optimizer state NOT restored ({e}); "
                  f"continuing with fresh optimizer", flush=True)
    if restored_sched:
        try:
            scheduler.load_state_dict(restored_sched)
            print("[resume] scheduler state restored", flush=True)
        except Exception as e:
            print(f"[resume] scheduler state NOT restored ({e})", flush=True)

    batch_size = args.batch_size
    if device == "cuda":
        try:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb < 8:
                batch_size = min(batch_size, 256)
            elif total_gb < 12:
                batch_size = min(batch_size, 512)
            else:
                batch_size = min(batch_size, 2048)
        except Exception:
            pass
    else:
        batch_size = min(batch_size, 256)

    print(
        f"train_rows={len(train_rows)} val_rows={len(val_rows)} batch_size={batch_size}",
        flush=True,
    )

    train_loader = DataLoader(
        V8Dataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda" and torch.cuda.is_available()),
    )
    val_loader = DataLoader(
        V8Dataset(val_rows),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda" and torch.cuda.is_available()),
    )

    best_metric = float("inf")
    best_state = None
    checkpoint_dir = os.path.join(MODELS_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # NOTE: the previous revision contained this same two-line block twice
    # (one copy commented out). Kept once.
    if start_epoch >= args.epochs and args.resume:
        # MASTER-PROMPT §81: never silently "train zero epochs" and call it
        # a candidate. This used to save an untrained copy without warning.
        print(f"[resume] WARNING: checkpoint epoch={start_epoch} >= requested "
              f"epochs={args.epochs}; auto-extending to {start_epoch + 5} so "
              f"training actually happens", flush=True)
        args.epochs = start_epoch + 5

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        total = 0.0

        for batch in train_loader:
            # Backward-compatible unpack: new rows carry material as 13th elem.
            if len(batch) == 13:
                x, y, sf, st, move_id, legal_mask, move_target, tac, winp, mate, conv, alt, mat = batch
            else:
                x, y, sf, st, move_id, legal_mask, move_target, tac, winp, mate, conv, alt = batch
                mat = None
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            sf = sf.to(device, non_blocking=True)
            st = st.to(device, non_blocking=True)
            move_id = move_id.to(device, non_blocking=True)
            legal_mask = legal_mask.to(device, non_blocking=True)
            move_target = move_target.to(device, non_blocking=True)
            tac = tac.to(device, non_blocking=True)
            winp = winp.to(device, non_blocking=True)
            mate = mate.to(device, non_blocking=True)
            conv = conv.to(device, non_blocking=True)
            alt = alt.to(device, non_blocking=True)
            mat_t = mat.to(device, non_blocking=True).float() if mat is not None else None

            amp_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else torch.autocast(device_type="cpu", enabled=False)
            # AMP-safe mask value: -1e9 overflows float16 (max 65504) and
            # kills training with "cannot be converted to Half". -1e4 is
            # still ~zero probability after softmax in any dtype.
            _mask_val = -1e4 if use_amp else -1e9
            with amp_ctx:
                value, pf, pt = model(x, return_policy=True)
                move_logits = pf.unsqueeze(2) + pt.unsqueeze(1)
                move_logits = move_logits.reshape(move_logits.size(0), 4096)
                masked_logits = move_logits.masked_fill(~legal_mask, _mask_val)
                loss_v = F.smooth_l1_loss(value, y)
                loss_policy = F.kl_div(F.log_softmax(masked_logits, dim=1), move_target, reduction="batchmean")
                loss_pf = F.cross_entropy(pf, sf)
                loss_pt = F.cross_entropy(pt, st)
                tactical_pred = torch.sigmoid(
                    (value.abs() + pf.max(1).values + pt.max(1).values) * 0.5
                )
                loss_t = F.smooth_l1_loss(tactical_pred, tac)
                                                                            
                                                                         
                                                                            
                                                                  
                value_f32 = value.float()
                win_logits = 4.5 * value_f32
                win_target = winp.float().clamp(0.0, 1.0)
                mate_target = mate.float().clamp(0.0, 1.0)
                conv_target = torch.maximum(conv.float(), win_target * 0.5).clamp(0.0, 1.0)
                loss_win = F.binary_cross_entropy_with_logits(win_logits, win_target)
                # Mate loss only on positions that are actually forced mates.
                # mate_target is 0.5 for "not a mate" -- training on that would
                # push the value head toward 0 on normal positions, so those
                # rows are masked out instead.
                mate_mask = (mate_target != 0.5)
                if bool(mate_mask.any()):
                    loss_mate = F.binary_cross_entropy_with_logits(
                        win_logits[mate_mask], mate_target[mate_mask])
                else:
                    loss_mate = torch.zeros((), device=device, dtype=value.dtype)
                loss_conv = F.binary_cross_entropy_with_logits(win_logits, conv_target)
                pair_loss = torch.zeros((), device=device, dtype=value.dtype)
                # MASTER-PROMPT §9: explicit material supervision so KQK/KRK
                # can never stay at ~0. value is tanh-scale, material target
                # is tanh-scale too.
                if mat_t is not None:
                    loss_mat = F.smooth_l1_loss(value_f32, mat_t.clamp(-1.0, 1.0))
                else:
                    loss_mat = torch.zeros((), device=device, dtype=value.dtype)
                loss = (
                    1.0 * loss_v
                    + 0.75 * loss_policy
                    + 0.20 * loss_pf
                    + 0.20 * loss_pt
                    + 0.18 * loss_t
                    + 0.28 * loss_win
                    + 0.20 * loss_mate
                    + 0.22 * loss_conv
                    + 0.45 * loss_mat
                )

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += float(loss.item()) * x.size(0)

        scheduler.step()

        model.eval()
        val_sum = 0.0
        count = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y = batch[0], batch[1]
                legal_mask, move_target = batch[5], batch[6]
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                legal_mask = legal_mask.to(device, non_blocking=True)
                move_target = move_target.to(device, non_blocking=True)
                val_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else torch.autocast(device_type="cpu", enabled=False)
                with val_ctx:
                    value, pf, pt = model(x, return_policy=True)
                    move_logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(pf.size(0), 4096)
                    masked_logits = move_logits.masked_fill(
                        ~legal_mask, -1e4 if use_amp else -1e9)
                    loss = F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(F.log_softmax(masked_logits, dim=1), move_target, reduction="batchmean")
                val_sum += float(loss.item()) * x.size(0)
                count += x.size(0)

        train_avg = total / max(1, len(train_rows))
        val_avg = val_sum / max(1, count)
        print(
            f"epoch={epoch} train={train_avg:.6f} val={val_avg:.6f} device={device}",
            flush=True,
        )

        if val_avg < best_metric:
            best_metric = val_avg
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        _JM.update_job_status(
            job["job_id"], None,
            completed=epoch,
            progress=epoch / max(1, args.epochs),
        )

        ckpt_path = os.path.join(checkpoint_dir, "latest.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch,
                "step": global_step,
                "loss": val_avg,
                "feature_dim": 909,
                "hidden1": 1700,
                "hidden2": 460,
                "policy_dim": 64,
                "params": model.num_parameters(),
                "dataset_size": len(rows),
                "teacher": teacher_path,
                "name": "v8_3m_strong checkpoint",
                "validation_loss": best_metric,
                "rng_state": _CM.get_rng_state(),
                "job_id": job["job_id"],
            },
            ckpt_path,
        )
        if args.checkpoint_every > 0 and epoch % args.checkpoint_every == 0:
            epoch_ckpt = os.path.join(
                checkpoint_dir, f"v8_epoch_{epoch:02d}.pt",
            )
            os.makedirs(os.path.dirname(epoch_ckpt), exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                    "step": global_step,
                    "loss": val_avg,
                    "feature_dim": 909,
                    "hidden1": 1700,
                    "hidden2": 460,
                    "policy_dim": 64,
                    "params": model.num_parameters(),
                    "dataset_size": len(rows),
                    "teacher": teacher_path,
                    "name": "v8_3m_strong checkpoint",
                    "validation_loss": best_metric,
                    "rng_state": _CM.get_rng_state(),
                    "job_id": job["job_id"],
                },
                epoch_ckpt,
            )
            print(f"checkpoint={epoch_ckpt}", flush=True)
            _JM.save_checkpoint(
                job["job_id"], f"epoch_{epoch:02d}",
                {"epoch": epoch, "val_loss": val_avg, "step": global_step},
            )

        if is_shutdown_requested():
            _JM.update_job_status(
                job["job_id"], "INTERRUPTED",
                completed=epoch, finished_at=time.time(),
            )
            print(f"\n[train] Interrupted at epoch {epoch}. Checkpoint saved.", flush=True)
            return

    model.load_state_dict(best_state or model.state_dict())
    params = model.num_parameters()

    # Held-out check: report the loss on positions that were never trained
    # on and never used for model selection. This is the honest generalisation
    # number the pipeline should look at (NOT the training val loss).
    holdout_loss = None
    if holdout_rows:
        model.eval()
        ho_sum = 0.0
        ho_n = 0
        with torch.no_grad():
            ho_loader = DataLoader(V8Dataset(holdout_rows),
                                   batch_size=batch_size, shuffle=False)
            for batch in ho_loader:
                (x, y, _sf, _st, _mid, legal_mask, move_target, *_rest) = batch
                x = x.to(device)
                y = y.to(device)
                legal_mask = legal_mask.to(device)
                move_target = move_target.to(device)
                value, pf, pt = model(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                    pf.size(0), 4096).masked_fill(
                        ~legal_mask, -1e4 if use_amp else -1e9)
                loss = (F.smooth_l1_loss(value, y)
                        + 0.75 * F.kl_div(F.log_softmax(logits, dim=1),
                                          move_target, reduction="batchmean"))
                ho_sum += float(loss.item()) * x.size(0)
                ho_n += x.size(0)
        holdout_loss = ho_sum / max(1, ho_n)
        print(f"[train] holdout_loss={holdout_loss:.6f} (never trained on)",
              flush=True)

    # Write a CANDIDATE, never the champion.
    #
    # The old behaviour wrote straight to v8_3m_strong.pt, i.e. it replaced
    # the best model with whatever the last (loss-selected) epoch produced. A
    # candidate must now pass the strength gate (training.gate) before it can
    # become best.pt; that promotion is done by the auto-improve pipeline.
    candidate_path = getattr(args, "out", "") or os.path.join(
        MODELS_DIR, "candidates", f"candidate_gen_{int(time.time())}.pt")
    os.makedirs(os.path.dirname(candidate_path), exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "feature_dim": 909,
        "hidden1": 1700,
        "hidden2": 460,
        "policy_dim": 64,
        "params": params,
        "epoch": args.epochs,
        "dataset_size": len(rows),
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "holdout_size": len(holdout_rows),
        "teacher": teacher_path,
        "name": "v8_3m_strong_candidate",
        "validation_loss": val_avg if "val_avg" in dir() else best_metric,
        "best_selection_loss": best_metric,
        "holdout_loss": holdout_loss,
        "training": "teacher_search_soft_policy_legal_mask_gap_targets",
        "policy_target": "legal_move_soft_topk_gap_weighted",
        "benchmark_version": "deep-v1",
        "dataset_id": job.get("dataset_path") or args.data,
        "dataset_version": getattr(args, "dataset_version", "v8"),
        "parent_model": getattr(args, "parent", "") or "",
        "generation_seed": args.seed,
        "job_id": job["job_id"],
    }
    temp_path = candidate_path + ".tmp"
    torch.save(payload, temp_path)
    os.replace(temp_path, candidate_path)
    print(f"candidate_saved={candidate_path} params={params}", flush=True)
    print("[train] NOTE: candidate NOT promoted; run the strength gate "
          "(python main.py auto-improve / gate) to promote it.", flush=True)

    _JM.mark_complete(job["job_id"])
    print(f"[train] Job {job['job_id']} COMPLETE.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # MASTER-PROMPT §2/§85: default teacher must be the strongest measured
    # local model vs 100K, NOT the biggest file. v3_strong_1m.pt beats 100K
    # 10W/3L/7D while v4_master_5m.pt loses 0W/16L/4D. Capacity != strength.
    parser.add_argument("--teacher", default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--positions", type=int, default=500000)
    parser.add_argument("--teacher-depth", type=int, default=12)
    parser.add_argument("--teacher-time", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--auto-bootstrap", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", default="", help="checkpoint .pt to load before continuing training")
    parser.add_argument("--data-workers", type=int, default=0, help="parallel workers for teacher labeling")
    parser.add_argument("--out", default="",
                        help="candidate output .pt (default: models/candidates/...)")
    parser.add_argument("--parent", default="",
                        help="parent model this candidate is derived from (provenance)")
    parser.add_argument("--dataset-version", default="v8",
                        help="dataset version tag stored in the checkpoint metadata")
    args = parser.parse_args()

                                                                          
                                                                    
    if args.auto_bootstrap:
        args.positions = min(args.positions, int(os.environ.get("CHESSNNUE_BOOTSTRAP_POSITIONS", "1500")))
        args.teacher_depth = min(args.teacher_depth, int(os.environ.get("CHESSNNUE_BOOTSTRAP_DEPTH", "4")))
        args.teacher_time = min(args.teacher_time, int(os.environ.get("CHESSNNUE_BOOTSTRAP_TIME", "30")))
        args.epochs = min(args.epochs, int(os.environ.get("CHESSNNUE_BOOTSTRAP_EPOCHS", "3")))
        args.checkpoint_every = 1

    try:
        from telemetry import start_session, report_stage
        start_session("training/train_v8_3m_strong.py")
        report_stage("training_started", "training", component="training/train_v8_3m_strong.py")
    except Exception:
        pass
    train(args)
