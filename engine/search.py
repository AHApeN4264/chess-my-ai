import math
import os
import time
import threading
from collections import deque
import chess
from engine.transposition import TranspositionTable, EXACT, LOWERBOUND, UPPERBOUND
from engine.move_ordering import MoveOrderer
from config import (
    MATE_SCORE,
    MATE_THRESHOLD,
    DRAW_SCORE,
    USE_QUIESCENCE,
    USE_NULL_MOVE,
    USE_LMR,
    USE_ASPIRATION,
    NULL_MOVE_REDUCTION,
    LMR_MIN_DEPTH,
    LMR_MIN_MOVE_INDEX,
    LMR_REDUCTION,
    ASPIRATION_WINDOW,
    MAX_QUIESCENCE_DEPTH,
    KILLER_SLOTS,
    HASH_SIZE_MB,
    TT_ENTRY_BYTES,
    NNUE_LEAF_WEIGHT,
    CLASSICAL_LEAF_WEIGHT,
)


LMR_TABLE = [
    [
        max(1, int(0.5 + math.log(d) * math.log(m + 1) / 2.5)) if d >= 1 and m >= 1 else 0
        for m in range(64)
    ]
    for d in range(64)
]


FUTILITY_MARGINS = [0, 200, 350, 550]
RAZOR_MARGIN      = 250
LMP_THRESHOLDS    = [0, 8, 14, 24, 36, 50]
SEE_PIECE_VALUES  = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 20000,
}


class SearchTimeout(Exception):
    pass


class SearchLimits:
    def __init__(self, depth=None, movetime=None, nodes=None,
                 wtime=None, btime=None, winc=0, binc=0, infinite=False,
                 use_book=True, use_experience=True, model_path=None,
                 is_v8=False, cancel_event=None,
                 spend_budget_on_depth=False):
        self.depth = depth
        self.movetime = movetime
        self.nodes = nodes
        self.wtime = wtime
        self.btime = btime
        self.winc = winc
        self.binc = binc
        self.infinite = infinite
        # Book / experience are ON for interactive play, OFF for tournaments
        # and self-play so that both sides are genuinely evaluated.
        self.use_book = use_book
        self.use_experience = use_experience
        # V8-only deep pipeline flags. Ordinary models leave is_v8=False
        # so they never pay for the heavy path.
        self.model_path = model_path
        self.is_v8 = bool(is_v8)
        self.cancel_event = cancel_event
        # AUTO-DEPTH BUDGET CONTRACT: when a wall-clock movetime budget is
        # granted, the requested depth is a FLOOR, not a ceiling — if the
        # position proves cheap and the target depth completes with budget
        # left, keep deepening (plans > clock) until the budget is spent.
        self.spend_budget_on_depth = bool(spend_budget_on_depth)


class TimeManager:
    def __init__(self, limits, turn, absolute_end=None):
        self.limits = limits
        self.start = time.perf_counter()
        self.stop_flag = False
        self.hard_limit_s = None
        self._compute_budget(turn)
        # P0-2: clamp to the pipeline-global absolute deadline so the
        # base search can never overrun the shared budget.
        if absolute_end is not None and self.hard_limit_s is not None:
            self.hard_limit_s = max(
                0.01, min(self.hard_limit_s, absolute_end - self.start))

    def _compute_budget(self, turn):
        limits = self.limits
        if limits.movetime is not None:
            self.hard_limit_s = limits.movetime / 1000.0
            return
        if limits.infinite:
            self.hard_limit_s = None
            return
        time_left = limits.wtime if turn == chess.WHITE else limits.btime
        inc = limits.winc if turn == chess.WHITE else limits.binc
        if time_left is None:
            self.hard_limit_s = None
            return
        time_left_s = time_left / 1000.0
        inc_s = (inc or 0) / 1000.0
        budget = time_left_s / 30.0 + inc_s * 0.75
        budget = max(0.02, min(budget, time_left_s * 0.5))
        self.hard_limit_s = budget

    def elapsed(self):
        return time.perf_counter() - self.start

    def remaining_s(self):
        if self.hard_limit_s is None:
            return None
        return max(0.0, self.hard_limit_s - self.elapsed())

    def should_stop(self, nodes):
        if self.stop_flag:
            return True
        cancel_event = getattr(self.limits, "cancel_event", None)
        if cancel_event is not None and cancel_event.is_set():
            return True
        if self.limits.nodes is not None and nodes >= self.limits.nodes:
            return True
        if self.hard_limit_s is not None and self.elapsed() >= self.hard_limit_s:
            return True
        return False

    def stop(self):
        self.stop_flag = True


class SearchStats:
    def __init__(self):
        self.nodes = 0
        self.qnodes = 0
        self.tt_hits = 0
        self.cutoffs = 0
        # §44-50 compute/quality telemetry (all measured, never estimated
        # except estimated FLOPs which are labeled ESTIMATED).
        self.first_move_cutoffs = 0   # beta cutoff on move_index==0
        self.aspiration_researches = 0
        self.pvs_researches = 0
        self.qdepth_max = 0
        self.seldepth_max = 0         # deepest ply reached (negamax+qsearch)
        self.leaf_batch_calls = 0
        self.leaf_batch_positions = 0
        self.root_batch_calls = 0
        self.root_batch_positions = 0
        self.root_batch_cache_hits = 0
        self.root_batch_elapsed_ms = 0.0
        self.start_time = time.perf_counter()

    def nps(self):
        elapsed = time.perf_counter() - self.start_time
        if elapsed <= 0:
            return 0
        return int(self.nodes / elapsed)


class SearchAborted(Exception):
    pass


def score_to_tt(score, ply):
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def score_from_tt(score, ply):
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


_POLICY_FLIGHT_LOCK = threading.Lock()
_POLICY_FLIGHT_ACTIVE = None


class Searcher:
    def __init__(self, evaluator, hash_size_mb=HASH_SIZE_MB, model_path=None):
        self.evaluator = evaluator
        self.model_path = model_path
        self.tt = TranspositionTable(size_mb=hash_size_mb, entry_bytes=TT_ENTRY_BYTES)
        self.orderer = MoveOrderer(killer_slots=KILLER_SLOTS)
        self.stats = SearchStats()
        self.time_manager = None
        self.root_moves_order = []
        self.stop_requested = False
        # P0-2: pipeline-global absolute deadline (shared object, or None).
        self._deadline = None

        self._eval_cache = {}
        self._eval_cache_hits = 0
        self._eval_cache_unique = 0  # distinct positions ever evaluated
        self._eval_cost_samples = getattr(evaluator, "_search_eval_cost_samples", None)
        if self._eval_cost_samples is None:
            self._eval_cost_samples = deque(maxlen=32)
            try:
                evaluator._search_eval_cost_samples = self._eval_cost_samples
            except Exception:
                pass
        self._policy_lock = threading.Lock()
        self._policy_active = None
        self._search_generation = 0
        self._root_policy_cache = {}
        self._root_batch_eval_keys = set()
        self.last_result_source = "neural-fallback"
        self.last_search_depth = 0
        self.policy_telemetry = {}

    def set_deadline(self, deadline):
        """Attach/detach the pipeline-global Deadline (P0-2)."""
        self._deadline = deadline

    def stop(self):
        self.stop_requested = True
        if self.time_manager is not None:
            self.time_manager.stop()

    def _result_source(self, kind):
        model_name = os.path.basename(str(self.model_path or "")).lower()
        prefix = "v15" if "v15" in model_name else "neural"
        return f"{prefix}-{kind}"

    def _remaining_search_s(self):
        remaining = (self.time_manager.remaining_s()
                     if self.time_manager is not None else None)
        deadline = self._deadline
        if deadline is not None:
            end = getattr(deadline, "t_end", None)
            if end is not None:
                external = max(0.0, float(end) - time.perf_counter())
                remaining = (external if remaining is None
                             else min(remaining, external))
        return remaining

    def _root_policy_scores(self, board, key):
        global _POLICY_FLIGHT_ACTIVE
        if key in self._root_policy_cache:
            return self._root_policy_cache[key]

        remaining = self._remaining_search_s()
        reserve = min(0.030, remaining * 0.25) if remaining is not None else 0.0
        wait_budget = (None if remaining is None
                       else max(0.0, remaining - reserve))
        if wait_budget is not None and wait_budget <= 0.0:
            self.policy_telemetry["status"] = "deadline-skipped"
            self._root_policy_cache[key] = None
            return None

        with self._policy_lock:
            active = self._policy_active
            if active is not None and not active["done"].is_set():
                self.policy_telemetry["status"] = "single-flight-busy"
                raise SearchAborted()
            with _POLICY_FLIGHT_LOCK:
                active = _POLICY_FLIGHT_ACTIVE
                if active is not None and not active["done"].is_set():
                    self.policy_telemetry["status"] = "single-flight-busy"
                    raise SearchAborted()
                request = {
                    "done": threading.Event(),
                    "generation": self._search_generation,
                    "result": None,
                    "error": None,
                    "cancel_event": getattr(
                        getattr(self.time_manager, "limits", None),
                        "cancel_event", None),
                    "remaining_budget_s": remaining,
                    "deadline_at": (None if remaining is None else
                                    time.perf_counter() + remaining),
                    "telemetry": self.policy_telemetry,
                }
                self._policy_active = request
                _POLICY_FLIGHT_ACTIVE = request
            policy_board = board.copy(stack=False)

            def infer():
                started = time.perf_counter()
                try:
                    if (request["generation"] != self._search_generation
                            or self.stop_requested
                            or request["cancel_event"] is not None
                            and request["cancel_event"].is_set()
                            or request["deadline_at"] is not None
                            and time.perf_counter() >= request["deadline_at"]):
                        request["cancelled_before_start"] = True
                        return
                    request["result"] = self.evaluator.policy_scores(
                        policy_board)
                except Exception as exc:
                    request["error"] = exc
                finally:
                    request["elapsed_ms"] = (
                        time.perf_counter() - started) * 1000.0
                    budget = request["remaining_budget_s"]
                    request["overrun_ms"] = (
                        None if budget is None else max(
                            0.0, request["elapsed_ms"] - budget * 1000.0))
                    request["telemetry"].update(
                        inference_ms=round(request["elapsed_ms"], 3),
                        inference_overrun_ms=(
                            None if request["overrun_ms"] is None else
                            round(request["overrun_ms"], 3)))
                    global _POLICY_FLIGHT_ACTIVE
                    with _POLICY_FLIGHT_LOCK:
                        if _POLICY_FLIGHT_ACTIVE is request:
                            _POLICY_FLIGHT_ACTIVE = None
                    request["done"].set()

            worker = threading.Thread(
                target=infer, name="chess-policy-inference", daemon=True)
            request["thread"] = worker
            try:
                worker.start()
            except Exception as exc:
                request["error"] = exc
                with _POLICY_FLIGHT_LOCK:
                    if _POLICY_FLIGHT_ACTIVE is request:
                        _POLICY_FLIGHT_ACTIVE = None
                request["done"].set()

        wait_started = time.perf_counter()
        self.policy_telemetry.update(
            status="waiting", remaining_at_start_ms=(
                None if remaining is None else round(remaining * 1000.0, 3)))
        wait_end = (None if wait_budget is None
                    else wait_started + wait_budget)
        while not request["done"].is_set():
            cancel_event = getattr(
                getattr(self.time_manager, "limits", None),
                "cancel_event", None)
            if (self.stop_requested
                    or self.time_manager is not None
                    and self.time_manager.stop_flag
                    or cancel_event is not None and cancel_event.is_set()):
                self.policy_telemetry.update(
                    status="cancelled", wait_ms=round(
                        (time.perf_counter() - wait_started) * 1000.0, 3))
                raise SearchAborted()
            if (self.time_manager is not None
                    and self.time_manager.limits.nodes is not None
                    and self.stats.nodes >= self.time_manager.limits.nodes):
                self.policy_telemetry.update(
                    status="node-limit", wait_ms=round(
                        (time.perf_counter() - wait_started) * 1000.0, 3))
                raise SearchAborted()
            remaining_now = self._remaining_search_s()
            if remaining_now is not None and remaining_now <= 0.0:
                self.policy_telemetry.update(
                    status="deadline-expired",
                    wait_ms=round(
                        (time.perf_counter() - wait_started) * 1000.0, 3),
                    inference_pending=not request["done"].is_set())
                raise SearchAborted()
            if request["generation"] != self._search_generation:
                self.policy_telemetry["status"] = "stale-generation"
                raise SearchAborted()
            if wait_end is not None:
                remaining_wait = wait_end - time.perf_counter()
                if remaining_wait <= 0.0:
                    self.policy_telemetry.update(
                        status="inference-budget-expired",
                        wait_ms=round(
                            (time.perf_counter() - wait_started) * 1000.0,
                            3),
                        inference_pending=True,
                        remaining_at_timeout_ms=round(
                            max(0.0, remaining_now * 1000.0), 3))
                    raise SearchAborted()
                request["done"].wait(min(0.005, remaining_wait))
            else:
                request["done"].wait(0.01)

        if request["generation"] != self._search_generation:
            self.policy_telemetry["status"] = "stale-generation"
            raise SearchAborted()
        self.policy_telemetry.update(
            status=("cancelled-before-start"
                    if request.get("cancelled_before_start") else
                    "error" if request["error"] is not None else "complete"),
            wait_ms=round((time.perf_counter() - wait_started) * 1000.0, 3),
            inference_ms=round(request.get("elapsed_ms", 0.0), 3),
            inference_pending=False)
        if request["error"] is not None:
            self._root_policy_cache[key] = None
            return None
        self._root_policy_cache[key] = request["result"]
        return request["result"]

    def _is_v8_search(self):
        if getattr(self, "model_path", None):
            try:
                from engine.thinking import is_deep_model as _is_deep
                if _is_deep(self.model_path):
                    return True
            except Exception:
                pass
        try:
            tm = getattr(self, "time_manager", None)
            lim = getattr(tm, "limits", None) if tm is not None else None
            if lim is not None and bool(getattr(lim, "is_v8", False)):
                return True
        except Exception:
            pass
        return False

    def is_draw(self, board):
        if board.is_insufficient_material():
            return True
        if board.halfmove_clock >= 150 and board.is_seventyfive_moves():
            return True
        if len(board.move_stack) >= 16 and board.is_fivefold_repetition():
            return True
        return False

    def can_claim_draw(self, board):
        if board.halfmove_clock >= 99 and board.can_claim_fifty_moves():
            return True
        if len(board.move_stack) >= 8 and board.is_repetition(3):
            return True
        if len(board.move_stack) >= 7 and board.is_repetition(2):
            return board.can_claim_threefold_repetition()
        return False

    def _cached_evaluate(self, board, key=None):
        """Evaluate with a position-feature key to avoid duplicate NN calls."""
        key = self.tt.evaluation_key(board)
        cached = self._eval_cache.get(key)
        if cached is not None:
            self._eval_cache_hits += 1
            if key in self._root_batch_eval_keys:
                self.stats.root_batch_cache_hits += 1
            return cached
        self._check_search_stop()
        remaining = self._remaining_search_s()
        if remaining is not None and self._eval_cost_samples:
            recent = list(self._eval_cost_samples)[-8:]
            reserve_ms = max(recent) + max(3.0, max(recent) * 0.15)
            if remaining * 1000.0 <= reserve_ms:
                raise SearchAborted()
        eval_started = time.perf_counter()
        try:
            score = self.evaluator.evaluate(board)
        finally:
            self._eval_cost_samples.append(
                (time.perf_counter() - eval_started) * 1000.0)

        if len(self._eval_cache) > 100000:
            self._eval_cache.clear()
        self._eval_cache[key] = score
        self._eval_cache_unique += 1
        return score

    def _classical_correction(self, board):
        """Cheap tactical/positional correction for weak or partially-trained NNUEs."""
        values = {
            chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
        }
        material = 0
        for pt, value in values.items():
            material += value * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
        mobility = len(list(board.legal_moves))
        board.push(chess.Move.null())
        try:
            opp_mobility = len(list(board.legal_moves))
        finally:
            board.pop()
        mobility_term = (mobility - opp_mobility) * 4
        check_term = 35 if board.is_check() else 0
        score_white = material + mobility_term + check_term
        return score_white if board.turn == chess.WHITE else -score_white

    def evaluate_leaf_batch(self, boards):
        """P0-4: evaluate many leaf positions with ONE batched NN call.

        Cache-dedup first (no repeated inference for known positions),
        then a single evaluator.evaluate_batch() for the misses.
        Returns list[int] aligned with `boards`. Classical blend applies
        per-leaf exactly as in evaluate_leaf (skipped when disabled).
        """
        keys = [self.tt.evaluation_key(b) for b in boards]
        out: list = [None] * len(boards)
        miss_idx, miss_boards = [], []
        for i, (b, k) in enumerate(zip(boards, keys)):
            if b.is_checkmate():
                out[i] = -MATE_SCORE
                continue
            if b.is_stalemate() or self.is_draw(b):
                out[i] = DRAW_SCORE
                continue
            cached = self._eval_cache.get(k)
            if cached is not None:
                self._eval_cache_hits += 1
                # Re-apply classical blend state at call time (cheap part
                # is per-leaf; NN part comes from cache).
                if CLASSICAL_LEAF_WEIGHT <= 0.0 or NNUE_LEAF_WEIGHT >= 1.0:
                    out[i] = max(cached, DRAW_SCORE) if self.can_claim_draw(b) else cached
                else:
                    try:
                        correction = self._classical_correction(b)
                        blended = int(round(cached * NNUE_LEAF_WEIGHT
                                            + correction * CLASSICAL_LEAF_WEIGHT))
                        out[i] = max(blended, DRAW_SCORE) if self.can_claim_draw(b) else blended
                    except Exception:
                        out[i] = cached
                continue
            miss_idx.append(i)
            miss_boards.append(b)
        if miss_boards:
            try:
                self.stats.leaf_batch_calls += 1
                self.stats.leaf_batch_positions += len(miss_boards)
                nn_vals = self.evaluator.evaluate_batch(miss_boards)
                if (len(nn_vals) != len(miss_boards)
                        or any(value is None for value in nn_vals)):
                    raise ValueError(
                        "batch evaluator returned incomplete results")
            except Exception:
                nn_vals = [self.evaluator.evaluate(b) for b in miss_boards]
            for i, b, nn in zip(miss_idx, miss_boards, nn_vals):
                k = keys[i]
                if len(self._eval_cache) > 100000:
                    self._eval_cache.clear()
                self._eval_cache[k] = nn
                self._eval_cache_unique += 1
                if CLASSICAL_LEAF_WEIGHT <= 0.0 or NNUE_LEAF_WEIGHT >= 1.0:
                    out[i] = max(nn, DRAW_SCORE) if self.can_claim_draw(b) else nn
                else:
                    try:
                        correction = self._classical_correction(b)
                        blended = int(round(nn * NNUE_LEAF_WEIGHT
                                            + correction * CLASSICAL_LEAF_WEIGHT))
                        out[i] = max(blended, DRAW_SCORE) if self.can_claim_draw(b) else blended
                    except Exception:
                        out[i] = nn
        return out

    def _prefill_root_batch(self, board, ordered_moves):
        """Warm exact child values into the normal cache without reordering."""
        evaluator = self.evaluator
        if getattr(evaluator, "kind", None) != "strong3":
            return
        remaining = self._remaining_search_s()
        if remaining is None:
            return
        recent_costs = sorted(getattr(
            evaluator, "_nn_batch_kernel_cost_samples", ()) or ())
        measured_p95_ms = (recent_costs[
            min(len(recent_costs) - 1,
                int(math.ceil((len(recent_costs) - 1) * 0.95)))]
            if recent_costs else 0.0)
        minimum_remaining_ms = max(800.0, measured_p95_ms * 2.0 + 100.0)
        if remaining * 1000.0 < minimum_remaining_ms:
            return

        actual_device = str(getattr(evaluator, "actual_device", "cpu")).lower()
        if actual_device.startswith("cuda"):
            return
        try:
            from engine import fast_evaluate
            if not (fast_evaluate.HAS_NUMBA
                    and fast_evaluate.HAS_BATCH_KERNEL):
                return
        except Exception:
            return
        minimum = 16

        children = []
        child_keys = []
        for move in list(ordered_moves[:16]):
            child = board.copy(stack=True)
            child.push(move)
            key = self.tt.evaluation_key(child)
            if key in self._eval_cache:
                continue
            children.append(child)
            child_keys.append(key)
        if len(children) < minimum:
            return

        self._check_search_stop()
        started = time.perf_counter()
        values = self.evaluate_leaf_batch(children)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if len(values) != len(children) or any(value is None for value in values):
            return
        self._root_batch_eval_keys.update(child_keys)
        self.stats.root_batch_calls += 1
        self.stats.root_batch_positions += len(children)
        self.stats.root_batch_elapsed_ms += elapsed_ms
        self._check_search_stop()

    def evaluate_leaf(self, board, key=None):
        if board.is_checkmate():
            return -MATE_SCORE
        if board.is_stalemate() or self.is_draw(board):
            return DRAW_SCORE
        nnue_score = self._cached_evaluate(board, key=key)
        # If the user disabled the classical blend (a trustworthy network),
        # skip the per-leaf push(null)+movegen entirely: it is pure overhead.
        if CLASSICAL_LEAF_WEIGHT <= 0.0 or NNUE_LEAF_WEIGHT >= 1.0:
            return max(nnue_score, DRAW_SCORE) if self.can_claim_draw(board) else nnue_score
        try:
            # NOTE: with a strong NNUE this term is a ceiling, not a help.
            # Weights are configurable (CHESSNNUE_NNUE_WEIGHT /
            # CHESSNNUE_CLASSICAL_WEIGHT) and reported by `main.py audit`.
            correction = self._classical_correction(board)
            score = int(round(nnue_score * NNUE_LEAF_WEIGHT
                              + correction * CLASSICAL_LEAF_WEIGHT))
            return max(score, DRAW_SCORE) if self.can_claim_draw(board) else score
        except Exception:
            return nnue_score

    def get_move_safety_scores(self, board):
        """Get safety scores for all legal moves to reduce hallucinations."""
        if hasattr(self.evaluator, 'model') and hasattr(self.evaluator.model, 'get_move_safety'):
            try:
                from model.features import board_to_tensor
                legal = list(board.legal_moves)
                if not legal:
                    return {}
                tensors = []
                for move in legal:
                    board.push(move)
                    tensors.append(board_to_tensor(board, device=self.evaluator.device))
                    board.pop()
                batch = torch.stack(tensors)
                with torch.no_grad():
                    safety = self.evaluator.model.get_move_safety(batch)
                return {move.uci(): float(safety[i]) for i, move in enumerate(legal)}
            except Exception:
                return {}
        return {}

                                                                           
                                                                          
                                                                         
                                                                            
                                                                          
                                                                         
                                                                         
                                                                         
                                                                               
                                                                            
                                                                       
                                                                           
                                                                       
                                                                          
                                             

                                                               
    def _frontier_reorder(self, board, ordered_moves):
        """One batched static eval over depth-1 children; quiets re-sorted
        by child static (descending for STM), non-quiets keep relative
        order at front. Returns new order (never drops moves)."""
        try:
            self.stats.leaf_batch_calls += 1
            self.stats.leaf_batch_positions += len(ordered_moves)
            children = []
            for m in ordered_moves:
                c = board.copy(stack=False)
                try:
                    c.push(m)
                except Exception:
                    continue
                children.append((m, c))
            if not children:
                return ordered_moves
            vals = self.evaluator.evaluate_batch([c for _, c in children])
            scored = []
            for (m, _c), v in zip(children, vals):
                try:
                    # child static is STM for the OPPONENT: negate to
                    # our perspective (higher = better for us first).
                    static = -float(v)
                except Exception:
                    static = 0.0
                noisy = bool(board.is_capture(m) or m.promotion)
                try:
                    noisy = noisy or board.gives_check(m)
                except Exception:
                    pass
                scored.append((noisy, static, m))
            noisy_part = sorted([s for s in scored if s[0]],
                                key=lambda x: x[1], reverse=True)
            quiet_part = sorted([s for s in scored if not s[0]],
                                key=lambda x: x[1], reverse=True)
            return [m for _, _, m in noisy_part + quiet_part]
        except Exception:
            return ordered_moves

    def _see_capture_value(self, board, move):
        """Quick SEE-like estimate for capture ordering / pruning."""
        victim = board.piece_at(move.to_square)
        if victim is None:
            return 0
        attacker = board.piece_at(move.from_square)
        if attacker is None:
            return 0
        return SEE_PIECE_VALUES.get(victim.piece_type, 0) - SEE_PIECE_VALUES.get(attacker.piece_type, 0)

                                                               
    def _global_time_up(self):
        dl = self._deadline
        return dl is not None and dl.expired()

    def _check_search_stop(self):
        if self.stop_requested:
            raise SearchAborted()
        if self.time_manager is not None and self.time_manager.should_stop(
                self.stats.nodes):
            raise SearchAborted()
        if self._global_time_up():
            raise SearchAborted()

    def quiescence(self, board, alpha, beta, ply, qdepth):
        self.stats.nodes += 1
        self.stats.qnodes += 1
        if qdepth > self.stats.qdepth_max:
            self.stats.qdepth_max = qdepth
        if ply > self.stats.seldepth_max:
            self.stats.seldepth_max = ply
        self._check_search_stop()

        if board.is_checkmate():
            return -(MATE_SCORE - ply)
        if board.is_stalemate() or self.is_draw(board):
            return DRAW_SCORE

        in_check = board.is_check()
        claim_available = self.can_claim_draw(board)
        if claim_available and beta <= DRAW_SCORE:
            return beta
        if claim_available:
            alpha = max(alpha, DRAW_SCORE)

        if in_check:
            candidate_moves = list(board.legal_moves)
            best_score = DRAW_SCORE if claim_available else -MATE_SCORE - 1
        else:
            stand_pat = self._cached_evaluate(board)
            best_score = max(stand_pat, DRAW_SCORE) if claim_available else stand_pat
            if qdepth >= MAX_QUIESCENCE_DEPTH:
                return best_score
            if best_score >= beta:
                return beta
            if best_score > alpha:
                alpha = best_score

                                                                          
            delta = 950                                           
            if stand_pat + delta < alpha:
                return alpha

            # Single pass: captures + quiet promotions, no second movegen.
            candidate_moves = list(board.generate_legal_captures())
            if any(m.promotion for m in candidate_moves):
                pass
            else:
                promo_mask = 0x00FF000000000000 if board.turn == chess.WHITE else 0x000000000000FF00
                if board.pawns & board.occupied_co[board.turn] & promo_mask:
                    for m in board.generate_legal_moves():
                        if m.promotion and not board.is_capture(m):
                            candidate_moves.append(m)
            # §41 SEE prune (TRUSTED: -10-17% nodes, mate 8/8, tie
            # agreement across 3 A/B runs): drop captures losing >100cp
            # by static exchange (never promotions, never when the prune
            # would empty the move list). Disable via use_see_prune=False.
            if bool(getattr(self, "use_see_prune", True)):
                try:
                    from engine.see import see as _see
                    try:
                        _seecache = self._see_cache
                    except AttributeError:
                        _seecache = self._see_cache = {}
                    _z = self.tt.zobrist(board)
                    _kept = []
                    for m in candidate_moves:
                        if m.promotion is not None:
                            _kept.append(m)
                            continue
                        _k = (_z, m.from_square, m.to_square)
                        _v = _seecache.get(_k)
                        if _v is None:
                            _v = _see(board, m)
                            if len(_seecache) < 32768:
                                _seecache[_k] = _v
                        if _v >= -100:
                            _kept.append(m)
                        elif board.gives_check(m):
                            _kept.append(m)
                    if _kept:
                        candidate_moves = _kept
                except Exception:
                    pass

        candidate_moves = self.orderer.order_captures(board, candidate_moves)

        for move in candidate_moves:
            board.push(move)
            try:
                score = -self.quiescence(board, -beta, -alpha, ply + 1, qdepth + 1)
            finally:
                board.pop()
            if score > best_score:
                best_score = score
            if score >= beta:
                self.stats.cutoffs += 1
                return beta
            if score > alpha:
                alpha = score
        return alpha

                                                                
    def negamax(self, board, depth, alpha, beta, ply, allow_null=True):
        self.stats.nodes += 1
        if ply > self.stats.seldepth_max:
            self.stats.seldepth_max = ply
        self._check_search_stop()

        alpha_orig = alpha
        is_root = ply == 0
        is_pv = (beta - alpha) > 1                     

        if board.is_checkmate():
            return -(MATE_SCORE - ply)
        if board.is_stalemate() or self.is_draw(board):
            return DRAW_SCORE

        claim_available = self.can_claim_draw(board)
        if claim_available:
            alpha = max(alpha, DRAW_SCORE)
            if alpha >= beta:
                return beta

                                                   
        if len(board.piece_map()) <= 4:
            from engine.endgame import probe_tablebase
            tb_score = probe_tablebase(board, ply)
            if tb_score is not None:
                return max(tb_score, DRAW_SCORE) if claim_available else tb_score

                                         
        key = self.tt.search_key(board)
        tt_entry = self.tt.probe(key)
        hash_move = None
        if tt_entry is not None:
            hash_move = tt_entry.move
            if tt_entry.depth >= depth and not is_root and not claim_available:
                tt_score = score_from_tt(tt_entry.score, ply)
                if tt_entry.flag == EXACT:
                    self.stats.tt_hits += 1
                    return tt_score
                elif tt_entry.flag == LOWERBOUND and tt_score > alpha:
                    alpha = tt_score
                elif tt_entry.flag == UPPERBOUND and tt_score < beta:
                    beta = tt_score
                if alpha >= beta:
                    self.stats.tt_hits += 1
                    return tt_score

        if depth <= 0:
            if USE_QUIESCENCE:
                return self.quiescence(board, alpha, beta, ply, 0)
            return self.evaluate_leaf(board)

        in_check = board.is_check()

                                                  
        if is_pv and hash_move is None and depth >= 6 and not in_check:
            try:
                self.negamax(board, depth - 2, alpha, beta, ply, allow_null=False)
                tt_entry = self.tt.probe(key)
                if tt_entry is not None:
                    hash_move = tt_entry.move
            except SearchAborted:
                pass

        static_eval = None

        if not in_check:
            static_eval = self._cached_evaluate(board)

                                                                                     
            if (not is_pv and depth <= 2 and not is_root
                    and static_eval + RAZOR_MARGIN < alpha
                    and abs(alpha) < MATE_THRESHOLD):
                razor_score = self.quiescence(board, alpha, beta, ply, 0)
                if razor_score < alpha:
                    return razor_score

                                     
            if (USE_NULL_MOVE and allow_null and depth >= 3
                    and not is_root and self._has_non_pawn_material(board)
                    and static_eval >= beta):
                                                               
                R = NULL_MOVE_REDUCTION + depth // 6
                board.push(chess.Move.null())
                try:
                    null_score = -self.negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1, allow_null=False)
                finally:
                    board.pop()
                if null_score >= beta and abs(null_score) < MATE_THRESHOLD:
                    return beta

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 0:
            if in_check:
                return -(MATE_SCORE - ply)
            return DRAW_SCORE

        ordered_moves = self.orderer.order_moves(board, legal_moves, ply, hash_move, board.turn)
        # §41 hybrid frontier (EXPERIMENTAL, ordering-only): at depth==1
        # with real breadth, ONE batched static eval re-sorts quiet moves
        # by resulting static score. Alpha-beta structure, cutoffs and
        # values are untouched — only the trial order changes. Gated by
        # use_frontier_batch (default OFF) until the A/B proves it.
        if depth == 1 and not in_check and len(ordered_moves) >= 12 \
                and bool(getattr(self, "use_frontier_batch", False)):
            ordered_moves = self._frontier_reorder(board, ordered_moves)

        best_score = DRAW_SCORE if claim_available else -MATE_SCORE - 1
        best_move = None
        move_index = 0
        quiets_tried = 0
        failed_quiets = []

        for move in ordered_moves:
            is_capture = board.is_capture(move)
            is_promotion = move.promotion is not None

                                                        
            if (not is_pv and not in_check and depth <= 3
                    and not is_capture and not is_promotion
                    and static_eval is not None
                    and abs(alpha) < MATE_THRESHOLD
                    and move_index > 0):
                futility_margin = FUTILITY_MARGINS[depth] if depth < len(FUTILITY_MARGINS) else FUTILITY_MARGINS[-1]
                if static_eval + futility_margin <= alpha:
                    move_index += 1
                    continue

                                                         
            if (not is_pv and not in_check and depth <= 5
                    and not is_capture and not is_promotion
                    and move_index > 0):
                threshold = LMP_THRESHOLDS[depth] if depth < len(LMP_THRESHOLDS) else LMP_THRESHOLDS[-1]
                if quiets_tried >= threshold:
                    move_index += 1
                    continue

            board.push(move)
            try:
                gives_check = board.is_check()

                                                           
                extension = 0
                if gives_check:
                    extension = 1
                elif is_promotion and self._is_v8_search():
                    # V8-only tactical extension: promotions decide games;
                    # other models keep the cheaper check-only extension.
                    extension = 1
                                                                            
                                                                   

                                                
                reduction = 0
                if (USE_LMR and depth >= LMR_MIN_DEPTH and move_index >= LMR_MIN_MOVE_INDEX
                        and not is_capture and not gives_check and not is_promotion
                        and not in_check):
                    reduction = LMR_TABLE[min(depth, 63)][min(move_index, 63)]
                                             
                    if is_pv:
                        reduction = max(0, reduction - 1)
                                                      
                    reduction = min(reduction, depth - 2)

                new_depth = depth - 1 + extension

                if reduction > 0:

                    score = -self.negamax(board, new_depth - reduction, -alpha - 1, -alpha, ply + 1)
                    if score > alpha:
                        self.stats.pvs_researches += 1
                        score = -self.negamax(board, new_depth, -beta, -alpha, ply + 1)
                elif move_index > 0:

                    score = -self.negamax(board, new_depth, -alpha - 1, -alpha, ply + 1)
                    if alpha < score < beta:
                        self.stats.pvs_researches += 1
                        score = -self.negamax(board, new_depth, -beta, -alpha, ply + 1)
                else:
                                             
                    score = -self.negamax(board, new_depth, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            move_index += 1
            if not is_capture and not is_promotion:
                quiets_tried += 1

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score

            if alpha >= beta:
                self.stats.cutoffs += 1
                if move_index == 1:  # already incremented: first move tried
                    self.stats.first_move_cutoffs += 1
                if not is_capture and move.promotion is None:
                    self.orderer.add_killer(ply, move)
                    piece = board.piece_at(move.from_square)
                    if piece is not None:
                        self.orderer.update_history(piece.piece_type, move.to_square, depth, board.turn)
                    if board.move_stack:
                        self.orderer.update_counter_move(board.peek(), move)
                    for q_move, q_pt in failed_quiets:
                        self.orderer.penalize_history(q_pt, q_move.to_square, depth, board.turn)
                break

            if not is_capture and move.promotion is None:
                p = board.piece_at(move.from_square)
                if p is not None:
                    failed_quiets.append((move, p.piece_type))

        flag = EXACT
        if best_score <= alpha_orig:
            flag = UPPERBOUND
        elif best_score >= beta:
            flag = LOWERBOUND
        if not claim_available:
            self.tt.store(key, depth, score_to_tt(best_score, ply), flag, best_move)

        return best_score

    def _has_non_pawn_material(self, board):
        color = board.turn
        for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            if board.pieces(piece_type, color):
                return True
        return False

    def search_root(self, board, depth, alpha, beta, exclude=None):
        self._check_search_stop()
        alpha_orig = alpha
        beta_orig = beta
        legal_moves = list(board.legal_moves)
        if exclude:
            legal_moves = [m for m in legal_moves if m not in exclude]
        if len(legal_moves) == 0:
            return None, 0, []

        position_key = self.tt.zobrist(board)
        key = self.tt.search_key(board, position_key)
        tt_entry = self.tt.probe(key)
        hash_move = tt_entry.move if tt_entry else None
        ordered_moves = self.orderer.order_moves(board, legal_moves, 0, hash_move, board.turn)
        self._check_search_stop()
        if hasattr(self.evaluator, "policy_scores"):
            try:
                # Canonical policy frame (§17): convention comes from the
                # evaluator's checkpoint metadata, default legacy_raw_policy
                # (V10.3 frozen behavior unchanged).
                policy = self._root_policy_scores(board, position_key)
                self._check_search_stop()
                if policy is None:
                    pf = pt = None
                else:
                    pf, pt = policy
                try:
                    from engine.policy_mapper import (
                        frame_squares, convention_for_checkpoint,
                        LEGACY_RAW_POLICY)
                    _conv = getattr(self.evaluator, "policy_convention",
                                    None) or LEGACY_RAW_POLICY
                except Exception:
                    frame_squares, _conv = None, None
                if pf is not None and pt is not None:
                    policy_scored = []
                    for m in ordered_moves:
                        if frame_squares is not None:
                            try:
                                _f, _t = frame_squares(board, m, _conv)
                            except Exception:
                                _f, _t = m.from_square, m.to_square
                        else:
                            _f, _t = m.from_square, m.to_square
                        bonus = float(pf[_f] + pt[_t]) * 120.0
                        if board.gives_check(m):
                            bonus += 250.0
                        policy_scored.append((bonus, m))
                    policy_scored.sort(key=lambda x: x[0], reverse=True)
                    ordered_moves = [m for _, m in policy_scored]
            except SearchAborted:
                raise
            except Exception:
                pass
        if self.root_moves_order:
            preferred = [m for m in self.root_moves_order if m in ordered_moves]
            rest = [m for m in ordered_moves if m not in preferred]
            ordered_moves = preferred + rest

        self._prefill_root_batch(board, ordered_moves)

        best_score = -MATE_SCORE - 1
        best_move = ordered_moves[0]
        move_index = 0

        for move in ordered_moves:
            self._check_search_stop()
            board.push(move)
            try:
                if move_index == 0:
                    score = -self.negamax(board, depth - 1, -beta, -alpha, 1)
                else:
                    score = -self.negamax(board, depth - 1, -alpha - 1, -alpha, 1)
                    if alpha < score < beta:
                        self.stats.pvs_researches += 1
                        score = -self.negamax(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()
            move_index += 1

            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.stats.cutoffs += 1
                break
            self._check_search_stop()

        if best_score <= alpha_orig:
            flag = UPPERBOUND
        elif best_score >= beta_orig:
            flag = LOWERBOUND
        else:
            flag = EXACT
        self.tt.store(key, depth, score_to_tt(best_score, 0), flag, best_move)
        principal_variation = self._extract_pv(board, depth)
        return best_move, best_score, principal_variation

    def _extract_pv(self, board, max_len):
        pv = []
        visited = set()
        local_board = board.copy(stack=True)
        for _ in range(max_len):
            key = self.tt.search_key(local_board)
            if key in visited:
                break
            visited.add(key)
            entry = self.tt.probe(key)
            if (entry is None or entry.move is None or entry.flag != EXACT
                    or entry.depth < max_len - len(pv)):
                break
            if entry.move not in local_board.legal_moves:
                break
            pv.append(entry.move)
            local_board.push(entry.move)
        return pv

    def remaining_ms(self) -> float | None:
        """Time left in the current search budget (spec §6)."""
        tm = self.time_manager
        if tm is None or tm.hard_limit_s is None:
            return None
        return max(0.0, (tm.hard_limit_s - tm.elapsed()) * 1000.0)

    def estimated_forward_flops(self) -> int | None:
        """ESTIMATED NN FLOPs per forward pass (§45): 2*params over the
        evaluator's stored weight matrices. Labeled ESTIMATED, not measured."""
        try:
            if self._forward_flops is not None:
                return self._forward_flops
        except AttributeError:
            pass
        flops = None
        try:
            ev = self.evaluator
            total = 0
            for attr in ("w1", "w2", "wr", "wr2", "wr3", "w3", "wa", "wah",
                         "wp", "wpf", "wpt"):
                w = getattr(ev, attr, None)
                if w is not None and hasattr(w, "shape") and len(w.shape) == 2:
                    total += 2 * int(w.shape[0]) * int(w.shape[1])
            flops = total or None
        except Exception:
            flops = None
        try:
            self._forward_flops = flops
        except Exception:
            pass
        return flops

    def compute_report(self) -> dict:
        """Per-move compute accounting (§44, §47). Estimated FLOPs are
        labeled ESTIMATED."""
        st = self.stats
        try:
            nn = self.evaluator.nn_stats() if hasattr(
                self.evaluator, "nn_stats") else {"nn_calls": 0, "nn_ms": 0.0}
        except Exception:
            nn = {"nn_calls": 0, "nn_ms": 0.0}
        flops = self.estimated_forward_flops()
        nn_pos = int(getattr(self, "_eval_cache_unique", 0) or 0)
        est_flops = (flops * nn_pos) if flops else None
        return {
            "nodes": int(st.nodes), "qnodes": int(st.qnodes),
            "nn_eval_calls": int(nn.get("nn_calls", 0) or 0),
            "nn_ms": float(nn.get("nn_ms", 0.0) or 0.0),
            "nn_scalar_calls": int(nn.get("scalar_calls", 0) or 0),
            "nn_batch_calls": int(nn.get("batch_calls", 0) or 0),
            "nn_batch_positions": int(nn.get("batch_positions", 0) or 0),
            "nn_batch_kernel_calls": int(nn.get("batch_kernel_calls", 0) or 0),
            "nn_batch_kernel_positions": int(nn.get("batch_kernel_positions", 0) or 0),
            "nn_batch_fallback_positions": int(nn.get("batch_fallback_positions", 0) or 0),
            "nn_batch_kernel_ms": float(nn.get("batch_kernel_ms", 0.0) or 0.0),
            "nn_batch_prepare_ms": float(nn.get("batch_prepare_ms", 0.0) or 0.0),
            "nn_batch_result_ms": float(nn.get("batch_result_ms", 0.0) or 0.0),
            "nn_batch_effective_kernel_size": round(
                int(nn.get("batch_kernel_positions", 0) or 0) /
                max(1, int(nn.get("batch_kernel_calls", 0) or 0)), 2),
            "nn_batch_effective_size": round(
                int(nn.get("batch_positions", 0) or 0) /
                max(1, int(nn.get("batch_calls", 0) or 0)), 2),
            "unique_nn_positions": nn_pos,
            "cached_nn_positions": int(self._eval_cache_hits),
            "leaf_batch_calls": int(st.leaf_batch_calls),
            "leaf_batch_positions": int(st.leaf_batch_positions),
            "root_batch_calls": int(st.root_batch_calls),
            "root_batch_positions": int(st.root_batch_positions),
            "root_batch_cache_hits": int(st.root_batch_cache_hits),
            "root_batch_elapsed_ms": round(st.root_batch_elapsed_ms, 3),
            "avg_leaf_batch": round(nn_pos / max(1, st.leaf_batch_calls), 1)
            if st.leaf_batch_calls else 0.0,
            "depth": None, "seldepth": int(st.seldepth_max),
            "qdepth_max": int(st.qdepth_max),
            "tt_hits": int(st.tt_hits), "cutoffs": int(st.cutoffs),
            "first_move_cutoffs": int(st.first_move_cutoffs),
            "aspiration_researches": int(st.aspiration_researches),
            "pvs_researches": int(st.pvs_researches),
            "est_forward_flops": flops,
            "est_move_flops": est_flops,
            "est_move_tflops": round(est_flops / 1e12, 4)
            if est_flops else None,
        }

    def iterative_deepening(self, board, limits, on_info=None, depth_cap=None,
                            exclude=None, deadline=None):
        import time as _t
        _t0 = _t.perf_counter()
        self.stats = SearchStats()
        self.stop_requested = False
        self._search_generation += 1
        self._root_policy_cache = {}
        self._root_batch_eval_keys = set()
        self.policy_telemetry = {}
        self.last_search_depth = 0
        self.last_result_source = self._result_source("fallback")
        # §13 telemetry: setup (book/experience/fast-paths) vs real search.
        try:
            self.last_timing = {"setup_ms": 0.0, "search_ms": 0.0}
        except Exception:
            pass
        # P0-2: pipeline-global deadline wins over the local movetime.
        absolute_end = getattr(deadline, "t_end", None)
        if deadline is not None:
            self._deadline = deadline
        self.time_manager = TimeManager(limits, board.turn,
                                        absolute_end=absolute_end)
        # REUSE BETWEEN MOVES (spec §11): TT persists (age bump only),
        # history/counters persist (killers are search-local), eval cache
        # persists with a cap (spec §12). Never cleared per move.
        self.tt.new_search()
        self.orderer.clear_killers()
        if not hasattr(self, "_eval_cache"):
            self._eval_cache = {}
            self._eval_cache_hits = 0
        # Cap eval cache instead of clearing: same position -> cached
        # evaluation, no repeated NN call.
        if len(self._eval_cache) > 200000:
            self._eval_cache.clear()
            self._eval_cache_hits = 0
        # Book / experience short-circuits.
        #
        # These stay enabled for interactive play (they are useful there),
        # but they MUST be switchable off for tournaments and self-play:
        # with the book on, both engines play the SAME scripted opening, so
        # a "match" between two models can end up evaluating the book rather
        # than the models. `use_book`/`use_experience` default to True so no
        # existing caller changes behaviour.
        use_book = bool(getattr(limits, "use_book", True))
        use_experience = bool(getattr(limits, "use_experience", True))
        short_ok = (not exclude and not limits.infinite
                    and (limits.depth is None or limits.depth >= 1))

        if short_ok and use_book:
            try:
                from engine.opening_book import get_opening_move
                book_move, book_name = get_opening_move(board)
                if book_move is not None:
                    self.stats.nodes = 1
                    self.last_result_source = "opening-book"
                    if on_info is not None:
                        on_info(1, 20, self.stats, [book_move])
                    return book_move, 20, [book_move]
            except Exception:
                pass
        if not exclude and not limits.infinite and use_experience:
            try:
                from engine.experience_memory import experience_memory
                exp_move = experience_memory.probe_best_move(board, min_wins=1, min_winrate=0.70)
                if exp_move is not None:
                    self.stats.nodes = 1
                    self.last_result_source = "experience"
                    if on_info is not None:
                        on_info(1, 100, self.stats, [exp_move])
                    return exp_move, 100, [exp_move]
            except Exception:
                pass

                                                        
        all_legal = [m for m in board.legal_moves if not exclude or m not in exclude]
        if len(all_legal) == 1:
            forced = all_legal[0]
            self.stats.nodes = 1
            self.last_result_source = self._result_source("native")
            if on_info is not None:
                on_info(1, 0, self.stats, [forced])
            return forced, 0, [forced]
        elif len(all_legal) == 0:
            self.last_result_source = "no-legal-move"
            return None, 0, []
        # FAST PATH (spec §7): mate-in-1 is mathematically decided —
        # no tree needed. Single pass, no extra movegen.
        if not exclude:
            for m in all_legal:
                try:
                    if not board.gives_check(m):
                        continue
                    board.push(m)
                    try:
                        if board.is_checkmate():
                            self.stats.nodes = 1
                            self.last_result_source = self._result_source(
                                "native")
                            if on_info is not None:
                                on_info(1, MATE_SCORE, self.stats, [m])
                            return m, MATE_SCORE, [m]
                    finally:
                        board.pop()
                except Exception:
                    try:
                        if board.move_stack and board.peek() == m:
                            board.pop()
                    except Exception:
                        pass
                    continue
            # §66 mate-in-2 cheap detection (bounded; skips deep lines).
            # Only when the position is sharp enough to justify the probe:
            # side to move gives check options and material is limited.
            try:
                from engine.mate_solver import mate_in_2 as _m2
                _checks = sum(1 for m in all_legal
                              if board.gives_check(m))
                if 0 < _checks <= 24 and len(board.piece_map()) <= 16:
                    _m2move, _m2nodes = _m2(board)
                    self.stats.nodes += int(_m2nodes or 0)
                    if _m2move is not None and _m2move in all_legal:
                        self.last_result_source = self._result_source("native")
                        if on_info is not None:
                            on_info(2, MATE_SCORE - 2, self.stats,
                                    [_m2move])
                        return _m2move, MATE_SCORE - 2, [_m2move]
            except Exception:
                pass

        try:
            self.last_timing["setup_ms"] = round(
                (_t.perf_counter() - _t0) * 1000.0, 1)
        except Exception:
            pass
        _t1 = _t.perf_counter()
        try:
            self._search_t0 = _t1
        except Exception:
            pass

        max_depth = limits.depth if limits.depth is not None else 64
        if depth_cap is not None:
            max_depth = min(max_depth, depth_cap)
        # PER-DEPTH TIME BUDGET: with a movetime budget and the opt-in
        # spend_budget_on_depth flag, the requested depth is the MINIMUM
        # horizon. If the tree completes it early (NN ordering keeps the
        # branching factor low), the remaining budget is spent on deeper
        # iterations instead of returning an instant move. The 92%-of-budget
        # stop below still binds, so total time never exceeds the budget.
        try:
            budgeted = self.time_manager.hard_limit_s is not None
        except Exception:
            budgeted = False
        if budgeted and bool(getattr(
                limits, "spend_budget_on_depth", False)) and max_depth < 64:
            max_depth = 64

        best_move = None
        best_score = 0
        best_pv = []
        alpha = -MATE_SCORE - 1
        beta = MATE_SCORE + 1

        for depth in range(1, max_depth + 1):
            window = ASPIRATION_WINDOW
            if USE_ASPIRATION and depth >= 4 and best_move is not None:
                alpha = best_score - window
                beta = best_score + window
            else:
                alpha = -MATE_SCORE - 1
                beta = MATE_SCORE + 1

            try:
                while True:
                    move, score, pv = self.search_root(board, depth, alpha, beta, exclude=exclude)
                    if move is None:
                        # search_root could not evaluate any move (e.g. every
                        # root move was excluded). Return whatever we have;
                        # callers must handle a None move.
                        return best_move, best_score, best_pv
                    # NOTE: mate scores are legitimate search results that sit
                    # ABOVE beta = MATE_SCORE + 1. The previous code tried to
                    # widen beta, but beta is already clamped at MATE_SCORE+1,
                    # so the aspiration loop spun forever and a genuine
                    # mate-in-N position (e.g. KQ vs K) returned move=None.
                    # Accept the result once the window can no longer grow.
                    if score <= alpha:
                        new_alpha = max(-MATE_SCORE - 1, alpha - window)
                        if new_alpha == alpha:
                            break
                        alpha = new_alpha
                        window *= 2
                        self.stats.aspiration_researches += 1
                        continue
                    if score >= beta:
                        new_beta = min(MATE_SCORE + 1, beta + window)
                        if new_beta == beta:
                            break
                        beta = new_beta
                        window *= 2
                        self.stats.aspiration_researches += 1
                        continue
                    break
            except SearchAborted:
                break

            best_move, best_score, best_pv = move, score, pv
            self.last_search_depth = depth
            self.last_result_source = self._result_source(
                "completed-iteration")
            if best_move is not None:
                self.root_moves_order = [best_move] + [m for m in self.root_moves_order if m != best_move]

            if on_info is not None:
                on_info(depth, best_score, self.stats, best_pv)

            if self.time_manager.should_stop(self.stats.nodes):
                break
            # TIME-BUDGETED SEARCH (spec §5-6): iterative deepening keeps
            # the last FULLY completed depth; remaining budget is spent on
            # real analysis, never sleep. Stop only when ~92% consumed
            # (leave margin to return the stable result).
            if self.time_manager.hard_limit_s is not None \
                    and self.time_manager.elapsed() >= self.time_manager.hard_limit_s * 0.92:
                break
            if abs(best_score) >= MATE_THRESHOLD:
                break

        # Final legality guarantee: never hand back an illegal or missing
        # move when the position has legal moves. This is the last line of
        # defence for requirement A ("no systematic illegal move").
        if board.legal_moves:
            if best_move is None or best_move not in board.legal_moves:
                best_move = next(iter(board.legal_moves))
                best_pv = [best_move]
                best_score = 0
                self.last_search_depth = 0
                self.last_result_source = self._result_source("fallback")
        else:
            best_move = None
            best_pv = []
        try:
            self.last_timing["search_ms"] = round(
                (_t.perf_counter() - self._search_t0) * 1000.0, 1)
        except Exception:
            pass
        return best_move, best_score, best_pv
