"""Multigame event-loop simulation pool (§3, §7).

One pool drives N concurrent games with a single batched forward per tick.
No per-game processes, no per-move engine instances. Bulk result buffering
with periodic flush (§19) so disk I/O never throttles throughput.

Honest adjudication lives in engine.fasteval.adjud (stability window +
material confirmation); this pool only wires it per game.
"""
import heapq
import time
from dataclasses import dataclass

import chess
import numpy as np

from model.features import board_to_features
from engine.fasteval import masks as M
from engine.fasteval.adjud import (AdjudicationPolicy, AdjudConfig,
                                   assess_level, king_attack_score)
from engine.fasteval.opponents import RandomPlayer, MaterialPlayer

TERMINAL_DRAW = {"stalemate", "insufficient_material", "seventyfive_moves",
                 "fivefold_repetition", "fifty_moves", "threefold_repetition"}


def _zobrist(board):
    """Position hash for repetition tracking (§13). Public API on new
    python-chess, private _transposition_key on 1.11, manual tuple last."""
    try:
        fn = getattr(board, "transposition_key", None)
        if callable(fn):
            return fn()
    except Exception:
        pass
    try:
        return board._transposition_key()
    except Exception:
        pass
    try:
        return (board.pawns, board.knights, board.bishops, board.rooks,
                board.queens, board.kings, board.turn,
                board.castling_xfen(), board.ep_square)
    except Exception:
        return None


def mate_in_1(board, legal):
    """Legal mate-in-1 if any (§29). Only checking moves can mate, so the
    scan is limited to gives_check moves (usually 0-5, not all 35)."""
    try:
        for m in legal:
            try:
                if not board.gives_check(m):
                    continue
            except Exception:
                continue
            try:
                board.push(m)
                mated = board.is_checkmate()
            finally:
                try:
                    board.pop()
                except Exception:
                    pass
            if mated:
                return m
    except Exception:
        pass
    return None


def stm_material_cp(board):
    """Cheap STM-relative material in centipawns (no search)."""
    try:
        from engine.fasteval.opponents import PIECE_CP
        s = 0
        for pt, v in PIECE_CP.items():
            s += len(board.pieces(pt, chess.WHITE)) * v
            s -= len(board.pieces(pt, chess.BLACK)) * v
        return s if board.turn == chess.WHITE else -s
    except Exception:
        return 0

# Canonical termination reasons (§2). MAX_PLIES_RATE is the key diagnostic.
TERM_CHECKMATE = "CHECKMATE"
TERM_STALEMATE = "STALEMATE"
TERM_INSUFFICIENT = "INSUFFICIENT"
TERM_THREEFOLD = "THREEFOLD_REPETITION"
TERM_FIVEFOLD = "FIVEFOLD_REPETITION"
TERM_SEVENTYFIVE = "SEVENTYFIVE_MOVE"
TERM_FIFTY = "FIFTY_MOVE"
TERM_LOOP = "LOOP_DRAW"
TERM_RESIGN = "RESIGN_ADJUDICATION"
TERM_MAXPLIES = "MAX_PLIES"
TERM_OTHER = "OTHER_DRAW"


@dataclass
class PoolConfig:
    parallel_games: int = 2048
    batch_size: int = 1024
    max_plies: int = 160
    temperature: float = 0.0
    seed: int = 20260914
    # legacy simple threshold (mapped into AdjudConfig when adjud_* unset)
    resign_value: float = 0.995
    resign_plies: int = 8
    adjudicate: bool = True
    # AdjudicationPolicy tuning (§3); None -> derived from resign_* legacy
    adjud_window: int = 8
    adjud_min_value: float = None
    adjud_min_conf: float = 0.55
    adjud_max_std: float = 0.06
    adjud_min_material_cp: int = 150
    adjud_max_reversal: float = 0.35
    adjud_resign_plies: int = None
    # tactical overrides (§28-§29)
    mate_priority: bool = True
    shortcircuit_conf: float = 0.30
    shortcircuit_captures: bool = False
    archive_mode: str = "summary"  # none | summary | full
    suspicious_top_frac: float = 0.005
    flush_every_games: int = 2000

    def adjud_config(self):
        return AdjudConfig(
            enabled=self.adjudicate,
            window=self.adjud_window,
            min_value=(self.adjud_min_value if self.adjud_min_value
                       is not None else self.resign_value),
            min_conf=self.adjud_min_conf,
            max_std=self.adjud_max_std,
            min_material_cp=self.adjud_min_material_cp,
            max_reversal=self.adjud_max_reversal,
            resign_plies=(self.adjud_resign_plies if self.adjud_resign_plies
                          is not None else self.resign_plies))


class Slot:
    __slots__ = ("board", "a_white", "ply", "start_fen", "bucket",
                 "game_id", "moves", "min_conf", "max_swing", "last_value",
                 "conf_sum", "n_conf", "max_abs_value",
                 "max_abs_side_white", "first_move", "first_conf",
                 "policy", "hash_counts", "rep_max", "loop_start_ply",
                 "repeated_moves", "pieces", "level", "ka_max",
                 "peak_value", "peak_side_white", "peak_fen", "peak_ply",
                 "min_after_peak", "pending_resign", "mate1_taken",
                 "low_conf_moves", "dead")

    def __init__(self, board, a_white, game_id, start_fen, bucket,
                 archive_full, adjud_cfg):
        self.board = board
        self.a_white = a_white
        self.ply = 0
        self.start_fen = start_fen
        self.bucket = bucket
        self.game_id = game_id
        self.moves = [] if archive_full else None
        self.min_conf = 1.0
        self.max_swing = 0.0
        self.last_value = 0.0
        self.conf_sum = 0.0
        self.n_conf = 0
        self.max_abs_value = 0.0
        self.max_abs_side_white = True
        self.first_move = None
        self.first_conf = 0.0
        self.policy = AdjudicationPolicy(adjud_cfg)
        self.hash_counts = {}
        self.rep_max = 0
        self.loop_start_ply = -1
        self.repeated_moves = 0
        self.pieces = len(board.piece_map())
        self.level = "UNCLEAR"
        self.ka_max = 0.0
        self.peak_value = 0.0
        self.peak_side_white = True
        self.peak_fen = ""
        self.peak_ply = -1
        self.min_after_peak = 1.0
        self.pending_resign = None
        self.mate1_taken = 0
        self.low_conf_moves = 0
        self.dead = False
        # hash -> [count, first_ply]: tight-cycle detection needs the span
        try:
            h = _zobrist(board)
            if h is not None:
                self.hash_counts[h] = [1, 0]
        except Exception:
            pass


class GamePool:
    def __init__(self, engine, a_key, b_key, model_a_name, model_b_name,
                 starts, config=None, store=None, benchmark_id=None,
                 baselines=None, start_game_id=0):
        """start_game_id: resume offset — new rows continue ids, old rows
        preserved (store uses REPLACE by id, so no duplicates, no loss)."""
        """engine: BatchInferenceEngine (needs a_key/b_key registered if neural).
        a_key/b_key: 'model' (engine.models key) or 'random'/'material'.
        starts: iterator of (fen, bucket) start positions (cycled/refilled).
        """
        import random as _random
        self.engine = engine
        self.a_key = a_key
        self.b_key = b_key
        self.model_a_name = model_a_name
        self.model_b_name = model_b_name
        self.cfg = config or PoolConfig()
        self.store = store
        self.benchmark_id = benchmark_id
        self.starts = starts
        self.rng = _random.Random(self.cfg.seed)
        self.baselines = baselines or {}
        self.slots = []
        self.games_done = 0
        self.moves_done = 0
        self.inferences_done = 0
        self.next_game_id = int(start_game_id)
        self._started = 0
        self._target = None
        self.t0 = time.perf_counter()
        self._pending_rows = []
        self._susp = []  # heap of (-score, counter, payload)
        self._susp_n = 0
        self.results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
        # A-perspective (model A vs model B) + per-bucket A-perspective
        self.score_a = {"wins": 0, "draws": 0, "losses": 0}
        self.bucket_a = {}
        self.bucket_stats = {}
        # win conversion v2 (§5): opportunities / success / failed / false
        self.conv_thr = 0.90
        self.conv_opportunities = 0
        self.conv_success = 0
        self.conv_failed = 0
        self.conv_false_signals = 0
        self.failed_peak_fens = []  # (fen, side_white, game_id) for knowledge
        # termination reasons (§2) + draw classes (§26)
        self.term_counts = {}
        self.draw_classes = {"GOOD_DRAW": 0, "BAD_DRAW": 0, "LOOP_DRAW": 0,
                             "MAX_PLIES_DRAW": 0, "INSUFFICIENT_DRAW": 0,
                             "REPETITION_DRAW": 0}
        self.plies_finished = []
        self.won_plies_a = []  # plies of A-won decisive games (§11)
        self.neural_moves = 0
        self.mate1_taken_total = 0
        self._adjud_cfg = self.cfg.adjud_config()
        self._spawn_initial()

    # -- setup --
    def _player_for(self, key):
        if key in self.baselines:
            return self.baselines[key]
        return None  # neural -> engine

    def _new_slot(self):
        try:
            fen, bucket = next(self.starts)
        except StopIteration:
            return None
        board = chess.Board(fen)
        if board.is_game_over():
            board = chess.Board()
            bucket = "STARTPOS"
            fen = board.fen()
        if self._target is not None and self._started >= self._target:
            return None
        gid = self.next_game_id
        self.next_game_id += 1
        self._started += 1
        a_white = (gid % 2 == 0)
        return Slot(board, a_white, gid, fen, bucket,
                    self.cfg.archive_mode == "full", self._adjud_cfg)

    def _spawn_initial(self):
        for _ in range(self.cfg.parallel_games):
            s = self._new_slot()
            if s is None:
                break
            self.slots.append(s)

    def _side_key(self, slot):
        white_a = slot.a_white
        is_white = slot.board.turn == chess.WHITE
        return self.a_key if (is_white == white_a) else self.b_key

    def _side_name(self, slot, key):
        if key == self.a_key:
            return self.model_a_name
        return self.model_b_name

    def _neural_chunk(self, key, chunk, active, legal_all, decisions):
        """Batched forward + gathered legal selection (no 4096 temps).

        Mate-in-1 pre-scan: decided boards skip inference entirely (§29)."""
        import numpy as _np
        cfg = self.cfg
        cboards = [active[i].board for i in chunk]
        take = []
        infer_idx = []
        for j, i in enumerate(chunk):
            lm = legal_all[j]
            if cfg.mate_priority and lm:
                m1 = mate_in_1(cboards[j], lm)
                if m1 is not None:
                    decisions[i] = (m1, 1.0, 1.0)
                    active[i].mate1_taken += 1
                    self.mate1_taken_total += 1
                    self.neural_moves += 1
                    continue
            take.append(j)
            infer_idx.append(i)
        if not infer_idx:
            return
        sub = [cboards[j] for j in take]
        sub_legal = [legal_all[j] for j in take]
        feats = _np.stack([board_to_features(b) for b in sub])
        v, pf, pt = self.engine.infer(feats, key)
        self.inferences_done += 1
        self.neural_moves += len(sub)
        # compact int move encoding: flat = from*64+to; dict only at boundary
        for j, i in enumerate(infer_idx):
            lm = sub_legal[j]
            mp = {}
            flats = []
            for m in lm:
                fl = m.from_square * 64 + m.to_square
                flats.append(fl)
                mp.setdefault(fl, m)
            row = (pf[j][:, None] + pt[j][None, :]).reshape(4096)
            if cfg.temperature > 0:
                probs, li = M.gathered_probs(row, flats, cfg.temperature)
                r = self.rng.random()
                acc = 0.0
                pick = li[0] if len(li) else -1
                tot = float(probs.sum()) or 1.0
                for k, fl in enumerate(li):
                    acc += float(probs[k]) / tot
                    if r <= acc:
                        pick = int(fl)
                        break
                mv = mp.get(pick, lm[0] if lm else None)
                conf = float(probs[list(li).index(pick)] / tot) \
                    if pick in set(li.tolist()) and tot else 0.0
            else:
                best = int(_np.argmax(row[flats])) if flats else -1
                pick = int(flats[best]) if flats else -1
                mv = mp.get(pick, lm[0] if lm else None)
                # confidence = gathered softmax top1 (cheap, legal-only)
                probs, li = M.gathered_probs(row, flats, 1.0)
                conf = float(probs.max()) if len(probs) else 0.0
            decisions[i] = (mv, conf, float(v[j]))

    # -- one tick: batch all active boards through at most 2 forwards --
    def tick(self):
        cfg = self.cfg
        active = [s for s in self.slots if s is not None]
        if not active:
            return 0
        # group indices by player key
        groups = {}
        for i, s in enumerate(active):
            groups.setdefault(self._side_key(s), []).append(i)
        decisions = {}  # slot idx -> (move, conf, value)
        for key, idxs in groups.items():
            base = self.baselines.get(key)
            boards = [active[i].board for i in idxs]
            if base is not None:
                for i, (mv, conf, val) in zip(idxs, base.select(boards)):
                    decisions[i] = (mv, float(conf), float(val))
                continue
            # neural batched path
            bs = cfg.batch_size
            # slots that died between ticks (no legal moves) -> draw fallback
            live_set = {i for i in idxs
                        if list(active[i].board.legal_moves)}
            for i in idxs:
                if i not in live_set:
                    # rare: terminal slipped past _terminal; label it
                    # honestly instead of a generic fallback draw.
                    s = active[i]
                    try:
                        if s.board.is_checkmate():
                            self._finalize(
                                s, "0-1" if s.board.turn == chess.WHITE
                                else "1-0", TERM_CHECKMATE)
                        elif s.board.is_stalemate():
                            self._finalize(s, "1/2-1/2", TERM_STALEMATE)
                        else:
                            self._finalize(s, "1/2-1/2", TERM_OTHER)
                    except Exception:
                        self._finalize(s, "1/2-1/2", TERM_OTHER)
                    decisions[i] = (None, 0.0, 0.0)
                    s.dead = True
            idxs = [i for i in idxs if i in live_set]
            legal_all = [list(active[i].board.legal_moves) for i in idxs]
            for st in range(0, len(idxs), bs):
                rng = range(st, min(st + bs, len(idxs)))
                self._neural_chunk(key, [idxs[k] for k in rng], active,
                                   [legal_all[k] for k in rng], decisions)
        # apply
        finished = []
        for i, s in enumerate(active):
            if s.dead:
                # already honestly finalized in the dead-slot probe above
                finished.append(s)
                continue
            mv, conf, val = decisions.get(i, (None, 0.0, 0.0))
            if mv is None:
                self._finalize(s, "1/2-1/2", TERM_OTHER)
                finished.append(s)
                continue
            swing = abs(val - s.last_value) if s.ply else 0.0
            if swing > s.max_swing:
                s.max_swing = swing
            if conf < s.min_conf:
                s.min_conf = conf
            if conf < cfg.shortcircuit_conf:
                s.low_conf_moves += 1
            s.conf_sum += conf
            s.n_conf += 1
            if s.ply == 0:
                s.first_move = mv.uci()
                s.first_conf = conf
            if abs(val) > s.max_abs_value:
                s.max_abs_value = abs(val)
                s.max_abs_side_white = (s.board.turn == chess.WHITE)
            if s.moves is not None:
                s.moves.append((s.board.fen(), mv.uci(), round(conf, 4),
                                round(val, 4)))
            was_capture = s.board.is_capture(mv) or mv.promotion is not None
            s.board.push(mv)
            s.ply += 1
            s.last_value = -val  # value flips with side to move (STM POV)
            self.moves_done += 1
            if was_capture:
                try:
                    s.pieces = len(s.board.piece_map())
                except Exception:
                    pass
            # hash history (cheap Zobrist loop detection, §13).
            # LOOP_DRAW only for TIGHT cycles: 2nd occurrence within 24
            # plies and no progress (hm<40). Anything looser would kill
            # legitimate maneuvering games (false adjudication, §7).
            try:
                h = _zobrist(s.board)
                if h is not None:
                    ent = s.hash_counts.get(h)
                    if ent is None:
                        s.hash_counts[h] = [1, s.ply]
                        c = 1
                    else:
                        ent[0] += 1
                        c = ent[0]
                    if c > s.rep_max:
                        s.rep_max = c
                        if c == 2:
                            s.loop_start_ply = s.ply
                    if c >= 2:
                        s.repeated_moves += 1
            except Exception:
                pass
            # king-attack signal (auxiliary, bitboards only). Gated on
            # |value|: quiet moves cannot meaningfully raise the max, and
            # attackers_mask scans are ~8% of tick time when always-on.
            if abs(val) >= 0.45:
                try:
                    ka = king_attack_score(s.board)
                    if ka > s.ka_max:
                        s.ka_max = ka
                except Exception:
                    pass
            # conversion peak tracking (§5): first crossing + min afterwards
            if abs(val) >= self.conv_thr and s.peak_ply < 0:
                s.peak_value = abs(val)
                s.peak_side_white = (s.board.turn != chess.WHITE)
                try:
                    s.peak_fen = s.board.fen()
                except Exception:
                    s.peak_fen = ""
                s.peak_ply = s.ply
                s.min_after_peak = abs(val)
            elif s.peak_ply >= 0 and abs(val) < s.min_after_peak:
                s.min_after_peak = abs(val)
            # honest stability adjudication (§3-§4); material gated inside
            if cfg.adjudicate:
                mat = (stm_material_cp(s.board)
                       if abs(val) >= self._adjud_cfg.min_value else 0)
                winner, level = s.policy.update(
                    val, conf, mat, s.board.turn == chess.WHITE)
                s.level = level
                s.pending_resign = winner
            term = self._terminal(s)
            if term:
                res, reason = term
                self._finalize(s, res, reason)
                finished.append(s)
        # refill
        for s in finished:
            ns = self._new_slot()
            if ns is None:
                self.slots.remove(s)
            else:
                self.slots[self.slots.index(s)] = ns
        if self.store and len(self._pending_rows) >= cfg.flush_every_games:
            self._flush()
        return len(finished)

    def _terminal(self, s):
        b = s.board
        # 1) honest stability resign (data-driven, material-confirmed)
        if s.pending_resign:
            return s.pending_resign, TERM_RESIGN
        # 2) free counters first — no movegen
        if s.ply >= self.cfg.max_plies:
            return "1/2-1/2", TERM_MAXPLIES
        try:
            hm = b.halfmove_clock
        except Exception:
            hm = 0
        if hm >= 150:
            return "1/2-1/2", TERM_SEVENTYFIVE
        if hm >= 100:
            return "1/2-1/2", TERM_FIFTY
        # 3) Zobrist repetition fast-path (§13): full rules only if plausible
        rep = s.rep_max
        if rep >= 5:
            return "1/2-1/2", TERM_FIVEFOLD
        if rep >= 3:
            return "1/2-1/2", TERM_THREEFOLD
        # tight maneuvering loop without progress -> honest loop draw.
        # Span check prevents killing legitimate play: the CURRENT position
        # must close a short cycle (<=24 plies) with no progress. rep_max
        # alone is not enough (it may belong to an older, settled repeat).
        try:
            h = _zobrist(b)
            ent = s.hash_counts.get(h) if h is not None else None
            if ent is not None and ent[0] >= 2 and hm < 40 \
                    and s.ply - ent[1] <= 24:
                return "1/2-1/2", TERM_LOOP
        except Exception:
            pass
        # 4) insufficient material only when few pieces remain
        if s.pieces <= 7:
            try:
                if b.is_insufficient_material():
                    return "1/2-1/2", TERM_INSUFFICIENT
            except Exception:
                pass
        # 5) mate / stalemate need movegen — checkmate first (most common
        # decisive terminal), then the draw leftovers
        try:
            if b.is_checkmate():
                return ("0-1" if b.turn == chess.WHITE else "1-0"), \
                    TERM_CHECKMATE
        except Exception:
            pass
        if rep >= 2 or hm >= 80 or s.pieces <= 7:
            try:
                if b.is_game_over(claim_draw=True):
                    try:
                        if b.is_stalemate():
                            return "1/2-1/2", TERM_STALEMATE
                    except Exception:
                        pass
                    return "1/2-1/2", TERM_OTHER
            except Exception:
                pass
        else:
            # fast stalemate probe would still cost movegen; defer until
            # plausible (checked above). Checkmate already covered.
            pass
        return None

    @staticmethod
    def _draw_class(s, result, termination):
        """GOOD/BAD/LOOP/MAX_PLIES/INSUFFICIENT/REPETITION draw (§26)."""
        if result != "1/2-1/2":
            return ""
        if termination == TERM_MAXPLIES:
            return ("BAD_DRAW" if s.max_abs_value >= 0.90
                    else "MAX_PLIES_DRAW")
        if termination in (TERM_THREEFOLD, TERM_FIVEFOLD):
            return "REPETITION_DRAW"
        if termination == TERM_LOOP:
            return "LOOP_DRAW"
        if termination == TERM_INSUFFICIENT:
            return "INSUFFICIENT_DRAW"
        if termination in (TERM_FIFTY, TERM_SEVENTYFIVE):
            return ("BAD_DRAW" if s.max_abs_value >= 0.90
                    else "REPETITION_DRAW")
        # quiet draws: bad only if someone was clearly winning
        return ("BAD_DRAW" if s.max_abs_value >= 0.90 else "GOOD_DRAW")

    def _finalize(self, s, result, termination):
        self.games_done += 1
        self.results[result] = self.results.get(result, 0) + 1
        self.term_counts[termination] = self.term_counts.get(
            termination, 0) + 1
        self.plies_finished.append(s.ply)
        bk = self.bucket_stats.setdefault(
            s.bucket, {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "plies": 0, "n": 0})
        bk[result] += 1
        bk["plies"] += s.ply
        bk["n"] += 1
        # A-perspective scoring (colors alternate by game id)
        if result == "1/2-1/2":
            self.score_a["draws"] += 1
            a_res = "d"
        elif (result == "1-0") == bool(s.a_white):
            self.score_a["wins"] += 1
            a_res = "wa"
        else:
            self.score_a["losses"] += 1
            a_res = "wb"
        ba = self.bucket_a.setdefault(
            s.bucket, {"wa": 0, "d": 0, "wb": 0, "plies": 0, "n": 0})
        ba[a_res] += 1
        ba["plies"] += s.ply
        ba["n"] += 1
        if a_res == "wa":
            self.won_plies_a.append(s.ply)
        draw_class = self._draw_class(s, result, termination)
        if draw_class:
            self.draw_classes[draw_class] = self.draw_classes.get(
                draw_class, 0) + 1
        # conversion v2 (§5): opportunities / success / failed / false
        if s.max_abs_value >= self.conv_thr:
            self.conv_opportunities += 1
            peak_drop = s.peak_value - min(s.min_after_peak, s.peak_value)
            if peak_drop >= 0.60 and s.min_after_peak < 0.30:
                # spike that collapsed and never returned: false signal,
                # not a real opportunity the model failed to convert
                self.conv_false_signals += 1
            elif result == "1/2-1/2":
                self.conv_failed += 1
                if s.peak_fen:
                    self.failed_peak_fens.append(
                        (s.peak_fen, s.peak_side_white, s.game_id))
            elif (result == "1-0") == bool(s.max_abs_side_white):
                self.conv_success += 1
            else:
                self.conv_failed += 1
                if s.peak_fen:
                    self.failed_peak_fens.append(
                        (s.peak_fen, s.max_abs_side_white, s.game_id))
        avg_conf = s.conf_sum / max(1, s.n_conf)
        a_lost = (a_res == "wb")
        # suspicious v2 (§21): high-conf loss, value-draw, failed conversion,
        # loops, sacrifice/attack collapse, big swing
        kinds = []
        if a_lost and s.min_conf >= 0.80:
            kinds.append("high_conf_loss")
        if result == "1/2-1/2" and s.max_abs_value >= 0.90:
            kinds.append("value_draw")
        if s.max_abs_value >= self.conv_thr and (
                (result == "1/2-1/2") or
                ((result == "1-0") != bool(s.max_abs_side_white))):
            kinds.append("failed_conversion")
        if s.rep_max >= 3 or (s.rep_max >= 2 and
                              termination == TERM_LOOP):
            kinds.append("loop")
        if a_lost and s.ka_max >= 0.60:
            kinds.append("attack_collapse")
        if s.max_swing >= 1.2:
            kinds.append("swing")
        score = ((1 - s.min_conf) * 0.4
                 + min(1.0, s.max_swing / 1.5) * 0.3
                 + (0.3 if kinds else 0.0))
        if kinds or score > 0.55:
            self._susp_n += 1
            heapq.heappush(self._susp,
                           (-score, self._susp_n,
                            {"fen": s.start_fen, "bucket": s.bucket,
                             "result": result, "plies": s.ply,
                             "min_conf": round(s.min_conf, 4),
                             "max_swing": round(s.max_swing, 4),
                             "avg_conf": round(avg_conf, 4),
                             "a_white": s.a_white,
                             "kinds": kinds,
                             "peak_fen": s.peak_fen,
                             "ka_max": round(s.ka_max, 3)}))
        if self.store and self.cfg.archive_mode != "none":
            self._pending_rows.append({
                "game_id": s.game_id, "model_a": self.model_a_name,
                "model_b": self.model_b_name, "a_white": s.a_white,
                "start_fen": s.start_fen, "bucket": s.bucket,
                "result": result, "plies": s.ply, "termination": termination,
                "avg_conf": round(avg_conf, 4),
                "min_conf": round(s.min_conf, 4),
                "moves": s.moves,
                "first_move": s.first_move, "first_conf": s.first_conf,
                "max_abs_value": round(s.max_abs_value, 4),
                "max_abs_side_white": s.max_abs_side_white,
                "draw_class": draw_class,
                "rep_max": s.rep_max,
                "loop_start_ply": s.loop_start_ply,
                "peak_fen": s.peak_fen,
            })

    def _flush(self):
        if self.store and self._pending_rows:
            self.store.bulk_insert_games(self.benchmark_id, self._pending_rows)
            self._pending_rows = []

    def suspicious(self, frac=None):
        """Top suspicious positions for HQ verification (§25)."""
        frac = self.suspicious_frac if frac is None else frac
        k = max(1, int(self.games_done * float(frac)))
        return [p for _, _, p in heapq.nsmallest(min(k, len(self._susp)),
                                                 self._susp)]

    @property
    def suspicious_frac(self):
        return self.cfg.suspicious_top_frac

    @staticmethod
    def _pct(sorted_vals, q):
        if not sorted_vals:
            return 0.0
        n = len(sorted_vals)
        pos = min(n - 1, max(0, int(round(q * (n - 1)))))
        return float(sorted_vals[pos])

    def plies_stats(self):
        """avg/median/p50/p90/p95/p99 + histogram buckets (§1, §79)."""
        vals = sorted(self.plies_finished)
        n = len(vals)
        buckets = {"lt40": 0, "b40_60": 0, "b60_80": 0, "b80_120": 0,
                   "b120_160": 0, "gt160": 0}
        for p in vals:
            if p < 40:
                buckets["lt40"] += 1
            elif p < 60:
                buckets["b40_60"] += 1
            elif p < 80:
                buckets["b60_80"] += 1
            elif p < 120:
                buckets["b80_120"] += 1
            elif p <= 160:
                buckets["b120_160"] += 1
            else:
                buckets["gt160"] += 1
        avg = sum(vals) / n if n else 0.0
        return {"n": n, "average_plies": round(avg, 1),
                "median_plies": self._pct(vals, 0.50),
                "p50": self._pct(vals, 0.50), "p90": self._pct(vals, 0.90),
                "p95": self._pct(vals, 0.95), "p99": self._pct(vals, 0.99),
                "shortest": vals[0] if vals else 0,
                "longest": vals[-1] if vals else 0,
                "histogram": buckets}

    def term_rates(self):
        n = max(1, self.games_done)
        return {k: round(v / n * 100, 2)
                for k, v in sorted(self.term_counts.items())}

    def throughput(self):
        dt = max(1e-9, time.perf_counter() - self.t0)
        n = max(1, self.games_done)
        decisive = self.games_done - self.results.get("1/2-1/2", 0)
        draws = self.results.get("1/2-1/2", 0)
        maxplies = self.term_counts.get(TERM_MAXPLIES, 0)
        return {"games": self.games_done, "moves": self.moves_done,
                "inferences": self.inferences_done,
                "positions": self.engine.positions,
                "games_per_sec": self.games_done / dt,
                "moves_per_sec": self.moves_done / dt,
                "decisions_per_sec": self.neural_moves / dt,
                "positions_per_sec": self.engine.positions / dt,
                "active_games": len([s for s in self.slots if s is not None]),
                "completed_games": self.games_done,
                "decisive_rate": round(decisive / n * 100, 2),
                "draw_rate": round(draws / n * 100, 2),
                "max_plies_rate": round(maxplies / n * 100, 2),
                "elapsed_s": dt}

    def run(self, total_games, progress_every_s=3.0, progress_cb=None):
        self._target = int(total_games)
        # never hold more live slots than remaining games (exact counts)
        if len(self.slots) > self._target:
            del self.slots[self._target:]
        last = time.perf_counter()
        while self.games_done < total_games and self.slots:
            self.tick()
            now = time.perf_counter()
            if progress_cb and now - last >= progress_every_s:
                last = now
                progress_cb(self.games_done, total_games, self.throughput())
        self._flush()
        return self.throughput()
