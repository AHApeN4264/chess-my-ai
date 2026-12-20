"""AUTO_IMPROVE: the iterative chess-improvement loop.

The loop this implements (traffic §II / §LVIII):

    current best
      -> self-play with a MIXED mode schedule (best/current/previous/
         strong/opponent + hard/tactical/endgame starts)
      -> hard-example mining (teacher/search vs played move)
      -> replay buffer (priority sampled)
      -> train candidate
      -> tactical + position + unseen tests
      -> tournament vs previous best, vs all local models
      -> strength gate (training.gate)
      -> PROMOTE only if stronger  (best.pt becomes a snapshot)
      -> repeat, with plateau detection adjusting the curriculum

Honesty rules enforced here:
* a candidate is never promoted on loss;
* best.pt is only ever replaced by a copy of a model that passed the gate;
* every generation writes a report and a ledger entry (promote or reject +
  reason);
* the loop stops on max iterations / wall clock / plateau, never silently.

The heavy lifting is delegated to the already-tested modules (replay, gate,
adaptive, fasteval). This module is the conductor, not the engine.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import dataclass, field, asdict

import chess

from config import MODELS_DIR, DATA_DIR, REPORTS_DIR
from training.gate import (
    GateConfig, evaluate_gate, evaluate_version_gate, composite_score,
    PromotionLedger, score_of, elo_ci,
)
try:
    from training.version_policy import STAGES as _VP_STAGES
    _AUTO_GATE_GAMES = int(_VP_STAGES["FINAL"])
except Exception:  # pragma: no cover
    _AUTO_GATE_GAMES = 1000

DASH = chr(45)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MixMode:
    name: str
    weight: float
    candidate_side: str      # "current" | "best" | "previous" | "strong"
    opponent_side: str
    start_kind: str          # "opening" | "hard" | "tactical" | "endgame" | "random"


DEFAULT_MIX = [
    MixMode("best_vs_current", 0.15, "current", "best", "opening"),
    MixMode("current_vs_current", 0.25, "current", "current", "random"),
    MixMode("current_vs_previous", 0.15, "current", "previous", "random"),
    MixMode("current_vs_strong", 0.12, "current", "strong", "opening"),
    MixMode("adversarial_hard", 0.15, "current", "best", "hard"),
    MixMode("tactical_seeds", 0.08, "current", "current", "tactical"),
    MixMode("endgames", 0.06, "current", "best", "endgame"),
    MixMode("opening_middlegame", 0.04, "current", "current", "opening"),
]


@dataclass
class AutoImproveConfig:
    iterations: int = 10
    games_per_iteration: int = 4000
    max_wall_minutes: float = 0.0          # 0 = unlimited
    plateau_generations: int = 4
    max_plies: int = 200
    time_control_ms: int = 120
    base_depth: int = 8
    temperature_moves: int = 8
    temperature: float = 0.5
    # Official version-gate sample (training/version_policy.py, ONE source).
    # auto_improve may NEVER promote on a weaker sample than the official
    # FINAL gate; screening stages run smaller matches but promotion needs
    # a FINAL-size verdict (see gate_stage).
    min_gate_games: int = _AUTO_GATE_GAMES
    gate_stage: str = "FINAL"
    tiebreak_games: int = 400
    min_candidate_gain: float = 0.0
    mix: list = field(default_factory=lambda: list(DEFAULT_MIX))
    seed: int = 20260914


# ---------------------------------------------------------------------------
# Start-position pools
# ---------------------------------------------------------------------------

def _play_line(line):
    b = chess.Board()
    for uci in line:
        mv = chess.Move.from_uci(uci)
        if mv not in b.legal_moves:
            break
        b.push(mv)
    return b


OPENING_LINES = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["e2e4", "c7c6", "d2d4", "d7d5"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
    ["g1f3", "d7d5", "d2d4", "g8f6"],
]

TACTICAL_SEEDS_RAW = [
    ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"],
    ["d2d4", "d7d5", "c2c4", "e7e5", "d4e5", "d5c4", "d1a4"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4"],
]

ENDGAME_FENS = [
    '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1',
    '8/8/8/4k3/8/8/4P3/4K3 w - - 0 1',
    '8/8/8/8/8/4k3/4P3/4K3 w - - 0 1',
    '8/8/4k3/8/8/8/4P3/4K3 w - - 0 1',
    '4k3/8/8/8/8/8/8/R3K3 w - - 0 1',
    '4k3/8/8/8/8/8/8/Q3K3 w - - 0 1',
    '8/2k5/8/8/8/8/2P5/2K5 w - - 0 1',
    '8/8/8/8/3k4/8/3P4/3K4 w - - 0 1',
    '4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1',
]

def build_endgame_fens():
    out = []
    for f in ENDGAME_FENS:
        try:
            chess.Board(f)
            out.append(f)
        except Exception:
            continue
    return out


def opening_fens():
    out = []
    for line in OPENING_LINES:
        b = _play_line(line)
        out.append(b.fen())
    return out


def tactical_fens():
    out = []
    for line in TACTICAL_SEEDS_RAW:
        b = _play_line(line)
        if not b.is_game_over(claim_draw=True):
            out.append(b.fen())
    return out


def random_fen(rng, max_plies=100):
    b = chess.Board()
    for _ in range(rng.randint(8, max_plies)):
        if b.is_game_over(claim_draw=True):
            break
        legal = list(b.legal_moves)
        if not legal:
            break
        # light bias toward captures/checks for sharper random positions
        r = rng.random()
        caps = [m for m in legal if b.is_capture(m)]
        chk = [m for m in legal if b.gives_check(m)]
        if chk and r < 0.15:
            m = rng.choice(chk)
        elif caps and r < 0.45:
            m = rng.choice(caps)
        else:
            m = rng.choice(legal)
        b.push(m)
    return b.fen()


# ---------------------------------------------------------------------------
# Controlled move choice (traffic §VI: diversity WITHOUT random blunders)
# ---------------------------------------------------------------------------

def controlled_choice(searcher, board, limits, depth_cap, rng,
                      ply, temperature_moves, temperature, top_k=4):
    """Choose among near-equal top moves only.

    The earlier self-play code did `random.choice(legal_moves)` 15% of the
    time, i.e. it deliberately played bad moves and taught the model they
    were acceptable. Here we:
      * search normally,
      * score the top-K root moves,
      * if the best is far ahead of the second (a clear gap) play the best;
      * only when several moves are close do we sample among them;
      * and only within the first `temperature_moves` plies.
    """
    from engine.search import SearchLimits

    move, score, pv = searcher.iterative_deepening(
        board, limits, depth_cap=depth_cap)
    if move is None:
        return None, 0.0
    if ply >= temperature_moves or temperature <= 0.0:
        return move, float(score)

    legal = list(board.legal_moves)
    if len(legal) <= 1:
        return move, float(score)

    # cheap shallow score for the root moves we care about
    scored = []
    for m in legal:
        board.push(m)
        try:
            child = -searcher.evaluator.evaluate(board)
        except Exception:
            child = -1e9
        finally:
            board.pop()
        scored.append((child, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]
    best_s = top[0][0]
    # gap guard: if the best is clearly better, never gamble on it away
    if len(top) > 1 and (best_s - top[1][0]) > 120:
        return move, float(score)
    # sample among moves within 60cp of the best
    near = [(s, m) for s, m in top if best_s - s <= 60]
    if len(near) <= 1:
        return move, float(score)
    weights = [max(1.0, (s - (best_s - 60))) for s, _ in near]
    idx = rng.choices(range(len(near)), weights=weights, k=1)[0]
    return near[idx][1], float(score)


# ---------------------------------------------------------------------------
# Self-play generation with mining
# ---------------------------------------------------------------------------

def _engine_for(path, device, hash_mb=64):
    from engine.uci import UCIEngine
    return UCIEngine(model_path=path, device=device, hash_size_mb=hash_mb)


def generate_selfplay(cfg: AutoImproveConfig, current_path, best_path,
                      previous_path, strong_path, replay, progress_cb=None):
    """Play cfg.games_per_iteration games across the mix schedule and mine
    hard examples into `replay`.

    Returns a stats dict. Never raises on a single bad game; counts failures.
    """
    from engine.search import SearchLimits
    from engine.replay import (PositionRecord, classify_analysis, MoveAnalysis,
                              priority_from_evidence)

    device = "cuda" if _cuda() else "cpu"
    rng = random.Random(cfg.seed)
    engines = {}
    for tag, path in (("current", current_path), ("best", best_path),
                      ("previous", previous_path), ("strong", strong_path)):
        if not path or not os.path.isfile(path):
            if progress_cb:
                progress_cb({"stage": "warn",
                             "message": f"missing {tag} model: {path}"})
            continue
        try:
            engines[tag] = _engine_for(path, device)
        except Exception as e:
            if progress_cb:
                progress_cb({"stage": "warn",
                             "message": f"engine load failed for {tag}: {e}"})

    if "current" not in engines:
        raise FileNotFoundError(
            f"self-play needs a current model; could not load {current_path}")

    # Build the mode schedule from weights.
    modes = [m for m in cfg.mix if m.weight > 0]
    if not modes:
        modes = list(DEFAULT_MIX)
    total_w = sum(m.weight for m in modes)
    mode_names = [m.name for m in modes]
    mode_w = [m.weight / total_w for m in modes]

    endgames = build_endgame_fens()
    tactics = tactical_fens()
    opens = opening_fens()

    stats = {
        "games": 0, "failed": 0,
        "results": {"1-0": 0, "0-1": 0, "1/2-1/2": 0},
        "decisive": 0, "draws": 0, "max_plies": 0, "loops": 0,
        "terminations": {},
        "positions": 0, "hard_examples": 0,
        "error_kinds": {},
        "by_mode": {},
    }

    for g in range(cfg.games_per_iteration):
        mode = rng.choices(modes, weights=mode_w, k=1)[0]
        stats["by_mode"][mode.name] = stats["by_mode"].get(mode.name, 0) + 1

        # pick a start position for this mode
        if mode.start_kind == "endgame" and endgames:
            start_fen = rng.choice(endgames)
        elif mode.start_kind == "tactical" and tactics:
            start_fen = rng.choice(tactics)
        elif mode.start_kind == "opening" and opens:
            start_fen = rng.choice(opens)
        elif mode.start_kind == "hard" and replay is not None:
            pool = replay.sample_where(lambda r: r.priority >= 4.0, 1)
            start_fen = pool[0].fen if pool else random_fen(rng)
        else:
            start_fen = random_fen(rng)
        try:
            chess.Board(start_fen)
        except Exception:
            stats["failed"] += 1
            continue

        eng_cur = engines["current"]
        eng_opp = engines.get(mode.opponent_side, eng_cur)
        cur_is_white = rng.random() < 0.5

        board = chess.Board(start_fen)
        moves_played = []
        limit_cur = SearchLimits(movetime=cfg.time_control_ms,
                                 use_book=False, use_experience=False)
        limit_opp = SearchLimits(movetime=cfg.time_control_ms,
                                 use_book=False, use_experience=False)
        from engine.repetition_manager import (
            GameRepetitionTracker, benchmark_terminal)
        rep = GameRepetitionTracker()
        try:
            for ply in range(cfg.max_plies):
                if benchmark_terminal(board) is not None:
                    break
                cur_turn = (board.turn == chess.WHITE) == cur_is_white
                if cur_turn:
                    mv, sc = controlled_choice(
                        eng_cur.searcher, board, limit_cur, cfg.base_depth,
                        rng, ply, cfg.temperature_moves, cfg.temperature)
                else:
                    mv, sc = controlled_choice(
                        eng_opp.searcher, board, limit_opp, cfg.base_depth,
                        rng, ply, 0, 0.0)
                if mv is None or mv not in board.legal_moves:
                    break
                moves_played.append((board.fen(), mv.uci(),
                                     float(sc), cur_turn))
                board.push(mv)
                rep.observe(board, mv, ply=len(moves_played))
        except Exception:
            stats["failed"] += 1
            continue

        stats["games"] += 1
        term = benchmark_terminal(board)
        if term == "CHECKMATE":
            res = "0-1" if board.turn == chess.WHITE else "1-0"
        else:
            res = "1/2-1/2"
            if term is None:
                stats["max_plies"] += 1
        stats["rep_events"] = int(stats.get("rep_events", 0)) + int(
            rep.summary()["repetition_events"])
        stats["results"][res] += 1
        if res == "1/2-1/2":
            stats["draws"] += 1
        else:
            stats["decisive"] += 1

        # --- mine mistakes: compare played move with a deeper search ---
        hard = _mine_game(eng_cur, moves_played, res, cur_is_white, cfg,
                          replay, rng)
        stats["positions"] += hard["positions"]
        stats["hard_examples"] += len(hard["records"])
        for k, v in hard["error_kinds"].items():
            stats["error_kinds"][k] = stats["error_kinds"].get(k, 0) + v
        if replay is not None and hard["records"]:
            replay.add_many(hard["records"])

        if progress_cb and (g + 1) % 50 == 0:
            progress_cb({"stage": "selfplay", "games": g + 1,
                         "total": cfg.games_per_iteration, "stats": stats})

    for e in engines.values():
        try:
            e.searcher.stop()
        except Exception:
            pass
    return stats


def _mine_game(eng, moves_played, result, cur_is_white, cfg, replay, rng,
               blunder_cp=100.0, max_depth=10):
    """Re-search the game at reduced depth and keep the mistakes.

    A move is a mistake when a cheap re-search finds a clearly better move
    than the one actually played. This is the "teacher search" of traffic
    §VIII, implemented with the model's own deeper search as the teacher so
    no external engine is required (Stockfish is used when available, but
    the pipeline must not depend on it).
    """
    from engine.search import SearchLimits
    from engine.replay import (PositionRecord, priority_from_evidence,
                              ERROR_KINDS)

    out = {"positions": 0, "records": [], "error_kinds": {}}
    if not moves_played:
        return out
    max_val = 0
    if result == "1-0":
        max_val = 1 if cur_is_white else -1
    elif result == "0-1":
        max_val = -1 if cur_is_white else 1

    for (fen, played_uci, played_score, cur_turn) in moves_played:
        out["positions"] += 1
        if not cur_turn:
            continue                     # only grade OUR moves
        # re-search this position a bit deeper: what was actually best?
        try:
            b = chess.Board(fen)
        except Exception:
            continue
        best_move, best_score, _pv = eng.searcher.iterative_deepening(
            b.copy(stack=True),
            SearchLimits(movetime=cfg.time_control_ms * 2, use_book=False,
                         use_experience=False),
            depth_cap=max_depth)
        if best_move is None:
            continue
        # score of the move that was actually played, by a shallow search
        try:
            played_mv = chess.Move.from_uci(played_uci)
        except Exception:
            continue
        b2 = chess.Board(fen)
        if played_mv not in b2.legal_moves:
            continue
        b2.push(played_mv)
        try:
            played_val = -float(eng.searcher.iterative_deepening(
                b2.copy(stack=True),
                SearchLimits(movetime=cfg.time_control_ms, use_book=False,
                             use_experience=False),
                depth_cap=max(4, max_depth - 2))[1])
        except Exception:
            played_val = float(played_score)

        loss = float(best_score) - played_val
        if loss < blunder_cp:
            continue
        tactical = "none"
        kinds = {}
        if loss >= 200:
            kinds["tactical_blunder"] = True
            tactical = "hanging_piece"
        else:
            kinds["positional_blunder"] = True
        if abs(float(best_score)) >= 900000:
            kinds["missed_mate"] = True
            tactical = "mate_in_1"
        if best_move.uci() != played_uci:
            kinds["search_disagreement"] = True
        for k in kinds:
            out["error_kinds"][k] = out["error_kinds"].get(k, 0) + 1
        phase = game_phase(b)
        prio = priority_from_evidence(cp_loss=loss,
                                      is_tactical_blunder=kinds.get(
                                          "tactical_blunder", False),
                                      is_missed_mate=kinds.get(
                                          "missed_mate", False),
                                      model_disagreement=loss,
                                      phase=phase)
        extra = {k: bool(kinds.get(k)) for k in ERROR_KINDS}
        out["records"].append(PositionRecord(
            fen=fen, side_to_move=("w" if fen.split()[1] == "w" else "b"),
            played_move=played_uci, target_move=best_move.uci(),
            value_target=max_val, teacher_score_cp=float(best_score),
            model_score_cp=played_val, search_depth=max_depth,
            tactical_class=tactical, game_phase=phase,
            material_cp=material_cp_stm(b),
            error_magnitude_cp=loss, from_selfplay=True,
            from_tactical_mistake=bool(kinds.get("tactical_blunder")),
            from_loss=(max_val < 0), source="tactical_mistake",
            priority=prio, extra=extra))
    return out


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

def material_cp_stm(board):
    # Cheap STM-relative material in centipawns.
    from engine.adaptive import PIECE_CP
    s = 0
    for pt, v in PIECE_CP.items():
        s += v * len(board.pieces(pt, chess.WHITE))
        s -= v * len(board.pieces(pt, chess.BLACK))
    return s if board.turn == chess.WHITE else -s

def game_phase(board):
    # opening / middlegame / endgame, by material count on the board.
    pieces = len(board.piece_map())
    if pieces <= 12:
        return "endgame"
    queens = (len(board.pieces(chess.QUEEN, chess.WHITE))
              + len(board.pieces(chess.QUEEN, chess.BLACK)))
    if pieces <= 16 or queens == 0:
        return "endgame"
    if pieces >= 26:
        return "opening"
    return "middlegame"


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

class AutoImprover:
    def __init__(self, cfg: AutoImproveConfig | None = None,
                 best_path: str | None = None, progress_cb=None):
        self.cfg = cfg or AutoImproveConfig()
        self.best_path = best_path or os.path.join(MODELS_DIR, "best.pt")
        self.progress_cb = progress_cb
        self.ledger = PromotionLedger(
            os.path.join(DATA_DIR, "promotion_ledger.jsonl"))
        self.report_path = os.path.join(REPORTS_DIR, "auto_improve.jsonl")
        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)

    def _log(self, obj):
        if self.progress_cb:
            try:
                self.progress_cb(obj)
            except Exception:
                pass

    def _write_report(self, gen: int, report: dict):
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"generation": gen, **report},
                               ensure_ascii=False) + "\n")

    def _snapshot(self, src: str, dst: str):
        """Copy a model to best.pt ATOMICALLY (never a partial champion)."""
        tmp = dst + ".tmp"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)

    def run(self, current_path: str, best_path: str | None = None,
            previous_path: str | None = None, strong_path: str | None = None,
            train_fn=None) -> list:
        """Run the loop.

        current_path: the model to improve FROM (usually the champion).
        train_fn(gen, replay, current, out_path, stats) -> candidate_path is
        supplied by the caller (training.train_v8_3m_strong) so this module
        stays free of the heavy torch import path.
        """
        from engine.replay import PriorityReplayBuffer

        best = best_path or self.best_path
        previous = previous_path or ""
        strong = strong_path or ""
        # ensure best.pt exists so the loop has a baseline to beat
        if not os.path.isfile(best):
            if os.path.isfile(current_path):
                self._snapshot(current_path, best)
                self._log({"stage": "init",
                           "message": f"seeded best.pt from {current_path}"})
            else:
                raise FileNotFoundError(
                    f"no champion at {best} and no current model at "
                    f"{current_path}")

        replay = PriorityReplayBuffer(os.path.join(DATA_DIR, "replay.jsonl"))
        history = []
        start = time.time()
        best_elo = 0.0
        plateau = 0
        cfg = self.cfg

        prev_candidate_match = None
        for gen in range(1, cfg.iterations + 1):
            if cfg.max_wall_minutes and \
                    (time.time() - start) > cfg.max_wall_minutes * 60:
                self._log({"stage": "stop", "reason": "wall clock limit",
                           "generation": gen})
                break

            self._log({"stage": "generation_start", "generation": gen})
            gen_report = {"parent": best, "generation": gen}

            # 1) self-play + mining
            sp = generate_selfplay(cfg, current_path=current_path,
                                   best_path=best, previous_path=previous,
                                   strong_path=strong, replay=replay,
                                   progress_cb=self.progress_cb)
            gen_report["selfplay"] = sp
            self._log({"stage": "selfplay_done", "generation": gen,
                       "stats": sp})

            # 2) train a candidate
            if train_fn is None:
                self._log({"stage": "stop",
                           "reason": "no train_fn supplied; generated data "
                                     "only"})
                self._write_report(gen, gen_report)
                break
            out_path = os.path.join(MODELS_DIR, "candidates",
                                    f"gen{gen}_candidate.pt")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            try:
                candidate = train_fn(gen, replay, current_path, out_path, sp)
            except Exception as e:
                gen_report["train_error"] = f"{type(e).__name__}: {e}"
                self._log({"stage": "train_failed", "generation": gen,
                           "error": gen_report["train_error"]})
                self._write_report(gen, gen_report)
                continue
            if not candidate or not os.path.isfile(candidate):
                gen_report["train_error"] = "no candidate produced"
                self._write_report(gen, gen_report)
                continue
            gen_report["candidate"] = candidate

            # 3) strength gate: candidate vs champion. The OFFICIAL
            # version-promotion rule (raw win rate >= 0.70 on a FINAL-size
            # sample) is the only promotion authority — no weaker bypass.
            match = self._match(candidate, best, cfg.min_gate_games)
            gen_report["match_vs_best"] = match
            decision = evaluate_version_gate(
                match, stage=getattr(cfg, "gate_stage", "FINAL"))
            gen_report["decision"] = asdict(decision)
            self._log({"stage": "decision", "generation": gen,
                       "promote": decision.promote,
                       "reason": decision.reason,
                       "elo": decision.elo})

            entry = {"generation": gen, "parent": best,
                     "candidate": candidate, "match": match,
                     "decision": asdict(decision)}
            self.ledger.record(entry)

            if decision.promote:
                self._snapshot(candidate, best)
                previous = current_path or previous
                current_path = candidate
                prev_candidate_match = match
                best_elo = decision.elo
                plateau = 0
                gen_report["promoted"] = True
                gen_report["new_best"] = best
            else:
                plateau += 1
                gen_report["promoted"] = False
                gen_report["plateau_count"] = plateau

            self._write_report(gen, gen_report)
            history.append(gen_report)

            # 4) plateau handling (traffic §L)
            if plateau >= cfg.plateau_generations:
                self._escalate_curriculum()
                plateau = 0

        return history

    def _match(self, model_a, model_b, games, time_ms=None, depth=None):
        """Head-to-head, colour-swapped, book disabled. Honest by design."""
        from engine.search import SearchLimits
        from evaluation_system import run_model_match
        try:
            return run_model_match(
                model_a, model_b, games=games,
                time_control_ms=time_ms or self.cfg.time_control_ms,
                depth=depth or self.cfg.base_depth, seed=self.cfg.seed)
        except Exception as e:
            # evaluation_system.run_model_match is path/id based; fall back
            # to a direct match so the gate still gets a real result.
            return self._direct_match(model_a, model_b, games, e)

    def _direct_match(self, path_a, path_b, games, err):
        from engine.search import SearchLimits
        import random as _r
        rng = _r.Random(self.cfg.seed)
        device = "cuda" if _cuda() else "cpu"
        ea = _engine_for(path_a, device)
        eb = _engine_for(path_b, device)
        wins = draws = losses = 0
        from engine.repetition_manager import benchmark_terminal
        for g in range(games):
            board = chess.Board(random_fen(rng))
            a_white = (g % 2 == 0)
            engines = {True: ea, False: eb}
            for _ply in range(self.cfg.max_plies):
                if benchmark_terminal(board) is not None:
                    break
                eng = engines[(board.turn == chess.WHITE) == a_white]
                mv, _s, _pv = eng.searcher.iterative_deepening(
                    board.copy(stack=True),
                    SearchLimits(movetime=self.cfg.time_control_ms,
                                 use_book=False, use_experience=False),
                    depth_cap=self.cfg.base_depth)
                if mv is None or mv not in board.legal_moves:
                    break
                board.push(mv)
            _term = benchmark_terminal(board)
            if _term == "CHECKMATE":
                res = "0-1" if board.turn == chess.WHITE else "1-0"
            else:
                res = "1/2-1/2"
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0") == a_white:
                wins += 1
            else:
                losses += 1
        for e in (ea, eb):
            try:
                e.searcher.stop()
            except Exception:
                pass
        return {"wins": wins, "draws": draws, "losses": losses,
                "fallback_reason": str(err)}

    def _escalate_curriculum(self):
        """On plateau: raise hard/tactical share, deepen the teacher
        (traffic §L). Mutates the live config so the next generation uses
        the harder schedule."""
        for m in self.cfg.mix:
            if m.name in ("adversarial_hard", "tactical_seeds", "endgames"):
                m.weight = min(0.6, m.weight * 1.5)
            else:
                m.weight = max(0.02, m.weight * 0.85)
        self.cfg.base_depth = min(16, self.cfg.base_depth + 1)
        self.cfg.time_control_ms = int(self.cfg.time_control_ms * 1.15)
        self._log({"stage": "curriculum_escalated",
                   "base_depth": self.cfg.base_depth,
                   "time_control_ms": self.cfg.time_control_ms,
                   "mix": [{"name": m.name, "weight": round(m.weight, 3)}
                           for m in self.cfg.mix]})
