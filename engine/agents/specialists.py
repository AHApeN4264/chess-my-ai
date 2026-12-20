"""Individual council agents. All algorithmic / search-based / NN-assisted,
deterministic. No LLM on the move path (LLM is offline-only: post-game
diagnosis, explanations, training-failure analysis).
"""

from __future__ import annotations

import chess

from engine.agents.base import (
    Agent, AgentContext, AgentResult, CandidateMove, MATE_SCORE,
    material_cp_stm, uci_of,
)


class LegalityAgent(Agent):
    """Absolute veto: illegal / self-check / bad castle / bad promotion."""
    name = "legality"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        legal = set(ctx.board.legal_moves)
        for c in ctx.candidates:
            u = uci_of(c.move)
            if c.move not in legal:
                res.vetoes.append((u, "illegal_move"))
                continue
            # python-chess quirk: king captures pass the generator but are
            # illegal in real chess (and corrupt downstream analysis with
            # kingless boards). Absolute veto here.
            try:
                victim = ctx.board.piece_at(c.move.to_square)
                if victim is not None and victim.piece_type == chess.KING:
                    res.vetoes.append((u, "king_capture"))
                    continue
            except Exception:
                res.vetoes.append((u, "push_failed"))
                continue
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
                if b.is_attacked_by(not ctx.board.turn,
                                    b.king(ctx.board.turn)):
                    res.vetoes.append((u, "self_check"))
            except Exception:
                res.vetoes.append((u, "push_failed"))
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class MateHunterAgent(Agent):
    """Proven mate always wins; faster mate preferred at equal guarantee.
    Also vetoes candidates that allow forced mate against us (mate-in-1)."""
    name = "mate"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            if b.is_checkmate():
                # shorter mate = bigger bonus (mate_distance via ply=1 here)
                res.deltas[u] = res.deltas.get(u, 0.0) + MATE_SCORE
                res.info[u] = {"mate": "mate_in_1"}
                continue
            if b.is_stalemate():
                continue  # draw_guard handles stalemate-while-winning
            # mate-in-2 probe: our check + every reply still mated (bounded)
            if b.is_check() and not self.expensive:
                mates_all = True
                for reply in list(b.legal_moves)[:32]:
                    if ctx.out_of_time():
                        mates_all = False
                        break
                    b2 = b.copy(stack=False)
                    try:
                        b2.push(reply)
                    except Exception:
                        continue
                    # do we mate on the next move?
                    mated = False
                    for m2 in b2.legal_moves:
                        b3 = b2.copy(stack=False)
                        try:
                            b3.push(m2)
                        except Exception:
                            continue
                        if b3.is_checkmate():
                            mated = True
                            break
                        if ctx.out_of_time():
                            break
                    if not mated:
                        mates_all = False
                        break
                if mates_all:
                    res.deltas[u] = res.deltas.get(u, 0.0) + MATE_SCORE - 1000
                    res.info[u] = {"mate": "mate_in_2"}
            # opponent mate-in-1 threat after our move -> veto
            if not b.is_game_over():
                for reply in b.legal_moves:
                    b2 = b.copy(stack=False)
                    try:
                        b2.push(reply)
                    except Exception:
                        continue
                    if b2.is_checkmate():
                        res.vetoes.append((u, "allows_mate_in_1"))
                        break
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class TacticalAgent(Agent):
    """Looks for a tactical refutation of the proposed move: en-prise
    pieces, back-rank collapse, hanging queen/rook."""
    name = "tactical"
    expensive = True

    def _en_prise(self, board: chess.Board, color: bool) -> int:
        """Worst hanging-piece loss (cp) for `color` to move's opponent."""
        worst = 0
        for sq in chess.SQUARES:
            pc = board.piece_at(sq)
            if pc is None or pc.color != color:
                continue
            if pc.piece_type == chess.KING:
                continue
            attackers = board.attackers(not color, sq)
            if not attackers:
                continue
            defenders = board.attackers(color, sq)
            if defenders:
                continue
            from engine.agents.base import PIECE_CP
            worst = max(worst, PIECE_CP.get(pc.piece_type, 0))
        return worst

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        us = ctx.board.turn
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            loss = self._en_prise(b, us)
            if loss >= 900:
                res.vetoes.append((u, f"hangs_queen_{loss}"))
                res.info[u] = {"tactical": "FAIL", "hangs": loss}
            elif loss >= 500:
                res.deltas[u] = res.deltas.get(u, 0.0) - loss
                res.info[u] = {"tactical": "RISKY", "hangs": loss}
            else:
                res.info[u] = {"tactical": "PASS", "hangs": loss}
            # back-rank: our king on back rank, no escape, enemy rook/queen
            try:
                ksq = b.king(us)
                rank = chess.square_rank(ksq) if ksq is not None else -1
                home = 0 if us == chess.WHITE else 7
                if rank == home:
                    esc = [s for s in chess.SQUARES
                           if chess.square_rank(s) == home and
                           b.piece_at(s) is None]
                    if not esc and any(
                            p.piece_type in (chess.ROOK, chess.QUEEN)
                            and p.color != us
                            for p in b.piece_map().values()):
                        res.deltas[u] = res.deltas.get(u, 0.0) - 60
                        res.info[u] = {**res.info.get(u, {}),
                                       "back_rank": "weak"}
            except Exception:
                pass
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class OpponentAgent(Agent):
    """'What is the strongest opponent response?' Never score a move
    before the enemy reply. Minimum: candidate -> best reply -> our eval."""
    name = "opponent"
    expensive = True

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        try:
            _fut = {r.get("move"): r for r in
                    (ctx.shared.get("future") or {}).get("candidates", [])}
        except Exception:
            _fut = {}
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            if b.is_game_over():
                res.info[u] = {"opponent_reply": None, "reply_eval": 0.0}
                continue
            # §103 compute sharing: FutureLinePlanner already verified
            # replies with real searches. High-confidence future evidence
            # is reused (bounded loop skipped); low-confidence futures
            # only narrow the reply set. Worst case always wins (§72).
            _fr = _fut.get(u) or {}
            _fconf = float(_fr.get("confidence", 0.0) or 0.0)
            _frep = _fr.get("refutation")
            best_reply, best_val = None, None
            _shared_hit = False
            _advisory = bool(ctx.shared.get("future_advisory", True))
            if _frep is not None and int(
                    _fr.get("replies_considered", 0) or 0) > 0 \
                    and _fconf >= 0.5 and not _advisory:
                best_val = float(_frep)
                _shared_hit = True
                try:
                    _rr = _fr.get("refutation_reply")
                    best_reply = chess.Move.from_uci(_rr) \
                        if _rr else None
                    if best_reply is not None and \
                            best_reply not in b.legal_moves:
                        best_reply = None
                except Exception:
                    best_reply = None
            if not _shared_hit:
                for reply in list(b.legal_moves)[:48]:
                    if ctx.out_of_time():
                        break
                    b2 = b.copy(stack=False)
                    try:
                        b2.push(reply)
                    except Exception:
                        continue
                    if b2.is_checkmate():
                        best_reply, best_val = reply, -MATE_SCORE
                        break
                    v = ctx.cached_eval(b2)
                    if v is None:
                        v = material_cp_stm(b2)
                    # v is STM for side to move (us after reply) -> negate
                    # to candidate STM perspective
                    val = -float(v)
                    if best_val is None or val < best_val:
                        best_val, best_reply = val, reply
            if _shared_hit and best_val is not None:
                # safety floor: own 8-reply spot check can only LOWER
                # (strengthen the refutation), never raise it.
                try:
                    for reply in list(b.legal_moves)[:8]:
                        if ctx.out_of_time():
                            break
                        b2 = b.copy(stack=False)
                        try:
                            b2.push(reply)
                        except Exception:
                            continue
                        if b2.is_checkmate():
                            best_reply, best_val = reply, -MATE_SCORE
                            break
                        v = ctx.cached_eval(b2)
                        if v is None:
                            v = material_cp_stm(b2)
                        val = -float(v)
                        if val < best_val:
                            best_val, best_reply = val, reply
                except Exception:
                    pass
            res.info[u] = {"opponent_reply":
                           (best_reply.uci() if best_reply else None),
                           "reply_eval": round(float(best_val or 0.0), 1),
                           "future_shared": bool(_shared_hit),
                           "future_conf": round(_fconf, 3)}
            # store for blunder/conversion agents (shared, no recompute)
            ctx.shared.setdefault("opponent_reply", {})[u] = {
                "move": best_reply.uci() if best_reply else None,
                "eval": float(best_val or 0.0)}
            # reward moves whose worst reply is still good
            res.deltas[u] = res.deltas.get(u, 0.0) + max(
                -150.0, min(150.0, float(best_val or 0.0) * 0.15))
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class BlunderGuardianAgent(Agent):
    """Veto on gross blunders: queen/rook loss, forced mate, eval collapse
    after the best reply."""
    name = "blunder"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        replies = ctx.shared.get("opponent_reply", {})
        for c in ctx.candidates:
            u = uci_of(c.move)
            rep = replies.get(u)
            if not rep:
                continue
            if rep["eval"] <= -MATE_SCORE + 1:
                res.vetoes.append((u, "forced_mate_against_us"))
                continue
            collapse = float(c.base_score) - float(rep["eval"])
            if collapse >= 800:
                res.vetoes.append((u, f"eval_collapse_{int(collapse)}"))
            elif collapse >= 400:
                res.deltas[u] = res.deltas.get(u, 0.0) - (collapse - 400)
            res.info[u] = {"collapse": round(collapse, 1)}
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class RepetitionAgent(Agent):
    """Authoritative-history view: occurrence count, cycle estimate,
    shuffle score, non-repeating alternatives. Uses the single passed-in
    history (repetition_manager stays the authority — no duplication)."""
    name = "repetition"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        for c in ctx.candidates:
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
                key = b.fen().split()[0]
            except Exception:
                continue
            count = int(ctx.history_counts.get(key, 0))
            res.info[u] = {"occurrences": count,
                           "repetition_risk": min(1.0, count / 3.0)}
            if count >= 2:
                res.deltas[u] = res.deltas.get(u, 0.0) - 120 * count
        try:
            alts = [uci_of(c.move) for c in ctx.candidates
                    if int(ctx.history_counts.get(
                        self._key_after(ctx, c), 0)) == 0]
            res.info["_alternatives_non_repeating"] = alts
        except Exception:
            pass
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res

    @staticmethod
    def _key_after(ctx: AgentContext, c: CandidateMove) -> str:
        try:
            b = ctx.board.copy(stack=False)
            b.push(c.move)
            return b.fen().split()[0]
        except Exception:
            return ""


class DrawAvoidanceAgent(Agent):
    """Conditional veto: a draw move is rejected when the position is
    winning AND a safe non-draw alternative exists. Never forces a loss
    instead of a draw."""
    name = "draw_guard"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        cur = float(ctx.current_eval_cp)
        win_thr = float(ctx.winning_threshold_cp)
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            is_draw_move = bool(
                b.is_stalemate() or b.is_insufficient_material()
                or b.is_fifty_moves() or b.is_seventyfive_moves()
                or b.is_repetition(3)
                or int(ctx.history_counts.get(b.fen().split()[0], 0)) >= 2)
            try:
                _frow = {r.get("move"): r for r in
                         (ctx.shared.get("future") or {}).get(
                             "candidates", [])}.get(u, {})
                _fdraw = int(_frow.get("draw_risk", 0) or 0)
            except Exception:
                _fdraw = 0
            res.info[u] = {"draw_move": is_draw_move,
                           "draw_risk": 1.0 if is_draw_move else 0.0,
                           "future_draw_risk": _fdraw}
            if _fdraw >= 2 and cur >= 200 and not is_draw_move \
                    and not bool(ctx.shared.get("future_advisory", True)):
                # planner proved a forced repetition on this line:
                # bounded extra penalty (veto logic unchanged).
                res.deltas[u] = res.deltas.get(u, 0.0) - 150.0
                res.info[u]["future_rep_line"] = True
            if not is_draw_move:
                continue
            if cur >= 500:
                penalty, veto = 900, True
            elif cur >= 200:
                penalty, veto = 350, False
            elif cur >= 50:
                penalty, veto = 80, False
            elif cur <= -200:
                penalty, veto = -120, False  # draw is a good save
            else:
                penalty, veto = 25, False
            res.deltas[u] = res.deltas.get(u, 0.0) - penalty
            # conditional veto: only if a safe non-draw alternative exists
            if veto and cur >= win_thr:
                safe = [c2 for c2 in ctx.candidates
                        if uci_of(c2.move) != u
                        and not self._is_draw(ctx, c2)
                        and not self._is_losing(ctx, c2)]
                if safe:
                    res.vetoes.append((u, "winning_position_draw"))
                else:
                    res.info[u]["veto_withheld"] = "no_safe_alternative"
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res

    @staticmethod
    def _is_draw(ctx: AgentContext, c: CandidateMove) -> bool:
        try:
            b = ctx.board.copy(stack=False)
            b.push(c.move)
            return bool(b.is_stalemate() or b.is_insufficient_material()
                        or b.is_fifty_moves()
                        or int(ctx.history_counts.get(
                            b.fen().split()[0], 0)) >= 2)
        except Exception:
            return True

    @staticmethod
    def _is_losing(ctx: AgentContext, c: CandidateMove) -> bool:
        rep = ctx.shared.get("opponent_reply", {}).get(uci_of(c.move))
        if rep and rep["eval"] <= -MATE_SCORE + 1:
            return True
        if rep and float(c.base_score) - float(rep["eval"]) >= 800:
            return True
        return False


class ConversionAgent(Agent):
    """WIN >> DRAW in winning positions. Scoring delegates to the shared
    engine.conversion.ConversionEvaluator so Council, training and
    benchmarks use identical logic.

    Upgrade (§13): inputs eval + material + repetition risk + progress;
    outputs conversion confidence, plan hint and anti-draw warnings.
    Still advisory (deltas), vetoes only via the council hard-veto path
    for proven dead-draw-into-loss cases — in practice never vetoes.
    """
    name = "conversion"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        try:
            from engine.conversion import (
                conversion_score as _conv, progress_score as _prog,
                anti_draw_warnings as _warn)
        except Exception:
            _conv = _prog = _warn = None
        cur = float(ctx.current_eval_cp)
        us = ctx.board.turn
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
                after = ctx.cached_eval(b)
                after = float(after) if after is not None else float(c.nn_score)
            except Exception:
                continue
            prog = {"total": 0.0}
            if _prog is not None:
                try:
                    prog = _prog(ctx.board, b, us)
                except Exception:
                    prog = {"total": 0.0}
            # repetition occurrences after this move (shared history)
            try:
                occ = int(ctx.history_counts.get(b.fen().split()[0], 0))
            except Exception:
                occ = 0
            if _conv is not None:
                r = _conv(ctx.board, c.move, cur, after)
                conv = float(r["score"])
                res.info[u] = {"simplification": r["exchange"],
                               "eval_gain": r["eval_gain"],
                               "flags": r["flags"]}
            else:
                gain = after - cur
                conv = max(-200.0, min(200.0, gain * 0.5))
                res.info[u] = {"simplification": "ok",
                               "eval_gain": round(gain, 1)}
            # progress bonus/penalty (advisory, bounded)
            try:
                pbonus = max(-60.0, min(60.0, float(prog.get("total", 0.0))
                                        * 0.3))
            except Exception:
                pbonus = 0.0
            warns: list = []
            if _warn is not None:
                try:
                    warns = _warn(ctx.board, c.move, cur, occ,
                                  float(prog.get("total", 0.0)))
                except Exception:
                    warns = []
            penalty = -40.0 * len([w for w in warns
                                   if w != "winning_shuffle_suspect"])
            penalty += -20.0 * len(
                [w for w in warns if w == "winning_shuffle_suspect"])
            try:
                _frow2 = {r.get("move"): r for r in
                          (ctx.shared.get("future") or {}).get(
                              "candidates", [])}.get(u, {})
                _fconv = float(_frow2.get("conversion", 0.0) or 0.0)
            except Exception:
                _fconv = 0.0
            if _fconv and not bool(
                    ctx.shared.get("future_advisory", True)):
                # planner conversion evidence: bounded blend (±100).
                conv = 0.7 * conv + 0.3 * max(-200.0, min(200.0, _fconv))
                res.info[u]["future_conversion"] = round(_fconv, 1)
            elif _fconv:
                res.info[u]["future_conversion_advisory"] = round(_fconv, 1)
            delta = conv + pbonus + penalty
            res.deltas[u] = res.deltas.get(u, 0.0) + (delta if cur >= 50
                                                      else delta * 0.3)
            # structured output (§13/§27): confidence, plan, warnings
            try:
                conf = max(0.0, min(1.0, 0.5 + (after - cur) / 800.0
                                    + float(prog.get("total", 0.0)) / 400.0
                                    - 0.15 * len(warns)))
            except Exception:
                conf = 0.5
            plan = "convert"
            if warns:
                plan = "avoid_draw_loop"
            elif float(prog.get("passed_progress", 0.0)) > 0:
                plan = "push_passed_pawn"
            elif float(prog.get("simplification", 0.0)) > 100:
                plan = "simplify_winning"
            res.info[u].update({
                "conversion": round(conv, 1),
                "progress": prog,
                "repetition_occurrences": occ,
                "anti_draw_warnings": warns,
                "conversion_confidence": round(conf, 3),
                "plan": plan,
            })
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class EndgameAgent(Agent):
    """Pawn/rook/queen/minor endings, opposition, passed pawns, promotion
    races. Tablebase truth beats heuristics when tables are configured."""

    name = "endgame"
    TABLEBASE_PATH: str | None = None

    def _tablebase_probe(self, board: chess.Board):
        try:
            from engine import tablebase as _tb
            if not _tb.available(
                    self.TABLEBASE_PATH
                    if self.TABLEBASE_PATH else None):
                return None
            return _tb.probe_wdl(
                board, self.TABLEBASE_PATH
                if self.TABLEBASE_PATH else None)
        except Exception:
            return None

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        try:
            n_pieces = len(ctx.board.piece_map())
        except Exception:
            n_pieces = 32
        if n_pieces > 12:
            res.ms = (time.perf_counter() - t0) * 1000.0
            return res  # not an endgame: abstain (cheap)
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            wdl = self._tablebase_probe(b)
            if wdl is not None:
                # tablebase truth: win=2/1, draw=0, loss=-1/-2 (side to move
                # is the OPPONENT here -> invert)
                score = -int(wdl) * 400
                res.deltas[u] = res.deltas.get(u, 0.0) + score
                res.info[u] = {"tablebase_wdl": int(wdl)}
                continue
            bonus = 0.0
            try:
                if c.move.promotion:
                    bonus += 80
                pc = ctx.board.piece_at(c.move.from_square)
                if pc and pc.piece_type == chess.PAWN:
                    # push passed pawns
                    to_rank = chess.square_rank(c.move.to_square)
                    adv = (to_rank - chess.square_rank(c.move.from_square))
                    if ctx.board.turn == chess.WHITE and adv > 0:
                        bonus += 10 * adv
                    elif ctx.board.turn == chess.BLACK and adv < 0:
                        bonus -= 10 * adv
                # centralise king in pawn endings
                if pc and pc.piece_type == chess.KING:
                    f, r = chess.square_file(c.move.to_square), \
                        chess.square_rank(c.move.to_square)
                    bonus += (3 - max(abs(3.5 - f), abs(3.5 - r))) * 4
            except Exception:
                pass
            res.deltas[u] = res.deltas.get(u, 0.0) + bonus
            res.info[u] = {"endgame_bonus": round(bonus, 1)}
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class KingSafetyAgent(Agent):
    """Checks, mate threats, open king, weak back rank, pawn shield."""
    name = "king_safety"

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        us = ctx.board.turn
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            danger = 0.0
            try:
                ksq = b.king(us)
                if ksq is not None:
                    danger += 25 * len(b.attackers(not us, ksq))
                    # pawn shield
                    shield = 0
                    f, r = chess.square_file(ksq), chess.square_rank(ksq)
                    dr = 1 if us == chess.WHITE else -1
                    for df in (-1, 0, 1):
                        sq = (f + df, r + dr)
                        if 0 <= sq[0] < 8 and 0 <= sq[1] < 8:
                            p = b.piece_at(chess.square(*sq))
                            if p and p.piece_type == chess.PAWN \
                                    and p.color == us:
                                shield += 1
                    danger += (3 - shield) * 12
                if b.is_check():
                    # WE are giving check: good; being in check impossible
                    # (we just moved) — check flag means opponent to move
                    # is NOT in check; nothing to do.
                    pass
            except Exception:
                pass
            res.deltas[u] = res.deltas.get(u, 0.0) - min(150.0, danger)
            res.info[u] = {"king_danger": round(danger, 1)}
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class TimeManagerAgent(Agent):
    """Budget distributor: cheap agents always run; expensive agents run
    only when the position needs them (close scores, tactics, check, mate
    threat, draw risk, high uncertainty)."""
    name = "time_manager"

    def should_run_expensive(self, ctx: AgentContext) -> bool:
        if ctx.out_of_time():
            return False
        scores = sorted((c.base_score for c in ctx.candidates), reverse=True)
        gap = (scores[0] - scores[1]) if len(scores) > 1 else 0.0
        try:
            tactical = ctx.board.is_check() or any(
                ctx.board.is_capture(m) for m in ctx.board.legal_moves)
        except Exception:
            tactical = False
        try:
            draw_risk = any("repetition" in str(
                ctx.shared.get("repetition_hint", "")),
                []) or int(ctx.shared.get("max_history_count", 0)) >= 1
        except Exception:
            draw_risk = False
        return bool(gap < 120 or tactical or draw_risk
                    or abs(float(ctx.current_eval_cp)) > 250
                    or len(ctx.candidates) >= 6)

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        allow = self.should_run_expensive(ctx)
        ctx.shared["allow_expensive"] = allow
        res = AgentResult(agent=self.name,
                          info={"allow_expensive": allow,
                                "time_left_s": round(ctx.time_left(), 3)})
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res

# --------------------------------------------------------------------------
# Council V2 additions: tiers + Defense / Pawn / Strategic / Consistency.
# Tier 0 agents always run; Tier 2 (expensive) only when the TimeAgent
# allows it (close scores, tactics, mate threat, draw risk, uncertainty).
# --------------------------------------------------------------------------


class DefenseAgent(Agent):
    """Destination-square defensibility + escape squares for the moved
    piece. Complements BlunderGuardian (collapse) with positional safety."""

    name = "defense"
    tier = 1

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        us = ctx.board.turn
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            danger = 0.0
            try:
                to = c.move.to_square
                pc = b.piece_at(to)
                if pc is not None and pc.color == us:
                    atk = len(b.attackers(not us, to))
                    dfn = len(b.attackers(us, to))
                    if atk > dfn:
                        danger += 40 * (atk - dfn)
                    # escape squares for the moved piece
                    esc = sum(1 for m in b.legal_moves
                              if m.from_square == to)
                    if esc == 0 and atk > 0:
                        danger += 50
            except Exception:
                pass
            res.deltas[u] = res.deltas.get(u, 0.0) - min(150.0, danger)
            res.info[u] = {"defense_risk": round(danger, 1)}
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class PawnAgent(Agent):
    """Pawn structure: passed-pawn pushes, hanging pawns, doubled/isolated
    creation, promotion races."""

    name = "pawn"
    tier = 1

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        try:
            from engine.conversion import passed_pawns as _pp
        except Exception:
            _pp = None
        us = ctx.board.turn
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                pc = ctx.board.piece_at(c.move.from_square)
                b.push(c.move)
            except Exception:
                continue
            score = 0.0
            info: dict = {}
            try:
                if pc is not None and pc.piece_type == chess.PAWN:
                    if _pp is not None:
                        before = set(_pp(ctx.board, us))
                        after = set(_pp(b, us))
                        new_passed = len(after - before)
                        if new_passed:
                            score += 25 * new_passed
                            info["new_passed"] = new_passed
                    adv = chess.square_rank(c.move.to_square) - \
                        chess.square_rank(c.move.from_square)
                    if (us == chess.WHITE and adv > 0) or \
                       (us == chess.BLACK and adv < 0):
                        score += 6 * abs(adv)
                    if c.move.promotion:
                        score += 60
                        info["promotion"] = True
            except Exception:
                pass
            res.deltas[u] = res.deltas.get(u, 0.0) + score
            res.info[u] = info or {"pawn": "neutral"}
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class StrategicAgent(Agent):
    """Space / center / mobility / piece activity. Small positional voice
    that never overrules tactics (deltas are intentionally modest)."""

    name = "strategic"
    tier = 1

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        us = ctx.board.turn
        center = (chess.D4, chess.D5, chess.E4, chess.E5)
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
            except Exception:
                continue
            s = 0.0
            try:
                mob = len(list(b.legal_moves))
                s += max(-20.0, min(20.0, (mob - ctx.board.legal_move_count()
                                           if hasattr(ctx.board,
                                                      "legal_move_count")
                                           else 0) * 0.5))
                cc = sum(1 for sq in center if b.is_attacked_by(us, sq))
                s += cc * 3
                if c.move.to_square in center:
                    s += 8
            except Exception:
                pass
            res.deltas[u] = res.deltas.get(u, 0.0) + max(-30.0,
                                                         min(30.0, s))
            res.info[u] = {"positional": round(s, 1)}
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class ConsistencyAgent(Agent):
    """Cross-checks NN vs search vs council: flags large disagreements and
    runs a bounded verification re-search on the top-2 when the disagreement
    is big. Tier 2 (expensive, gated)."""

    name = "consistency"
    tier = 2
    expensive = True

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        cands = sorted(ctx.candidates,
                       key=lambda c: float(c.base_score), reverse=True)[:2]
        disagreements = {}
        for c in cands:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                dis = abs(float(c.base_score) - float(c.nn_score))
            except Exception:
                dis = 0.0
            disagreements[u] = round(dis, 1)
            # bounded verification: re-score after best reply (2-ply)
            try:
                b = ctx.board.copy(stack=False)
                b.push(c.move)
                if b.is_game_over():
                    continue
                worst = None
                for reply in list(b.legal_moves)[:24]:
                    if ctx.out_of_time():
                        break
                    b2 = b.copy(stack=False)
                    try:
                        b2.push(reply)
                    except Exception:
                        continue
                    v = ctx.cached_eval(b2)
                    v = float(v) if v is not None else 0.0
                    worst = v if worst is None else min(worst, -v)
                if worst is not None:
                    res.info[u] = {"nn_search_disagree": disagreements[u],
                                   "verified_reply_eval": round(worst, 1)}
                    if worst < float(c.base_score) - 250:
                        res.deltas[u] = res.deltas.get(u, 0.0) - 120
            except Exception:
                continue
        res.info["_disagreements"] = disagreements
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res


class MaterialGainAgent(Agent):
    """Advisory material/SEE analyst (no veto power, ever).

    Scores the NET material swing of a candidate — static exchange plus
    SEE recapture sequence — so 'win a queen but lose rook+knight' is
    reported as ~+80, not +900. Also flags hanging pieces left behind,
    forks, pins/skewers, discovered attacks and promotion value.

    Output is an advisory delta capped at +/-150cp plus a full
    breakdown in info[] for council corrections -> training data.
    It NEVER vetoes: a weak material opinion must not break good moves.
    """
    name = "material"
    _CAP = 150.0

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        import time
        t0 = time.perf_counter()
        res = AgentResult(agent=self.name)
        from engine.agents.base import PIECE_CP
        try:
            from engine.see import see as _see
        except Exception:
            _see = None
        us = ctx.board.turn
        sign = 1 if us == chess.WHITE else -1
        mat_before = self._white_rel(ctx.board, PIECE_CP)
        for c in ctx.candidates:
            if ctx.out_of_time():
                break
            u = uci_of(c.move)
            try:
                b = ctx.board.copy(stack=False)
                is_cap = ctx.board.is_capture(c.move)
                is_promo = c.move.promotion is not None
                b.push(c.move)
            except Exception:
                continue
            mat_after = self._white_rel(b, PIECE_CP)
            swing = (mat_after - mat_before) * sign  # mover perspective, cp
            see_v = 0
            if is_cap and _see is not None:
                try:
                    see_v = int(_see(ctx.board, c.move))
                except Exception:
                    see_v = 0
            net = swing + (see_v if is_cap else 0)
            hang_worst, hang_n = self._en_prise_after(b, us, PIECE_CP)
            fork_bonus, fork_info = self._fork_after(ctx.board, b, c.move,
                                                    us, PIECE_CP)
            ray_bonus, ray_info = self._rays_after(b, us, PIECE_CP)
            promo_bonus = 0
            if is_promo:
                try:
                    promo_bonus = PIECE_CP.get(c.move.promotion, 0) * 0.1
                except Exception:
                    promo_bonus = 0
            delta = swing * 0.15 + see_v * 0.25 + fork_bonus + ray_bonus \
                + promo_bonus
            # Hanging our own pieces is someone else's veto (tactical /
            # blunder agents); here it only trims the advisory score.
            delta -= min(120.0, hang_worst * 0.10 + hang_n * 5.0)
            delta = max(-self._CAP, min(self._CAP, delta))
            res.deltas[u] = res.deltas.get(u, 0.0) + delta
            res.info[u] = {
                "static_swing_cp": int(swing),
                "see_cp": int(see_v),
                "net_material_gain_cp": int(net),
                "poisoned": bool(is_cap and swing > 0 and see_v < -150),
                "hang_worst_cp": int(hang_worst),
                "hang_count": int(hang_n),
                "fork": fork_info,
                "rays": ray_info,
                "promotion_bonus": round(promo_bonus, 1),
                "advisory_delta_cp": round(delta, 1),
            }
        res.ms = (time.perf_counter() - t0) * 1000.0
        return res

    @staticmethod
    def _white_rel(board: chess.Board, values: dict) -> int:
        s = 0
        for pt, v in values.items():
            if pt == chess.KING:
                continue
            s += v * len(board.pieces(pt, chess.WHITE))
            s -= v * len(board.pieces(pt, chess.BLACK))
        return s

    @staticmethod
    def _en_prise_after(board: chess.Board, us: bool,
                        values: dict) -> tuple:
        """Own pieces left hanging after our move (info only)."""
        worst, n = 0, 0
        for sq in chess.SQUARES:
            pc = board.piece_at(sq)
            if pc is None or pc.color != us or \
                    pc.piece_type == chess.KING:
                continue
            if not board.attackers(not us, sq):
                continue
            if board.attackers(us, sq):
                continue
            worst = max(worst, values.get(pc.piece_type, 0))
            n += 1
        return worst, n

    @staticmethod
    def _fork_after(before: chess.Board, after: chess.Board,
                    move: chess.Move, us: bool, values: dict) -> tuple:
        """Moved piece attacks 2+ valuable targets, or a minor/major
        attacks the enemy queen."""
        try:
            attacker = after.piece_at(move.to_square)
            if attacker is None or attacker.color != us:
                return 0, "none"
            targets = []
            for sq in after.attacks(move.to_square):
                pc = after.piece_at(sq)
                if pc is not None and pc.color != us and \
                        pc.piece_type != chess.KING:
                    targets.append(values.get(pc.piece_type, 0))
            big = [v for v in targets if v >= 320]
            if len(big) >= 2:
                return 40, f"fork_{len(big)}x"
            if attacker.piece_type in (chess.PAWN, chess.KNIGHT,
                                       chess.BISHOP) and 900 in targets:
                return 30, "attacks_queen"
            return 0, "none"
        except Exception:
            return 0, "error"

    @staticmethod
    def _rays_after(board: chess.Board, us: bool,
                    values: dict) -> tuple:
        """Pins / skewers found via SquareSet.between on our sliders
        (bounded: only our bishop/rook/queen squares)."""
        try:
            them = not us
            ksq = board.king(them)
            if ksq is None:
                return 0, "none"
            bonus, tags = 0, []
            sliders = []
            for pt in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                sliders.extend(board.pieces(pt, us))
            for ssq in sliders:
                mid = [s for s in chess.SquareSet.between(ksq, ssq)
                       if board.piece_at(s) is not None]
                # pin: exactly one enemy piece between our slider and
                # their king.
                if len(mid) == 1:
                    pc = board.piece_at(mid[0])
                    if pc is not None and pc.color == them and \
                            pc.piece_type != chess.KING and \
                            values.get(pc.piece_type, 0) >= 320:
                        bonus += 25
                        tags.append(f"pin_{chess.square_name(mid[0])}")
                # skewer: our slider attacks a valuable enemy piece X
                # with the enemy king directly behind X.
                for tsq in board.attacks(ssq):
                    tpc = board.piece_at(tsq)
                    if tpc is None or tpc.color != them or \
                            tpc.piece_type == chess.KING:
                        continue
                    behind = [s for s in
                              chess.SquareSet.between(tsq, ksq)]
                    if values.get(tpc.piece_type, 0) >= 500 and \
                            (not any(board.piece_at(s) is not None
                                     for s in behind)) and \
                            (behind or chess.square_distance(
                                tsq, ksq) == 1):
                        bonus += 25
                        tags.append(
                            f"skewer_{chess.square_name(tsq)}")
                        break
                if bonus >= 50:
                    break
            bonus = min(50, bonus)
            return bonus, ",".join(tags) if tags else "none"
        except Exception:
            return 0, "error"
