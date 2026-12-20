"""MoveCouncil: SEARCH -> TOP-K -> INTERNAL AGENTS -> RECHECK ->
CONSENSUS -> FINAL MOVE.

Priority hierarchy (NOT a plain vote):
    CHECKMATE > LEGALITY > AVOID FORCED LOSS > TACTICAL SAFETY >
    OPPONENT BEST REPLY > CONVERSION > DRAW AVOIDANCE > POSITIONAL QUALITY.

Hard veto: illegal / self-check / forced mate against us / proven losing
tactical refutation. Draw veto is CONDITIONAL (winning + safe alternative
exists). A forced draw is NEVER replaced by a forced loss.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import chess

from engine.agents.base import AgentContext, AgentResult, CandidateMove, uci_of
from engine.agents.specialists import (
    LegalityAgent, MateHunterAgent, TacticalAgent, MaterialGainAgent,
    OpponentAgent,
    BlunderGuardianAgent, RepetitionAgent, DrawAvoidanceAgent,
    ConversionAgent, EndgameAgent, KingSafetyAgent, TimeManagerAgent,
    DefenseAgent, PawnAgent, StrategicAgent, ConsistencyAgent,
)

def _corrections_dir() -> str:
    env = os.environ.get("CHESSNNUE_CORRECTIONS_DIR")
    if env:
        return env
    return os.path.join(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "agent_corrections")


CORRECTIONS_DIR = _corrections_dir()


def select_top_k(board: chess.Board, scored: list,
                 complexity: dict | None = None) -> list:
    """Dynamic K: quiet 3-4, normal 5-6, tactical 8-12."""
    complexity = complexity or {}
    try:
        n_legal = board.legal_move_count()
    except Exception:
        n_legal = len(list(board.legal_moves))
    tactical = bool(board.is_check() or complexity.get("tactical"))
    if tactical or n_legal >= 35:
        k = 10
    elif n_legal >= 25:
        k = 6
    else:
        k = 4
    ordered = sorted(scored, key=lambda s: float(s[1]), reverse=True)
    return ordered[:max(1, min(k, len(ordered)))]


@dataclass
class CouncilReport:
    chosen: str = ""
    original_top1: str = ""
    overridden: bool = False
    override_reason: str = ""
    expected_gain: float = 0.0
    rows: list = field(default_factory=list)   # per-candidate dicts
    agent_ms: dict = field(default_factory=dict)
    total_ms: float = 0.0
    vetoes: list = field(default_factory=list)


class MoveCouncil:
    def __init__(self, agents=None, winning_threshold_cp: int = 500,
                 log=None):
        self.log = log or (lambda m: None)
        tm = TimeManagerAgent()
        self.time_agent = tm
        self.agents = agents if agents is not None else [
            tm,  # Tier 0 first: sets allow_expensive for the rest
            LegalityAgent(),
            MateHunterAgent(),
            RepetitionAgent(),
            BlunderGuardianAgent(),
            DefenseAgent(),
            PawnAgent(),
            StrategicAgent(),
            OpponentAgent(),
            TacticalAgent(),
            MaterialGainAgent(),  # advisory only: capped deltas, no veto
            KingSafetyAgent(),
            ConversionAgent(),
            EndgameAgent(),
            DrawAvoidanceAgent(),
            ConsistencyAgent(),  # Tier 2: gated, runs last
        ]

    # -- main entry ------------------------------------------------------

    def review(self, board: chess.Board, candidates: list[CandidateMove],
               nn_eval=None, history_counts: dict | None = None,
               current_eval_cp: float = 0.0,
               budget_ms: float = 120.0,
               position=None,
               future: dict | None = None,
               future_advisory: bool = True) -> tuple[chess.Move | None,
                                                      CouncilReport]:
        t0 = time.perf_counter()
        rep = CouncilReport()
        if not candidates:
            return None, rep
        rep.original_top1 = uci_of(
            max(candidates, key=lambda c: float(c.base_score)).move)
        deadline = t0 + max(0.005, float(budget_ms) / 1000.0)
        ctx = AgentContext(board, candidates, nn_eval=nn_eval,
                           history_counts=history_counts or {},
                           current_eval_cp=current_eval_cp,
                           deadline=deadline)
        if position is not None:
            ctx.shared["position"] = position
        if future is not None:
            # FutureLinePlanner output: shared evidence for agents
            # (refutation/draw_risk/conversion/confidence per candidate).
            # Advisory default (§3): telemetry recorded, deltas NOT
            # applied until the planner is TRUSTED or full mode is
            # explicitly enabled. Consumers must check the flag.
            ctx.shared["future"] = future
            ctx.shared["future_advisory"] = bool(future_advisory)
        vetoed: dict[str, str] = {}
        totals: dict[str, float] = {uci_of(c.move): float(c.base_score)
                                    for c in candidates}
        details: dict[str, dict] = {u: {} for u in totals}
        try:
            from engine.agents.trust import get_state as _trust_state
        except Exception:
            _trust_state = lambda name: "EXPERIMENTAL"  # noqa: E731
        for agent in self.agents:
            if ctx.out_of_time():
                self.log(f"[council] deadline hit before {agent.name}")
                break
            if getattr(agent, "expensive", False) and \
                    ctx.shared.get("allow_expensive") is False:
                rep.agent_ms[agent.name] = 0.0
                continue
            _tstate = _trust_state(getattr(agent, "name", "?"))
            if _tstate == "DISABLED":
                self.log(f"[council] agent {agent.name} DISABLED by trust")
                rep.agent_ms[agent.name] = 0.0
                continue
            try:
                r: AgentResult = agent.evaluate(ctx)
            except Exception as exc:
                self.log(f"[council] agent {agent.name} failed: {exc}")
                continue
            try:
                from engine.agents.trust import type_policy as _tp
                _advisory_only = bool(_tp(getattr(agent, "name", "?"))[3])
            except Exception:
                _advisory_only = False
            if _advisory_only and r.vetoes:
                # §64 soft agents never hard-veto: evidence as deltas.
                for u, reason in list(r.vetoes):
                    r.deltas[u] = r.deltas.get(u, 0.0) - 40.0
                    r.info.setdefault(u, {}).update(
                        {"soft_would_veto": reason})
                r.vetoes = []
            if _tstate == "RESTRICTED":
                # vetoes downgraded to capped deltas (never applied).
                for u, reason in list(r.vetoes):
                    r.deltas[u] = r.deltas.get(u, 0.0) - 40.0
                    r.info.setdefault(u, {}).update(
                        {"restricted_would_veto": reason})
                r.vetoes = []
            rep.agent_ms[agent.name] = round(r.ms, 2)
            for u, d in r.deltas.items():
                totals[u] = totals.get(u, 0.0) + float(d)
            for u, info in r.info.items():
                if u.startswith("_"):
                    continue
                details.setdefault(u, {}).update(
                    {f"{agent.name}": info} if not isinstance(info, dict)
                    else {f"{agent.name}_{k}": v for k, v in info.items()})
            try:
                from engine.agents.trust import (
                    HARD_VETO_PREFIXES as _HARD)
            except Exception:
                _HARD = ("legality:",)
            for u, reason in r.vetoes:
                if u not in vetoed:
                    tag = f"{agent.name}:{reason}"
                    # §63 trusted hard veto: only proven critical
                    # categories (or a TRUSTED agent) veto outright;
                    # other vetoes become strong deltas (still measurable,
                    # never silently deciding).
                    if _tstate == "TRUSTED" or tag.startswith(_HARD):
                        vetoed[u] = tag
                        rep.vetoes.append({"move": u, "reason": reason,
                                           "agent": agent.name})
                    else:
                        totals[u] = totals.get(u, 0.0) - 500.0
                        rep.vetoes.append({"move": u,
                                           "reason": reason + ":soft",
                                           "agent": agent.name})
                        details.setdefault(u, {}).update(
                            {f"{agent.name}_soft_veto": reason})
        # mate scores dominate by construction (MATE_SCORE magnitude).
        alive = {u: s for u, s in totals.items() if u not in vetoed}
        if not alive:
            # Every candidate vetoed: fall back to the least-bad vetoed move
            # (a forced draw/loss still beats an illegal move), preferring
            # non-legality vetoes.
            def _rank(item):
                u, _s = item
                reason = vetoed.get(u, "")
                hard = 0 if reason.startswith(
                    ("legality:", "mate:allows_mate_in_1",
                     "blunder:forced_mate")) else 1
                return (hard, totals.get(u, -1e18))
            u = sorted(totals.items(), key=_rank, reverse=True)[0][0]
            rep.rows = [{"move": m, "final": totals.get(m, 0.0),
                         "vetoed": vetoed.get(m, ""),
                         "detail": details.get(m, {})} for m in totals]
            rep.total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rep.chosen = u
            rep.overridden = (u != rep.original_top1)
            return self._to_move(board, u), rep
        u = max(alive.items(), key=lambda kv: kv[1])[0]
        rep.chosen = u
        rep.overridden = (u != rep.original_top1)
        if rep.overridden:
            rep.override_reason = vetoed.get(rep.original_top1,
                                             "higher council score")
            rep.expected_gain = round(alive.get(u, 0.0) - totals.get(
                rep.original_top1, 0.0), 1)
            self.log(f"[council] ORIGINAL_TOP1={rep.original_top1} "
                     f"REJECT({rep.override_reason}) NEW={u} "
                     f"EXPECTED_GAIN={rep.expected_gain}")
            self._save_correction(board, rep, totals)
        rep.rows = [{"move": m, "final": round(s, 1),
                     "vetoed": vetoed.get(m, ""),
                     "detail": details.get(m, {})}
                    for m, s in sorted(totals.items(),
                                       key=lambda kv: kv[1], reverse=True)]
        rep.total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.log(f"[council] chosen={u} "
                 f"{'OVERRIDE' if rep.overridden else 'confirm_top1'} "
                 f"total_ms={rep.total_ms}")
        return self._to_move(board, u), rep

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _to_move(board: chess.Board, uci: str):
        try:
            from engine.agents.base import is_real_legal
            m = chess.Move.from_uci(uci)
            return m if is_real_legal(board, m) else None
        except Exception:
            return None

    def _save_correction(self, board, rep: CouncilReport, totals: dict):
        """Council -> training loop: Top1 rejected and another move won."""
        try:
            out_dir = _corrections_dir()
            os.makedirs(out_dir, exist_ok=True)
            row = {"fen": board.fen(),
                   "model_proposal": rep.original_top1,
                   "council_move": rep.chosen,
                   "reason": rep.override_reason,
                   "score_delta": rep.expected_gain,
                   "teacher_verified": False,
                   "at": time.time()}
            path = os.path.join(out_dir, "corrections.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except Exception as exc:
            self.log(f"[council] correction save failed: {exc}")
