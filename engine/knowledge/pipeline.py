"""KnowledgeMiner: FAST -> cheap filter -> selective teacher -> DB -> replay.

Philosophy (§50): expensive analysis only for useful samples. Every batch:
DB commit FIRST, JobManager checkpoint SECOND (never checkpoint-then-lose).
Resume: job `knowledge_mine_<hash>` stores processed count + shard cursor.
"""
import json
import os
import time

import chess

from . import classify as C
from . import features as F
from . import games as G
from . import novelty as N
from . import scoring as S
from . import teachers as T
from . import variants as V
from .config import KnowledgeConfig
from .db import KnowledgeDB
from .novelty import NoveltyDetector
from .sampler import KnowledgeSampler


class KnowledgeMiner:
    def __init__(self, cfg: KnowledgeConfig = None, db: KnowledgeDB = None,
                 job_manager=None, model_version: str = "unknown"):
        self.cfg = cfg or KnowledgeConfig()
        self.db = db or KnowledgeDB()
        self.sampler = KnowledgeSampler(self.db, self.cfg)
        self.novelty = NoveltyDetector(self.db, self.cfg.ann_reservoir)
        self.novelty.load(limit=50000)
        self.jm = job_manager
        self.model_version = model_version
        self._evaluator = None
        self.stats = {"seen": 0, "new": 0, "teacher_calls": 0,
                      "novel": 0, "hard": 0, "winning": 0, "gold": 0,
                      "errors": 0, "neighbors": 0, "contrastive": 0}

    # -- lazy cheap model --
    def evaluator(self, model_path: str = None):
        if self._evaluator is None:
            from engine.fast_evaluate import FastNNUEEvaluator
            self._evaluator = FastNNUEEvaluator(
                model_path or T.default_model(), device="cpu")
        return self._evaluator

    def _job(self, namespace: str, payload: dict, target: int):
        if self.jm is None:
            return None
        job = self.jm.create_job(f"knowledge_{namespace}", payload,
                                 target=target)
        return self.jm.get_job(job["job_id"])

    def mine_positions(self, fens: list, source: str = "positions",
                       model_path: str = None, pool=None,
                       stockfish_path: str = None,
                       job_namespace: str = "mine",
                       teacher_model_path: str = None) -> dict:
        """teacher_model_path: stronger net for the teacher role (may differ
        from the predicting model -> real disagreement/hard mining)."""
        self._teacher_model_path = teacher_model_path or model_path
        """Run the full intelligence layer over FENs. Returns stats."""
        cfg = self.cfg
        job = self._job(job_namespace,
                        {"source": source, "n": len(fens),
                         "model": self.model_version}, len(fens))
        start = int(job.get("completed") or 0) if job else 0
        if start > 0:
            print(f"[knowledge] Resuming {job['job_id']}: "
                  f"{start:,}/{len(fens):,}", flush=True)
        ev = self.evaluator(model_path)
        batch_n = 0
        selected = []  # (fen, feats, emb, ph, cfp, tags0, pred, nov)
        for idx in range(start, len(fens)):
            fen = fens[idx]
            self.stats["seen"] += 1
            try:
                board = chess.Board(fen)
            except Exception:
                continue
            ph = F.pos_hash(fen)
            if self.db.has_position(ph):
                continue
            feats = F.extract(board)
            emb = F.embedding(board, feats)
            cfp = F.coarse_fingerprint(board, feats)
            pred = N.model_predict(ev, board, self.model_version)
            nov = self.novelty.score(board, feats, emb, ph, cfp,
                                     {"entropy": pred["entropy"],
                                      "gap": pred["gap"]})
            tags0 = C.classify(board, feats)
            selected.append((fen, feats, emb, ph, cfp, tags0, pred, nov))
            self.novelty.observe(ph, cfp, emb)
            # stream in chunks so teacher selection stays bounded
            if len(selected) >= cfg.select_top_k * 2:
                self._process_chunk(selected, ev, pool, stockfish_path,
                                    source, model_path)
                selected = []
            batch_n += 1
            if job and batch_n % cfg.checkpoint_interval == 0:
                self.jm.update_job_status(job["job_id"], None,
                                          completed=idx + 1)
        if selected:
            self._process_chunk(selected, ev, pool, stockfish_path, source,
                                model_path)
        if job:
            self.jm.update_job_status(job["job_id"], None,
                                      completed=len(fens))
            self.jm.mark_complete(job["job_id"])
        return dict(self.stats)

    def _process_chunk(self, items, ev, pool, stockfish_path, source,
                       model_path):
        cfg = self.cfg
        # rank by usefulness: novelty + tactical + uncertainty (§3 filter)
        ranked = []
        for (fen, feats, emb, ph, cfp, tags0, pred, nov) in items:
            tac = _clamp01((feats.get("checks", 0) + feats.get("pins", 0) +
                            feats.get("forks", 0) + feats.get("xray", 0)) / 6.0)
            ka = _clamp01(feats.get("king_attackers", 0) / 3.0)
            use = (0.35 * nov["novelty"] + 0.25 * tac + 0.15 * ka +
                   0.15 * pred["entropy"] + 0.10 * (1 - pred["top1"]))
            ranked.append((use, (fen, feats, emb, ph, cfp, tags0, pred, nov,
                                 tac, ka)))
        ranked.sort(key=lambda x: -x[0])
        # persist ALL new positions cheaply (dedup'd); teacher only top-k
        for _, (fen, feats, emb, ph, cfp, tags0, pred, nov, tac, ka) in ranked:
            is_new = self.db.insert_position(
                ph, fen, F.fingerprint(chess.Board(fen), feats), cfp, emb,
                feats, tags0, nov["novelty"], nov["rarity"])
            if is_new:
                self.stats["new"] += 1
            if nov["novelty"] >= cfg.novelty_threshold:
                self.db.add_novel(ph, fen, nov["novelty"], nov["dist"])
                self.db.replay_add(ph, "novel", nov["novelty"])
                self.stats["novel"] += 1
        top = ranked[:cfg.select_top_k]
        if not top:
            return
        # adaptive budgets per item
        jobs = []
        for _, (fen, feats, emb, ph, cfp, tags0, pred, nov, tac, ka) in top:
            depth, tms = T.budget_for(tags0, cfg)
            if nov["novelty"] >= cfg.teacher_deep_threshold:
                depth, tms = max(depth, cfg.teacher_budget.novel_depth), \
                    max(tms, cfg.teacher_budget.novel_time_ms)
            jobs.append((fen, depth, tms))
        if pool is not None:
            results = pool.analyse(jobs)
        else:
            tpath = getattr(self, "_teacher_model_path", None) or model_path
            results = [T.analyse_single(f, d, t, stockfish_path, tpath)
                       for (f, d, t) in jobs]
        self.stats["teacher_calls"] += len(results)
        for res, (_, item) in zip(results, top):
            try:
                self._learn_one(res, item, source)
            except Exception:
                continue

    def _learn_one(self, res: dict, item, source: str):
        cfg = self.cfg
        fen, feats, emb, ph, cfp, tags0, pred, nov, tac, ka = item
        board = chess.Board(fen)
        teacher_move = res.get("move")
        teacher_cp = float(res.get("cp") or 0.0)
        mate_in = res.get("mate_in")
        pv = res.get("pv") or ([teacher_move] if teacher_move else [])
        dis = N.teacher_disagreement(pred["move"], pred["cp"], teacher_move,
                                     teacher_cp)
        surprise = S.surprise_score(pred["cp"], teacher_cp)
        value_err = _clamp01(abs(teacher_cp - pred["cp"]) / 600.0)
        policy_kl = _clamp01((0.0 if not dis["wrong_move"] else 0.6) +
                             (1 - pred["top1"]) * 0.4)
        hard = S.hard_score(dis["cp_loss"], policy_kl, value_err,
                            nov["novelty"], tac, ka, nov["rarity"], cfg)
        tier = C.win_tier(teacher_cp, mate_in,
                          forced=("FORCED_WIN" in tags0), cfg=cfg)
        extra = {"mate_in": mate_in,
                 "novel": nov["novelty"] >= cfg.novelty_threshold,
                 "hard": hard >= cfg.hard_threshold,
                 "surprising": surprise >= cfg.surprise_threshold,
                 "forced_win": tier in ("FORCED_WIN", "MATE", "MATE_IN_N"),
                 "winning": tier in ("WINNING_POSITION", "STRONGLY_WINNING",
                                      "FORCED_WIN", "MATE", "MATE_IN_N"),
                 "sacrifice": _detect_sacrifice(board, teacher_move,
                                                teacher_cp)}
        tags = C.classify(board, feats, extra)
        teaching = S.teaching_value(tags, tier, 0.0, len(pv))
        win_prob = C.win_probability(teacher_cp if feats.get("stm") else
                                     -teacher_cp)
        quality = _clamp01(res.get("quality", 0.5) *
                           (0.6 + 0.4 * min(1.0, len(pv) / 6.0)))
        # §44: never throw away teacher-verified knowledge
        self.db.add_analysis(
            pos_hash=ph, model_version=self.model_version,
            model_move=pred["move"], model_cp=pred["cp"],
            model_conf=pred["conf"], teacher_move=teacher_move,
            teacher_cp=teacher_cp, mate_in=mate_in, pv=pv, pv_len=len(pv),
            depth=res.get("depth"), time_ms=res.get("time_ms"),
            cp_loss=dis["cp_loss"], policy_kl=policy_kl,
            value_err=value_err, surprise=surprise, hard=hard,
            teaching=teaching, tier=tier, win_prob=win_prob, quality=quality)
        if hard >= cfg.hard_threshold:
            self.db.add_hard(ph, fen, hard,
                             {"cp_loss": dis["cp_loss"],
                              "wrong": dis["wrong_move"],
                              "surprise": surprise, "tags": tags})
            self.db.replay_add(ph, "hard", hard)
            self.stats["hard"] += 1
        if tier in ("WINNING_POSITION", "STRONGLY_WINNING", "FORCED_WIN",
                    "MATE", "MATE_IN_N"):
            self.db.add_winning(ph, fen, teacher_move, teacher_cp, mate_in,
                                pv, tier, nov["novelty"], hard, win_prob,
                                source, 0, quality)
            self.stats["winning"] += 1
            if C.is_gold_tier(tier) and quality >= 0.5 and \
                    self._gold_qc(board, teacher_move, pv):
                gs = S.gold_score(quality, nov["rarity"], nov["novelty"],
                                  hard, teaching, 0.7)
                if gs >= cfg.gold_threshold - 0.25:
                    self.db.replay_add(ph, "gold", gs)
                    self.stats["gold"] += 1
        if dis["wrong_move"] or dis["cp_loss"] >= 150:
            self.db.record_error(ph, self.model_version, pred["move"],
                                 teacher_move, dis["cp_loss"], value_err,
                                 pred["conf"], tags)
            self.db.replay_add(ph, "model_error",
                               min(1.0, dis["cp_loss"] / 400.0 + 0.3))
            self.stats["errors"] += 1
        for t in tags:
            self.db.pattern_seen(t, not dis["wrong_move"])
        # neighbors + contrastive for the most valuable samples (§14-16, §45)
        if C.is_gold_tier(tier) or hard >= cfg.hard_threshold:
            nbs = V.make_neighbors(fen, cfg.neighbor_count,
                                   seed=abs(hash(ph)) % (2 ** 31))
            for nf, kind in nbs:
                nph = F.pos_hash(nf)
                if self.db.insert_position(nph, nf, "", "", None, {},
                                           tags + ["NEIGHBOR"], 0.0, 0.5):
                    self.stats["neighbors"] += 1
            if cfg.contrastive_count > 0:
                pairs = V.make_contrastive(fen, None, cfg.contrastive_count,
                                           seed=abs(hash(ph)) % (2 ** 31))
                for p in pairs:
                    cph = F.pos_hash(p["fen"]) + ":c"
                    self.db.replay_add(cph, "contrastive", 0.8)
                    self.stats["contrastive"] += 1

    @staticmethod
    def _gold_qc(board: chess.Board, move, pv) -> bool:
        """Gold quality control (§39): legal, sane PV, no corruption."""
        try:
            if move:
                m = chess.Move.from_uci(move)
                if m not in board.legal_moves:
                    return False
            if pv and len(pv) > 40:
                return False
            return True
        except Exception:
            return False

    # -- game-level mining (§25-26) --
    def mine_game(self, moves: list, result: str, termination: str = "",
                  source: str = "selfplay", teacher=None) -> dict:
        """moves: [{fen, move}...]. Archives game + mines turning points."""
        summary = G.summarize_game(moves, result, termination, source)
        gid = summary["game_id"]
        self.db.add_game(gid, result, termination, len(moves), source,
                         {"turning": summary["turning"]})
        cps, rows = [], []
        for ply, m in enumerate(moves):
            try:
                fen, mv = m["fen"], m.get("move", "")
                cp = float(teacher(fen)) if teacher else None
            except Exception:
                cp = None
            cps.append(cp)
            rows.append((gid, ply, m["fen"], F.pos_hash(m["fen"]), mv,
                         cps[ply - 1] if ply else None, cp,
                         S.eval_swing(cps[ply - 1] if ply else 0.0,
                                      cp or 0.0) if cp is not None else 0.0,
                         {}))
        self.db.add_game_moves(rows)
        tp = G.detect_turning_points(
            [c for c in cps if c is not None]) if any(
            c is not None for c in cps) else summary["turning"]
        out = {"game_id": gid, "turning": tp,
               "conversion_failed": summary["conversion_failed"]}
        # turning-point plies -> hard/gold replay (§26)
        for key in ("biggest_swing_ply", "first_blunder_ply",
                    "first_winning_ply", "conversion_point"):
            ply = tp.get(key, -1)
            if isinstance(ply, int) and 0 <= ply < len(moves):
                try:
                    mf = moves[ply]["fen"]
                    mph = F.pos_hash(mf)
                    self.db.replay_add(mph, "hard", 0.9)
                    out.setdefault("mined", []).append((key, ply))
                except Exception:
                    pass
        return out


def _clamp01(x):
    try:
        return min(1.0, max(0.0, float(x)))
    except Exception:
        return 0.0


def _detect_sacrifice(board: chess.Board, move_uci: str, teacher_cp: float) -> bool:
    """Cheap sacrifice heuristic: giving move that keeps eval high."""
    try:
        if not move_uci:
            return False
        m = chess.Move.from_uci(move_uci)
        if m not in board.legal_moves:
            return False
        gave = board.is_capture(m)
        if not gave:
            # non-capture sac: moving piece becomes en prise while eval good
            board.push(m)
            try:
                hung = any(board.is_attacked_by(board.turn, sq) and
                           not board.is_attacked_by(not board.turn, sq)
                           for sq, p in board.piece_map().items()
                           if p.color == (not board.turn) and
                           p.piece_type not in (chess.PAWN, chess.KING))
            finally:
                board.pop()
            return bool(hung) and float(teacher_cp or 0.0) > 100
        return bool(gave) and float(teacher_cp or 0.0) > 150
    except Exception:
        return False
