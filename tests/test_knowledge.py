"""Knowledge-layer tests (§47). Uses a temp DB; never touches production data."""
import os
import sys
import tempfile
import unittest

import chess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from engine.knowledge import features as F
from engine.knowledge import classify as C
from engine.knowledge import scoring as S
from engine.knowledge import novelty as N
from engine.knowledge import variants as V
from engine.knowledge import games as G
from engine.knowledge.config import KnowledgeConfig
from engine.knowledge.db import KnowledgeDB
from engine.knowledge.sampler import KnowledgeSampler

TMP = tempfile.mkdtemp(prefix="knowtest_")
DBPATH = os.path.join(TMP, "t.sqlite3")
CFG = KnowledgeConfig(select_top_k=8, neighbor_count=2, contrastive_count=1)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MATE1 = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"  # black mated Quan? (Qg7# pattern)
TACT = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"


def fresh_db():
    p = os.path.join(TMP, f"t{os.urandom(4).hex()}.sqlite3")
    return KnowledgeDB(p)


def test_exact_dedup():
    db = fresh_db()
    h = F.pos_hash(START)
    assert db.insert_position(h, START) is True
    assert db.insert_position(h, START) is False  # exact dedup
    assert db.has_position(h)


def test_fingerprint_stability():
    b1 = chess.Board(START)
    b2 = chess.Board(START)
    assert F.fingerprint(b1) == F.fingerprint(b2)
    assert F.pos_hash(START) == F.pos_hash(START + " 0 1")  # clocks ignored
    assert F.coarse_fingerprint(b1) == F.coarse_fingerprint(b2)
    e = F.embedding(b1)
    assert len(e) == 64


def test_novel_detection():
    db = fresh_db()
    det = N.NoveltyDetector(db)
    b = chess.Board(TACT)
    feats = F.extract(b)
    emb = F.embedding(b, feats)
    ph = F.pos_hash(TACT)
    cfp = F.coarse_fingerprint(b, feats)
    s1 = det.score(b, feats, emb, ph, cfp)
    assert s1["exact_new"] is True and s1["novelty"] > 0.3
    det.observe(ph, cfp, emb)
    s2 = det.score(b, feats, emb, ph, cfp)
    assert s2["exact_new"] is False and s2["novelty"] < s1["novelty"]


def test_teacher_disagreement():
    d = N.teacher_disagreement("e2e4", 20, "e2e4", 25)
    assert d["wrong_move"] is False and d["cp_loss"] == 5
    d2 = N.teacher_disagreement("e2e4", -50, "d2d4", 380)
    assert d2["wrong_move"] is True and d2["disagree"] > 0.8


def test_hard_scoring():
    h0 = S.hard_score(0, 0, 0, 0, 0, 0, 0, CFG)
    assert h0 == 0.0
    h1 = S.hard_score(600, 0.8, 0.8, 0.9, 1.0, 1.0, 1.0, CFG)
    assert h1 > 0.6
    assert S.surprise_score(-50, 380) > S.surprise_score(10, 20)
    assert S.teaching_value(["SACRIFICE", "KING_ATTACK"], "FORCED_WIN",
                            300, 8) > 0.5


def test_winning_classification():
    assert C.win_tier(20, None, cfg=CFG) == "UNCLEAR"
    assert C.win_tier(150, None, cfg=CFG) == "ADVANTAGE"
    assert C.win_tier(400, None, cfg=CFG) == "WINNING_POSITION"
    assert C.win_tier(900, None, cfg=CFG) == "STRONGLY_WINNING"
    assert C.win_tier(900, None, forced=True, cfg=CFG) == "FORCED_WIN"
    assert C.win_tier(0, 3, cfg=CFG) == "MATE_IN_N"
    assert C.is_gold_tier("MATE") and not C.is_gold_tier("ADVANTAGE")
    b = chess.Board(TACT)
    tags = C.classify(b, F.extract(b))
    assert "MIDDLEGAME" in tags or "OPENING" in tags


def test_gold_selection_and_qc():
    from engine.knowledge.pipeline import KnowledgeMiner
    b = chess.Board(START)
    assert KnowledgeMiner._gold_qc(b, "e2e4", ["e2e4", "e7e5"]) is True
    assert KnowledgeMiner._gold_qc(b, "e9e9", []) is False  # illegal move
    g = S.gold_score(1, 1, 1, 1, 1, 1)
    assert g > S.gold_score(0.1, 0.1, 0.1, 0.1, 0.1, 0.1)


def test_regression_detection():
    db = fresh_db()
    s = KnowledgeSampler(db, CFG)
    h = F.pos_hash(START)
    db.replay_add(h, "gold", 1.0)
    db.mark_status("replay_samples", h, "MASTERED")
    assert s.check_regression(h, True) == "MASTERED"
    assert s.check_regression(h, False) == "REGRESSED"  # was solved, now fails
    db2 = fresh_db()
    s2 = KnowledgeSampler(db2, CFG)
    assert s2.check_regression("deadbeef", False) == "HARD"


def test_replay_sampling_and_mix():
    db = fresh_db()
    s = KnowledgeSampler(db, CFG)
    for i in range(30):
        db.replay_add(f"h{i:04d}", "hard", 0.5 + i / 60.0)
        db.replay_add(f"g{i:04d}", "gold", 0.9)
    got = db.sample_replay("hard", 10)
    assert 0 < len(got) <= 10
    mix = s.mix_counts(100)
    assert sum(mix.values()) == 100 and mix["normal"] > mix["contrastive"]
    batch = s.build_batch(20)
    assert len(batch) <= 20


def test_pattern_statistics():
    db = fresh_db()
    for _ in range(6):
        db.pattern_seen("KING_ATTACK", True)
    for _ in range(4):
        db.pattern_seen("KING_ATTACK", False)
    for _ in range(8):
        db.pattern_seen("SACRIFICE", False)
    s = KnowledgeSampler(db, CFG)
    w = s.pattern_weights()
    assert w["SACRIFICE"] > w["KING_ATTACK"]  # weaker -> higher weight
    weak = s.weakest_patterns(2)
    assert weak[0]["pattern"] == "SACRIFICE"
    s.update_pattern_knowledge("SACRIFICE", 0.3, 0.2, 0.2, 0.1, 0.5)
    assert db.pattern_stats()


def test_game_archive_and_turning_points():
    cps = [10, 15, 5, 350, 420, 900, 1500]
    tp = G.detect_turning_points(cps)
    assert tp["biggest_swing_ply"] >= 0
    assert tp["first_winning_ply"] >= 0
    assert G.conversion_failed([50, 800, 1200, 30, 10], "1/2-1/2") is True
    assert G.conversion_failed([10, 20, 15], "1-0") is False
    moves = [{"fen": START, "move": "e2e4", "cp_before": 10, "cp_after": 15}]
    summ = G.summarize_game(moves, "1-0")
    assert summ["plies"] == 1 and "game_id" in summ


def test_synthetic_variants_legality():
    nbs = V.make_neighbors(TACT, count=4, seed=7)
    assert 1 <= len(nbs) <= 4
    fens = [f for f, _ in nbs]
    assert V.check_legality(fens) == fens  # all legal
    assert len(set(fens)) == len(fens) and START not in fens


def test_contrastive_pairs():
    pairs = V.make_contrastive(TACT, teacher=None, count=2, seed=11)
    assert 1 <= len(pairs) <= 2
    assert all(p["verdict_unknown"] for p in pairs)
    # with a fake teacher, contrast flags appear on big diffs
    pairs2 = V.make_contrastive(TACT, teacher=lambda f: 900.0, count=2,
                                seed=11)
    assert pairs2  # runs without crashing


def test_checkpoint_resume():
    from engine.checkpoint_manager import JobManager
    jm = JobManager()
    job = jm.create_job("knowledge_probe", {"x": 1}, target=100)
    jid = job["job_id"]
    jm.update_job_status(jid, None, completed=41)
    again = jm.create_job("knowledge_probe", {"x": 1}, target=100)
    assert again["job_id"] == jid  # stable id, resume not restart
    assert again["completed"] == 41
    jm.mark_complete(jid)
    assert jm.get_job(jid)["status"] == "COMPLETE"
    jm.delete_job(jid)


def test_db_stats_and_maintenance():
    db = fresh_db()
    db.insert_position(F.pos_hash(START), START)
    db.replay_add(F.pos_hash(START), "gold", 0.9)
    st = db.stats()
    assert st["positions"] == 1 and st["gold"] == 1
    rep = db.maintenance(max_gold=200000)
    assert "gold_evicted" in rep


def test_pipeline_small_run():
    """End-to-end mining on 40 positions, nn teacher, no pool."""
    from engine.knowledge.pipeline import KnowledgeMiner
    db = fresh_db()
    miner = KnowledgeMiner(CFG, db, None, model_version="test_probe")
    fens = [START, TACT,
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3"]
    # expand with game-like plies
    b = chess.Board()
    import random
    rng = random.Random(3)
    while len(fens) < 40:
        mv = rng.choice(list(b.legal_moves))
        b.push(mv)
        if b.is_game_over():
            b.reset()
        else:
            fens.append(b.fen())
    stats = miner.mine_positions(
        fens, source="test", model_path="models/v8_3m_strong.pt")
    assert stats["seen"] == len(fens)
    assert stats["new"] > 0 and stats["teacher_calls"] > 0
    assert db.stats()["positions"] > 0


class TestKnowledgeSuite(unittest.TestCase):
    def test_exact_dedup(self):
        test_exact_dedup()

    def test_fingerprint_stability(self):
        test_fingerprint_stability()

    def test_novel_detection(self):
        test_novel_detection()

    def test_teacher_disagreement(self):
        test_teacher_disagreement()

    def test_hard_scoring(self):
        test_hard_scoring()

    def test_winning_classification(self):
        test_winning_classification()

    def test_gold_selection_and_qc(self):
        test_gold_selection_and_qc()

    def test_regression_detection(self):
        test_regression_detection()

    def test_replay_sampling_and_mix(self):
        test_replay_sampling_and_mix()

    def test_pattern_statistics(self):
        test_pattern_statistics()

    def test_game_archive_and_turning_points(self):
        test_game_archive_and_turning_points()

    def test_synthetic_variants_legality(self):
        test_synthetic_variants_legality()

    def test_contrastive_pairs(self):
        test_contrastive_pairs()

    def test_checkpoint_resume(self):
        test_checkpoint_resume()

    def test_db_stats_and_maintenance(self):
        test_db_stats_and_maintenance()

    def test_pipeline_small_run(self):
        test_pipeline_small_run()
