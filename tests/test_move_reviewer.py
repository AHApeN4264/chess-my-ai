import json
from unittest.mock import Mock

import chess
import chess.engine

from analysis.move_reviewer import MoveReviewer, _evaluate


def test_confirmed_review_deduplicates_and_writes_report(tmp_path, monkeypatch):
    board = chess.Board()
    move = chess.Move.from_uci('e2e4')
    engine = Mock()
    engine.analyse.return_value = dict(pv=[move], score=chess.engine.PovScore(
        chess.engine.Cp(20), chess.WHITE), depth=14)
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', Mock(return_value=engine))
    path = tmp_path / 'overlay.json'
    reviewer = MoveReviewer('fixture', overlay_path=path)
    try:
        assert reviewer.submit(board, move, board_box=(1, 2, 301, 302))
        assert not reviewer.submit(board, move)
        assert not reviewer.submit(board, chess.Move.from_uci('e7e5'))
        item = reviewer.results.get(timeout=3)
        assert item.category == 'Best'
        assert item.before == board.fen()
        assert item.after != item.before
        reviewer.finish_game('<unsafe>')
        reviewer.finish()
        assert reviewer.results.get(timeout=3).startswith('Отчёт судьи сохранён:')
        assert reviewer.results.get(timeout=3) is None
        assert engine.analyse.call_count == 1
        assert json.loads(path.read_text())['played_uci'] == 'e2e4'
        report, = (tmp_path / 'judge_reports').glob('*.html')
        html = report.read_text(encoding='utf-8')
        assert '<svg' in html and '&lt;unsafe&gt;' in html and '<unsafe>' not in html
    finally:
        reviewer.close()
        reviewer.close()
    assert not path.exists()


def test_mate_and_black_perspective():
    board = chess.Board()
    for san in ('f3', 'e5', 'g4'):
        board.push_san(san)
    move = board.parse_san('Qh4#')
    engine = Mock()
    engine.analyse.return_value = dict(pv=[move], score=chess.engine.PovScore(
        chess.engine.Mate(-1), chess.WHITE), depth=14)
    item = _evaluate(engine, board, move)
    assert item.category == 'Best'
    assert '#+1' in item.detail and 'CHECKMATE: 0-1' in item.detail


def test_engine_launch_failure_retries_for_next_move(tmp_path, monkeypatch):
    board = chess.Board()
    move = board.parse_san('e4')
    engine = Mock()
    reply = chess.Move.from_uci('e7e5')
    engine.analyse.return_value = dict(pv=[reply], score=chess.engine.PovScore(
        chess.engine.Cp(0), chess.BLACK), depth=14)
    launch = Mock(side_effect=[FileNotFoundError('fixture'), engine])
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', launch)
    reviewer = MoveReviewer('fixture', overlay_path=tmp_path / 'overlay.json')
    try:
        assert reviewer.submit(board, move)
        assert 'FileNotFoundError' in reviewer.results.get(timeout=3)
        board.push(move)
        assert reviewer.submit(board, reply)
        assert reviewer.results.get(timeout=3).category == 'Best'
        assert launch.call_count == 2
    finally:
        reviewer.close()
