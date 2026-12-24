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
        assert item.category == 'Лучший'
        assert item.before == board.fen()
        assert item.after != item.before
        reviewer.finish_game('<unsafe>')
        reviewer.finish()
        assert reviewer.results.get(timeout=3).startswith('Отчёт судьи сохранён:')
        assert reviewer.results.get(timeout=3) is None
        assert engine.analyse.call_count == 1
        assert json.loads(path.read_text(encoding='utf-8'))['played_uci'] == 'e2e4'
        report, = (tmp_path / 'judge_reports').glob('*.html')
        html = report.read_text(encoding='utf-8')
        assert '<svg' in html and '&lt;unsafe&gt;' in html and '<unsafe>' not in html
    finally:
        reviewer.close()
        reviewer.close()
    assert not path.exists()


def test_overlay_visibility_survives_review_updates_and_hides_with_board(tmp_path):
    path = tmp_path / 'overlay.json'
    reviewer = MoveReviewer('unused', overlay_path=path)
    try:
        reviewer.publish_status('Жду ход', board_box=(10, 20, 810, 820),
                                flipped=False, board_hwnd=4321)
        initial = json.loads(path.read_text(encoding='utf-8'))
        assert initial['visible'] is True
        assert initial['board_hwnd'] == 4321
        reviewer._latest = dict(kind='review', fen=chess.STARTING_FEN,
                                played_uci='e2e4', best_uci='d2d4',
                                rating=6, category='Хороший', detail='',
                                better_line='')
        reviewer.publish_status('', board_box=(10, 20, 810, 820),
                                flipped=False)
        updated = json.loads(path.read_text(encoding='utf-8'))
        assert updated['board_hwnd'] == 4321
        assert updated['visible'] is True
        reviewer.publish_board_hidden()
        hidden = json.loads(path.read_text(encoding='utf-8'))
        assert hidden['visible'] is False
        assert hidden['board_hwnd'] == 4321
    finally:
        reviewer.close()


def test_mate_and_black_perspective():
    board = chess.Board()
    for san in ('f3', 'e5', 'g4'):
        board.push_san(san)
    move = board.parse_san('Qh4#')
    engine = Mock()
    engine.analyse.return_value = dict(pv=[move], score=chess.engine.PovScore(
        chess.engine.Mate(-1), chess.WHITE), depth=14)
    item = _evaluate(engine, board, move)
    assert item.category == 'Лучший'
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
        assert reviewer.results.get(timeout=3).category == 'Лучший'
        assert launch.call_count == 2
    finally:
        reviewer.close()


def test_unexpected_engine_error_does_not_kill_review_worker(tmp_path, monkeypatch):
    board = chess.Board()
    first = board.parse_san('e4')
    second = chess.Move.from_uci('e7e5')
    engine = Mock()
    engine.analyse.side_effect = [RuntimeError('unexpected engine failure'),
                                  _good_analysis(first), _good_analysis(second)]
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', Mock(return_value=engine))
    reviewer = MoveReviewer('fixture', overlay_path=tmp_path / 'overlay.json')
    try:
        assert reviewer.submit(board, first)
        assert 'RuntimeError' in reviewer.results.get(timeout=3)
        assert reviewer.results.get(timeout=3).category == 'Лучший'
        board.push(first)
        assert reviewer.submit(board, second)
        assert reviewer.results.get(timeout=3).category == 'Лучший'
        assert reviewer._thread.is_alive()
    finally:
        reviewer.close()


def _good_analysis(move):
    return dict(pv=[move], score=chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE), depth=14)


def _journal_rows(reviewer):
    from contextlib import closing
    with closing(reviewer._connect()) as db:
        return db.execute('SELECT state, error FROM jobs ORDER BY ply').fetchall()


def test_bad_response_retries_and_records_permanent_failure(tmp_path, monkeypatch):
    board = chess.Board()
    first = board.parse_san('e4')
    second = chess.Move.from_uci('e7e5')
    first_engine, second_engine, third_engine, fourth_engine = (Mock() for _ in range(4))
    first_engine.analyse.return_value = {'pv': []}
    second_engine.analyse.return_value = _good_analysis(first)
    third_engine.analyse.return_value = _good_analysis(first)  # illegal from Black's root
    fourth_engine.analyse.return_value = {**_good_analysis(second), 'depth': None}
    launch = Mock(side_effect=[first_engine, second_engine, third_engine, fourth_engine])
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', launch)
    # Force a restart on job two by sending an invalid PV from the existing engine.
    second_engine.analyse.side_effect = [_good_analysis(first), _good_analysis(first)]
    reviewer = MoveReviewer('fixture', overlay_path=tmp_path / 'review.json')
    try:
        assert reviewer.submit(board, first)
        board.push(first)
        assert reviewer.submit(board, second)
        reviewer.finish_game('1/2-1/2')
        reviewer.finish()
        while reviewer.results.get(timeout=3) is not None:
            pass
        done, failed = _journal_rows(reviewer)
        assert done == ('DONE', None)
        assert failed[0] == 'FAILED' and 'illegal move' in failed[1]
        assert launch.call_count == 3
        assert 'Не удалось проверить' in reviewer.report_path.read_text(encoding='utf-8')
    finally:
        reviewer.close()


def test_recovery_of_processing_row_and_missing_report(tmp_path, monkeypatch):
    from contextlib import closing
    import threading
    board = chess.Board()
    move = board.parse_san('e4')
    started, release = threading.Event(), threading.Event()
    pending_engine, working = Mock(), Mock()

    def interrupted(*args, **kwargs):
        started.set()
        assert release.wait(3)
        raise chess.engine.EngineTerminatedError('cancelled')

    pending_engine.analyse.side_effect = interrupted
    pending_engine.close.side_effect = release.set
    working.analyse.return_value = _good_analysis(move)
    monkeypatch.setattr(chess.engine.SimpleEngine, 'popen_uci', Mock(side_effect=[pending_engine, working]))
    path = tmp_path / 'review.json'
    first = MoveReviewer('fixture', overlay_path=path)
    try:
        assert first.submit(board, move)
        assert started.wait(3)
        first.finish_game('1-0')
    finally:
        first.close()
    # Simulate the durable state left by a hard exit (no cancellation handler).
    with closing(first._connect()) as db, db:
        db.execute("UPDATE jobs SET state='PROCESSING'")
    second = MoveReviewer('fixture', overlay_path=path, game_id=first.game_id)
    try:
        second.finish()
        while second.results.get(timeout=3) is not None:
            pass
        assert _journal_rows(second) == [('DONE', None)]
        assert 'Результат партии: 1-0' in second.report_path.read_text(encoding='utf-8')
        second.report_path.unlink()  # analysis persisted but HTML absent
    finally:
        second.close()
    recovered = MoveReviewer('fixture', overlay_path=path, game_id=first.game_id)
    separate = MoveReviewer('fixture', overlay_path=tmp_path / 'other.json')
    try:
        recovered.finish()
        while recovered.results.get(timeout=3) is not None:
            pass
        assert recovered.report_path.is_file()
        assert not recovered.submit(board, move)
        assert _journal_rows(separate) == []
    finally:
        recovered.close()
        separate.close()


def test_close_exception_uses_owned_transport_and_still_joins(tmp_path):
    reviewer = MoveReviewer('fixture', overlay_path=tmp_path / 'overlay.json')
    engine = Mock()
    engine.close.side_effect = OSError('close failed')
    with reviewer._lock:
        reviewer._engine = engine
    assert reviewer.close()
    assert not reviewer._thread.is_alive()
    engine.transport.kill.assert_called()
    assert reviewer.close()


def test_corrupt_pending_payload_is_reported_not_retried(tmp_path):
    from contextlib import closing
    path = tmp_path / 'overlay.json'
    reviewer = MoveReviewer('unused', overlay_path=path)
    reviewer.close()
    with closing(reviewer._connect()) as db, db:
        db.execute("INSERT INTO jobs(event_id,ply,before,after,uci,payload,state) "
                   "VALUES ('broken',0,'','','e2e4','{','PENDING')")
    recovered = MoveReviewer('unused', overlay_path=path, game_id=reviewer.game_id)
    try:
        recovered.finish()
        notices = []
        while (item := recovered.results.get(timeout=3)) is not None:
            notices.append(item)
        failed, = _journal_rows(recovered)
        assert failed[0] == 'FAILED' and 'Invalid journal entry' in failed[1]
        assert 'Не удалось проверить' in recovered.report_path.read_text(encoding='utf-8')
    finally:
        recovered.close()


def test_close_reports_join_timeout_without_removing_live_overlay(tmp_path):
    path = tmp_path / 'overlay.json'
    reviewer = MoveReviewer('unused', overlay_path=path)
    reviewer.close()
    path.write_text('{}', encoding='utf-8')
    thread = Mock()
    thread.is_alive.return_value = True
    reviewer._thread = thread
    assert not reviewer.close()
    thread.join.assert_called_once_with(timeout=4.0)
    assert path.is_file()
    thread.is_alive.return_value = False
    assert reviewer.close()
    assert not path.exists()


def test_close_during_real_uci_subprocess_analysis(tmp_path):
    """Exercise python-chess transport and process reaping with a UCI fixture."""
    import sys
    import time
    marker = tmp_path / 'analysing'
    program = tmp_path / 'uci_fixture.py'
    program.write_text('''
import pathlib
import sys
import time
for line in sys.stdin:
    line = line.strip()
    if line == 'uci':
        print('id name Local UCI fixture\\nuciok', flush=True)
    elif line == 'isready':
        print('readyok', flush=True)
    elif line.startswith('go '):
        pathlib.Path(sys.argv[1]).touch()
        time.sleep(20)
''', encoding='utf-8')
    reviewer = MoveReviewer([sys.executable, '-u', program, marker],
                            overlay_path=tmp_path / 'overlay.json')
    board = chess.Board()
    try:
        assert reviewer.submit(board, board.parse_san('e4'))
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists()
        engine = reviewer._engine
        assert engine is not None
        assert reviewer.close()
        assert isinstance(engine.returncode.result(timeout=3), int)
        assert _journal_rows(reviewer) == [('PENDING', None)]
    finally:
        reviewer.close()


def test_close_after_terminal_flushes_report(tmp_path):
    reviewer = MoveReviewer('unused', overlay_path=tmp_path / 'overlay.json')
    try:
        reviewer.finish_game('1/2-1/2')
        assert reviewer.close()
        assert 'Результат партии: 1/2-1/2' in reviewer.report_path.read_text(encoding='utf-8')
    finally:
        reviewer.close()


def test_journal_owner_is_exclusive_across_processes_and_released_on_crash(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    import pytest
    from analysis.journal_lock import JournalInUseError

    path = tmp_path / 'child-overlay.json'
    game_id = '432bc47c21354fd6a901abaadd522937'
    child = subprocess.Popen([sys.executable, '-u', '-c', '''
import sys
from analysis.move_reviewer import MoveReviewer
reviewer = MoveReviewer('unused', overlay_path=sys.argv[1], game_id=sys.argv[2])
print('owned', flush=True)
sys.stdin.read()
''', str(path), game_id], cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'owned'
        with pytest.raises(JournalInUseError, match='active owner'):
            MoveReviewer('unused', overlay_path=tmp_path / 'other.json', game_id=game_id)
    finally:
        child.kill()
        child.communicate(timeout=5)
    reviewer = MoveReviewer('unused', overlay_path=tmp_path / 'recovered.json', game_id=game_id)
    assert reviewer.close()
    again = MoveReviewer('unused', overlay_path=tmp_path / 'again.json', game_id=game_id)
    assert again.close()


def test_report_retries_then_recovers_from_retained_journal(tmp_path, monkeypatch):
    import errno
    import analysis.move_reviewer as module

    real_write = module._write_atomic
    failure = Mock(side_effect=[PermissionError('permission denied'), OSError(errno.ENOSPC, 'disk full')])
    monkeypatch.setattr(module, '_write_atomic', failure)
    reviewer = MoveReviewer('unused', overlay_path=tmp_path / 'overlay.json')
    reviewer.finish_game('1-0')
    reviewer.finish()
    messages = []
    while (message := reviewer.results.get(timeout=3)) is not None:
        messages.append(message)
    assert failure.call_count == 2
    assert all('Не удалось записать отчёт' in message for message in messages)
    assert not reviewer.report_path.exists()
    assert reviewer.close()
    transient = Mock(side_effect=[PermissionError('replace temporarily blocked'), None])

    def flaky_write(path, content):
        transient()
        return real_write(path, content)

    monkeypatch.setattr(module, '_write_atomic', flaky_write)
    recovered = MoveReviewer('unused', overlay_path=tmp_path / 'new.json', game_id=reviewer.game_id)
    try:
        recovered.finish()
        first = recovered.results.get(timeout=3)
        assert 'Не удалось записать' in first
        assert 'Отчёт судьи сохранён:' in recovered.results.get(timeout=3)
        assert recovered.results.get(timeout=3) is None
        assert transient.call_count == 2
        assert 'Результат партии: 1-0' in recovered.report_path.read_text(encoding='utf-8')
    finally:
        recovered.close()


def test_best_move_is_not_automatically_brilliant():
    board = chess.Board()
    move = board.parse_san("e4")
    engine = Mock()
    engine.analyse.return_value = _good_analysis(move)
    item = _evaluate(engine, board, move)
    assert item.category == "Лучший"
    assert engine.analyse.call_count == 1


def test_brilliant_is_reserved_for_a_sound_piece_sacrifice():
    board = chess.Board("4k3/8/p7/8/2B5/8/8/4K3 w - - 0 1")
    move = chess.Move.from_uci("c4b5")
    assert board.is_valid() and move in board.legal_moves
    after = board.copy(stack=False)
    after.push(move)
    capture = chess.Move.from_uci("a6b5")
    assert capture in after.legal_moves
    after_capture = after.copy(stack=False)
    after_capture.push(capture)
    white_reply = next(iter(after_capture.legal_moves))

    def analysis(position, limit, root_moves=None):
        if position.fen() == board.fen():
            return {**_good_analysis(move), "depth": int(limit.depth)}
        if position.fen() == after.fen():
            return dict(
                pv=[capture],
                score=chess.engine.PovScore(chess.engine.Cp(50), chess.WHITE),
                depth=18,
            )
        if position.fen() == after_capture.fen():
            return dict(
                pv=[white_reply],
                score=chess.engine.PovScore(chess.engine.Cp(50), chess.WHITE),
                depth=18,
            )
        raise AssertionError("Unexpected board passed to the brilliant-move verifier")

    engine = Mock()
    engine.analyse.side_effect = analysis
    item = _evaluate(engine, board, move)
    assert item.category == "Блестящий"
    assert item.depth >= 18
    assert "подтверждённая жертва" in item.detail
