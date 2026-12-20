"""Real screen state machine with deterministic boards; no real capture/input."""
from collections import Counter
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import pytest

from analysis.move_reviewer import MoveReviewer
from screen_autoplay import RealtimeController, ScreenAutoPlayer, ScreenState


@pytest.mark.parametrize('fen,result', [
    ('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3', '0-1'),
    ('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1', '1/2-1/2'),
    ('7k/8/6K1/8/8/8/8/8 b - - 0 1', '1/2-1/2'),
])
def test_terminal_observation_finalizes_actual_game(tmp_path, fen, result):
    reviewer = MoveReviewer('unused', overlay_path=tmp_path / 'overlay.json')
    player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
    player.board = chess.Board(fen)
    assert player.board.result() == result
    player._move_review = reviewer
    player._event_counts = Counter()
    player._govern_resources = Mock()
    player.stop_event = Event()
    player.log = Mock()
    runtime = RealtimeController.__new__(RealtimeController)
    runtime.player = player
    runtime.broker = SimpleNamespace(realtime=True)
    runtime.profile = SimpleNamespace(name='integration', target_end_to_end_ms=0,
                                      target_capture_hz=1, normal_confirm_frames=2)
    runtime.input = None
    runtime.sanity_stop = Event()
    runtime.sanity_request = Event()
    runtime._initialize_until_ready = Mock(return_value=True)
    runtime._sanity_loop = Mock()
    runtime._select_capture_backend = Mock(return_value=False)
    try:
        assert runtime.run() == 0
        assert player.state == ScreenState.GAME_OVER
        assert player._last_game_result == result
        player._set_state(ScreenState.GAME_OVER)
        reviewer.finish()
        notices = []
        while (item := reviewer.results.get(timeout=3)) is not None:
            notices.append(item)
        assert sum(str(item).startswith('Отчёт судьи сохранён:') for item in notices) == 1
        assert f'Result: {result}' in reviewer.report_path.read_text(encoding='utf-8')
        assert not runtime.sanity_thread.is_alive()
    finally:
        reviewer.close()


def test_wait_stable_keeps_on_disk_hint(tmp_path):
    player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
    player._event_counts = Counter()
    player._govern_resources = Mock()
    player.log = Mock()
    hint = tmp_path / 'hint.json'
    hint.write_text('{"uci":"e2e4","revision":1}', encoding='utf-8')
    player._hint_path = lambda: hint
    player._set_state(ScreenState.WAIT_STABLE)
    assert hint.is_file()
    player._set_state(ScreenState.RESYNC)
    assert not hint.exists()
