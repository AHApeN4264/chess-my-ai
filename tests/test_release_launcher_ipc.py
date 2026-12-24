"""Launcher/worker request and acknowledgement without creating a Tk window."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import chess

from chess_ai_pro_launcher import ScreenAutoLauncher
from screen_autoplay import RealtimeController, ScreenAutoPlayer
import hint_sync_ipc


def test_launcher_worker_launcher_round_trip(tmp_path, monkeypatch):
    path = tmp_path / 'sync.request'
    env = {'CHESS_HINT_TURN_SYNC_FILE': str(path)}
    monkeypatch.setenv('CHESS_HINT_TURN_SYNC_FILE', str(path))
    launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
    launcher._hint_engine_proc = SimpleNamespace(poll=lambda: None)
    launcher._hint_process_environment = lambda: (Path('.'), tmp_path, env)
    launcher._worker_log = Mock()
    launcher.status = Mock()
    assert launcher.request_hint_turn_sync()
    request = hint_sync_ipc.read_message(path)
    assert not launcher.request_hint_turn_sync()
    assert hint_sync_ipc.read_message(path) == request

    player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
    player.hint_mode = True
    player.stop_event = Event()
    player.board = chess.Board()
    player.side = "white"
    player._screen_state_verified = True
    player._set_state = Mock()
    player.log = Mock()
    player._resync_or_halt = Mock(return_value=True)
    player.turn_ownership = Mock(return_value={'our_turn': True})
    controller = RealtimeController.__new__(RealtimeController)
    controller.player = player
    controller.broker = Mock()
    assert controller._handle_hint_turn_sync_request()
    launcher._poll_hint_sync_result()
    assert launcher._hint_sync_pending is None
    launcher.status.set.assert_called_with(
        'Позиция проверена; очередь установлена на ваш ход.')
