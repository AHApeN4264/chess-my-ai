import json
from unittest.mock import Mock

import telemetry


def test_telemetry_is_disabled_when_consent_is_no(monkeypatch):
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_CONSENT", "0")
    post = Mock()
    monkeypatch.setattr(telemetry, "_post", post)
    assert telemetry.report_stage("application_started", "using") is False
    post.assert_not_called()


def test_telemetry_payload_contains_only_approved_device_fields(monkeypatch):
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_CONSENT", "1")
    payload = telemetry._payload(
        "session_finished", "closed",
        entrypoint="main.py", duration_seconds=123,
    )
    assert payload["device_name"]
    assert payload["duration_seconds"] == 123
    assert payload["event"] == "session_finished"
    assert not ({"username", "user", "ip", "local_ip", "file_path",
                 "game", "fen", "moves", "bot_token"} & set(payload))


def test_client_accepts_https_endpoint_only(monkeypatch):
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_URL", "https://example.test/v1/telemetry")
    assert telemetry._endpoint() == "https://example.test/v1/telemetry"
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_URL", "http://example.test/v1/telemetry")
    assert telemetry._endpoint() is None


def test_session_child_reuses_parent_session_without_duplicate_start(monkeypatch):
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_CONSENT", "1")
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_SESSION_ID", "parent-session")
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_STARTED_MONO", "100.0")
    monkeypatch.setenv("CHESSNNUE_TELEMETRY_ENTRYPOINT", "launcher.py")
    post = Mock()
    monkeypatch.setattr(telemetry, "_post", post)
    telemetry._SESSION_ID = None
    telemetry._SESSION_OWNER = False
    assert telemetry.start_session("main.py") == "parent-session"
    post.assert_not_called()
    telemetry._SESSION_ID = None
