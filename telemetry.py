"""Opt-in, privacy-minimal usage telemetry for Chess AI Pro.

The desktop client never contains a Telegram Bot Token. It sends a small
allow-listed event payload to CHESSNNUE_TELEMETRY_URL; a separately hosted
relay owns the Telegram secret and forwards notifications to the maintainer.
"""
from __future__ import annotations

import atexit
import json
import os
import platform
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parent


def _user_state_dir() -> Path:
    """Return a per-user writable state directory, including packaged installs."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "Chess AI Pro" / "telemetry"
    base = os.environ.get("XDG_STATE_HOME")
    return (Path(base) if base else Path.home() / ".local" / "state") / "chess-ai-pro" / "telemetry"


CONSENT_PATH = _user_state_dir() / "consent.json"
LEGACY_CONSENT_PATH = ROOT / "data" / "telemetry" / "consent.json"
_INSTALL_ID_CACHE = None
APP_VERSION = "Chess-AI-Pro"
_REQUEST_TIMEOUT_S = 4.0
_SESSION_LOCK = threading.RLock()
_SESSION_ID = None
_SESSION_OWNER = False
_SESSION_STARTED = None
_SESSION_ENTRYPOINT = None
_SESSION_ENDED = False
_HEARTBEAT_STARTED = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_consent():
    saved = None
    for path in (CONSENT_PATH, LEGACY_CONSENT_PATH):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                saved = value
                break
        except (OSError, ValueError, TypeError):
            continue

    # Environment variables override the decision, but retain the persisted
    # installation ID so it stays stable across separate program launches.
    override = os.environ.get("CHESSNNUE_TELEMETRY_CONSENT", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return {**(saved or {}), "consent": True}
    if override in ("0", "false", "no", "off"):
        return {**(saved or {}), "consent": False}
    return saved


def _write_consent(consent: bool) -> dict:
    current = _read_consent() or {}
    install_id = str(current.get("install_id") or uuid4().hex)
    payload = {
        "consent": bool(consent),
        "install_id": install_id,
        "updated_at": _utc_now(),
    }
    try:
        CONSENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = CONSENT_PATH.with_name(CONSENT_PATH.name + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, CONSENT_PATH)
    except OSError:
        pass
    return payload


def ensure_consent() -> bool:
    """Ask once on first GUI launch. Headless runs remain opted out."""
    current = _read_consent()
    if current is not None and isinstance(current.get("consent"), bool):
        return bool(current["consent"])
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        accepted = messagebox.askyesno(
            "Chess AI Pro · статистика использования",
            "Разрешить отправку технических событий разработчику через Telegram?\n\n"
            "Будут передаваться имя устройства, версия ОС и программы, "
            "этап установки/запуска, длительность и случайные ID установки/сеанса.\n"
            "Ходы, партии, файлы, имя пользователя, пароли и содержимое "
            "компьютера не отправляются. Cloudflare видит сетевой IP для "
            "ограничения частоты запросов, но IP не включается в Telegram-отчёт.\n\n"
            "Отказ не влияет на работу программы. Согласие можно изменить "
            "переменной CHESSNNUE_TELEMETRY_CONSENT (1 или 0).",
            parent=root,
        )
        _write_consent(bool(accepted))
        root.destroy()
        return bool(accepted)
    except Exception:
        return False


def _install_id() -> str:
    """Return a stable per-install ID after consent, never a user/account ID."""
    global _INSTALL_ID_CACHE
    if _INSTALL_ID_CACHE:
        return _INSTALL_ID_CACHE
    current = _read_consent() or {}
    install_id = current.get("install_id")
    if install_id:
        _INSTALL_ID_CACHE = str(install_id)[:64]
        return _INSTALL_ID_CACHE
    if current.get("consent") is True:
        saved = _write_consent(True)
        _INSTALL_ID_CACHE = str(saved.get("install_id") or uuid4().hex)
        return _INSTALL_ID_CACHE
    return "not-persisted"


def _endpoint() -> str | None:
    value = str(os.environ.get("CHESSNNUE_TELEMETRY_URL", "") or "").strip()
    if not value:
        return None
    try:
        parsed = urlparse(value)
        if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1"):
            return None
        if not parsed.hostname:
            return None
        return value
    except ValueError:
        return None


def _payload(event: str, stage: str, *, entrypoint=None, duration_seconds=None,
             component=None, status=None):
    payload = {
        "schema": 1,
        "event_id": uuid4().hex,
        "event": str(event)[:48],
        "stage": str(stage)[:64],
        "timestamp_utc": _utc_now(),
        "install_id": _install_id(),
        "session_id": str(_SESSION_ID or "")[:64],
        "device_name": socket.gethostname()[:128],
        "platform": platform.system()[:32],
        "os_version": platform.release()[:64],
        "app_version": APP_VERSION,
        "python_version": platform.python_version(),
        "entrypoint": str(entrypoint or _SESSION_ENTRYPOINT or "unknown")[:128],
    }
    if duration_seconds is not None:
        payload["duration_seconds"] = max(0, min(31_536_000, int(duration_seconds)))
    if component:
        payload["component"] = str(component)[:64]
    if status:
        payload["status"] = str(status)[:32]
    return payload


def _post(payload, *, wait=False):
    endpoint = _endpoint()
    if endpoint is None:
        return False

    def do_post():
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request = Request(
                endpoint,
                data=data,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "User-Agent": "ChessAIPro-Telemetry/1",
                },
                method="POST",
            )
            with urlopen(request, timeout=_REQUEST_TIMEOUT_S) as response:
                return 200 <= int(getattr(response, "status", 200)) < 300
        except (OSError, URLError, ValueError, TypeError):
            return False
        except Exception:
            return False

    if wait:
        return do_post()
    try:
        threading.Thread(target=do_post, name="chess-telemetry-send", daemon=True).start()
        return True
    except RuntimeError:
        return False


def report_stage(event: str, stage: str, *, component=None, status=None):
    """Send a lifecycle event. No arbitrary metadata or local paths are accepted."""
    if not ensure_consent():
        return False
    return _post(_payload(event, stage, component=component, status=status))


def _heartbeat_loop():
    while True:
        time.sleep(600)
        with _SESSION_LOCK:
            if _SESSION_ENDED or not _SESSION_OWNER:
                return
            started = _SESSION_STARTED
            entrypoint = _SESSION_ENTRYPOINT
        if started is None:
            return
        duration = int(max(0.0, time.monotonic() - started))
        _post(_payload("session_heartbeat", "using",
                       entrypoint=entrypoint, duration_seconds=duration))


def end_session():
    global _SESSION_ENDED
    with _SESSION_LOCK:
        if _SESSION_ENDED or not _SESSION_OWNER or _SESSION_STARTED is None:
            return
        _SESSION_ENDED = True
        duration = int(max(0.0, time.monotonic() - _SESSION_STARTED))
        entrypoint = _SESSION_ENTRYPOINT
    _post(_payload("session_finished", "closed",
                   entrypoint=entrypoint, duration_seconds=duration), wait=True)


def start_session(entrypoint: str):
    """Start one logical user session, shared by launcher child processes."""
    global _SESSION_ID, _SESSION_OWNER, _SESSION_STARTED
    global _SESSION_ENTRYPOINT, _HEARTBEAT_STARTED

    if not ensure_consent():
        return None
    with _SESSION_LOCK:
        if _SESSION_ID is not None:
            return _SESSION_ID

        inherited = str(os.environ.get("CHESSNNUE_TELEMETRY_SESSION_ID", "") or "").strip()
        if inherited:
            _SESSION_ID = inherited[:64]
            _SESSION_OWNER = False
            try:
                _SESSION_STARTED = float(os.environ.get("CHESSNNUE_TELEMETRY_STARTED_MONO", ""))
            except (TypeError, ValueError):
                _SESSION_STARTED = None
            _SESSION_ENTRYPOINT = str(
                os.environ.get("CHESSNNUE_TELEMETRY_ENTRYPOINT", entrypoint)
            )[:128]
            return _SESSION_ID

        _SESSION_ID = uuid4().hex
        _SESSION_OWNER = True
        _SESSION_STARTED = time.monotonic()
        _SESSION_ENTRYPOINT = str(entrypoint or "unknown")[:128]
        os.environ["CHESSNNUE_TELEMETRY_SESSION_ID"] = _SESSION_ID
        os.environ["CHESSNNUE_TELEMETRY_STARTED_MONO"] = str(_SESSION_STARTED)
        os.environ["CHESSNNUE_TELEMETRY_ENTRYPOINT"] = _SESSION_ENTRYPOINT
        atexit.register(end_session)
        _post(_payload("application_started", "using",
                       entrypoint=_SESSION_ENTRYPOINT, duration_seconds=0))
        if not _HEARTBEAT_STARTED:
            _HEARTBEAT_STARTED = True
            threading.Thread(target=_heartbeat_loop,
                             name="chess-telemetry-heartbeat", daemon=True).start()
        return _SESSION_ID


__all__ = ["ensure_consent", "start_session", "report_stage", "end_session"]
