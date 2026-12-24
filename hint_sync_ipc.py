"""Filesystem protocol for the existing manual live-board sync request."""
import json
from pathlib import Path
import time
from uuid import uuid4

TIMEOUT = 30.0
REPAIR_TIMEOUT = 120.0
ACTIVE = {'received', 'checking', 'repair_queued'}


def response_path(path):
    return Path(path).with_suffix('.response.json')


def write_message(path, payload):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(payload), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_message(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('IPC message must be an object')
    return payload
