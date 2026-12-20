"""Champion snapshots + rollback (§73-75).

Every successful promotion first snapshots the outgoing champion as
``models/champion_v<N>.pt`` with full provenance
(``models/champions.jsonl``: version, parent, metrics, dataset, time).
Rollback restores the newest snapshot over the champion path — a weaker
model can therefore never silently displace a stronger one.
"""

from __future__ import annotations

import json
import os
import shutil
import time

from config import MODELS_DIR

LEDGER = os.path.join(MODELS_DIR, "champions.jsonl")


def _read_ledger() -> list:
    out = []
    if os.path.isfile(LEDGER):
        with open(LEDGER, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
    return out


def current_version() -> int:
    return max([0] + [int(r.get("version", 0)) for r in _read_ledger()])


def snapshot_champion(champion_path: str, metrics: dict = None,
                      parent: str = None, dataset: str = None) -> dict:
    """Copy the current champion aside BEFORE any replacement."""
    if not os.path.isfile(champion_path):
        raise FileNotFoundError(f"champion missing: {champion_path}")
    ver = current_version() + 1
    snap = os.path.join(MODELS_DIR, f"champion_v{ver}.pt")
    shutil.copyfile(champion_path, snap)
    rec = {"version": ver, "snapshot": snap, "champion_path": champion_path,
           "parent": parent, "metrics": metrics or {},
           "dataset": dataset, "at": time.time()}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def rollback(champion_path: str) -> dict:
    """Restore the newest snapshot over the champion path."""
    entries = _read_ledger()
    if not entries:
        raise RuntimeError("no champion snapshots to roll back to")
    rec = max(entries, key=lambda r: int(r.get("version", 0)))
    snap = rec["snapshot"]
    if not os.path.isfile(snap):
        raise FileNotFoundError(f"snapshot missing: {snap}")
    shutil.copyfile(snap, champion_path)
    return {"restored_version": rec["version"], "from": snap,
            "to": champion_path, "at": time.time()}
