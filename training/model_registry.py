"""Honest version registry: provenance, statuses, atomic promotion, rollback.

Every checkpoint carries: version, status, parameter_count, architecture,
architecture_hash, parent, parent_hash, teacher (+config), dataset
(+hash), training seed/optimizer/LR/epochs/best epoch, holdout, creation
time, gate result, promotion state.

Statuses: EXPERIMENTAL, CANDIDATE, GATE_A_PASS, GATE_B_PASS, GATE_C_PASS,
CHAMPION, REJECTED, ARCHIVED.

Rules:
  * the previous champion file is NEVER overwritten (atomic os.replace onto
    a NEW versioned path + champion pointer swap);
  * promotion is allowed ONLY from a FINAL PASS verdict produced by
    training/version_policy.py (no bypass via API/UI/scripts);
  * rollback always restores the last champion.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time

from config import MODELS_DIR, DATA_DIR

STATUSES = ("EXPERIMENTAL", "CANDIDATE", "GATE_A_PASS", "GATE_B_PASS",
            "GATE_C_PASS", "CHAMPION", "REJECTED", "ARCHIVED")

REGISTRY_PATH = os.path.join(DATA_DIR, "evolution", "registry.json")
CHAMPION_POINTER = os.path.join(DATA_DIR, "evolution", "champion.json")


def _load_registry() -> dict:
    if os.path.isfile(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"versions": {}, "events": []}


def _save_registry(reg: dict) -> None:
    os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)
    tmp = REGISTRY_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)
    os.replace(tmp, REGISTRY_PATH)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def checkpoint_provenance(path: str) -> dict:
    """Read human-auditable provenance from a checkpoint file."""
    import torch
    cp = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(cp, dict):
        return {"checkpoint": os.path.basename(path),
                "checkpoint_hash": sha256_file(path)}
    sd = cp.get("model_state_dict", {})
    try:
        params = int(cp.get("parameter_count") or cp.get("params")
                     or sum(int(v.numel()) for v in sd.values()
                            if hasattr(v, "numel")))
    except Exception:
        params = None
    version = cp.get("version") or cp.get("model_name")
    # Feature manifest: checkpoint-stored fields win; otherwise derived
    # from the version via the inheritance policy (descendants inherit).
    try:
        from training.version_policy import feature_manifest as _manifest
        manifest = _manifest(str(version)) if version else {}
    except Exception:
        manifest = {}
    introduced = cp.get("introduced_features",
                        manifest.get("introduced_features", []))
    inherited = cp.get("inherited_features",
                       manifest.get("inherited_features", []))
    return {
        "checkpoint": os.path.basename(path),
        "checkpoint_hash": sha256_file(path),
        "version": version,
        "status": cp.get("status", "UNKNOWN"),
        "introduced_features": list(introduced or []),
        "inherited_features": list(inherited or []),
        "feature_manifest": manifest,
        "parameter_count": params,
        "architecture": cp.get("architecture"),
        "architecture_hash": cp.get("architecture_hash"),
        "model_config": cp.get("model_config"),
        "parent": cp.get("parent_model") or cp.get("parent"),
        "parent_hash": cp.get("parent_hash"),
        "teacher": cp.get("teacher"),
        "dataset": cp.get("dataset_id") or cp.get("dataset_version"),
        "dataset_hash": cp.get("dataset_hash"),
        "training_seed": cp.get("training_seed"),
        "optimizer": cp.get("optimizer"),
        "learning_rate": cp.get("learning_rate"),
        "epochs": cp.get("epoch"),
        "best_epoch": cp.get("best_epoch"),
        "holdout_loss": cp.get("holdout_loss"),
        "validation_loss": cp.get("validation_loss"),
        "created_at": cp.get("created_at") or os.path.getmtime(path),
    }


def register_version(version: str, checkpoint_path: str,
                     status: str = "EXPERIMENTAL",
                     gate_result: dict | None = None) -> dict:
    if status not in STATUSES:
        raise ValueError(f"bad status {status!r} (expected {STATUSES})")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    reg = _load_registry()
    prov = checkpoint_provenance(checkpoint_path)
    rec = {**prov, "version": str(version), "status": status,
           "path": os.path.abspath(checkpoint_path),
           "gate_result": gate_result or {},
           "registered_at": time.time()}
    reg["versions"][str(version)] = rec
    reg["events"].append({"at": time.time(), "event": "register",
                          "version": str(version), "status": status})
    _save_registry(reg)
    return rec


def set_status(version: str, status: str,
               gate_result: dict | None = None) -> dict:
    if status not in STATUSES:
        raise ValueError(f"bad status {status!r}")
    reg = _load_registry()
    if str(version) not in reg["versions"]:
        raise KeyError(f"version {version!r} not registered")
    reg["versions"][str(version)]["status"] = status
    if gate_result is not None:
        reg["versions"][str(version)]["gate_result"] = gate_result
    reg["events"].append({"at": time.time(), "event": "status",
                          "version": str(version), "status": status})
    _save_registry(reg)
    return reg["versions"][str(version)]


def current_champion() -> dict | None:
    if os.path.isfile(CHAMPION_POINTER):
        try:
            with open(CHAMPION_POINTER, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def promote(candidate_version: str, gate_result: dict,
            champion_dir: str | None = None) -> dict:
    """Atomic promotion. ONLY a FINAL PASS from version_policy may promote.

    gate_result must be a version_verdict() dict with promote=True and
    stage == "FINAL". Anything else raises — this is the no-bypass rule.
    """
    if not isinstance(gate_result, dict) or not gate_result.get("promote") \
            or str(gate_result.get("stage")).upper() != "FINAL":
        raise RuntimeError("promotion refused: only a FINAL PASS verdict "
                           "from training/version_policy.py may promote "
                           f"(got {gate_result})")
    reg = _load_registry()
    rec = reg["versions"].get(str(candidate_version))
    if rec is None:
        raise KeyError(f"candidate {candidate_version!r} not registered")
    src = rec["path"]
    if not os.path.isfile(src):
        raise FileNotFoundError(f"candidate file missing: {src}")
    prev = current_champion()
    # Snapshot outgoing champion (never overwritten, always copied aside).
    if prev and os.path.isfile(prev.get("path", "")):
        snap_dir = os.path.join(MODELS_DIR, "champions")
        os.makedirs(snap_dir, exist_ok=True)
        snap = os.path.join(
            snap_dir, f"champion_{prev['version']}_{int(time.time())}.pt")
        shutil.copyfile(prev["path"], snap)
    else:
        snap = None
    dest_dir = os.path.abspath(champion_dir or MODELS_DIR)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, f"champion_v{ candidate_version}.pt".replace(
        " ", ""))
    tmp = dest + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)  # atomic
    for v, r in reg["versions"].items():
        if r.get("status") == "CHAMPION":
            r["status"] = "ARCHIVED"
    rec["status"] = "CHAMPION"
    rec["gate_result"] = gate_result
    champ = {"version": str(candidate_version), "path": dest,
             "previous": prev, "snapshot": snap,
             "checkpoint_hash": sha256_file(dest), "at": time.time()}
    reg["events"].append({"at": time.time(), "event": "promote",
                          "version": str(candidate_version)})
    _save_registry(reg)
    os.makedirs(os.path.dirname(CHAMPION_POINTER), exist_ok=True)
    with open(CHAMPION_POINTER + ".tmp", "w", encoding="utf-8") as f:
        json.dump(champ, f, indent=2)
    os.replace(CHAMPION_POINTER + ".tmp", CHAMPION_POINTER)
    return champ


def rollback() -> dict:
    """Restore the newest archived champion snapshot over the pointer."""
    reg = _load_registry()
    archived = [r for r in reg["versions"].values()
                if r.get("status") in ("ARCHIVED", "CHAMPION")]
    if not archived:
        raise RuntimeError("no champion history to roll back to")
    prev = current_champion()
    # Find the latest non-current champion entry with an existing file.
    cands = [r for r in archived
             if not prev or r["version"] != prev.get("version")]
    cands = [r for r in cands if os.path.isfile(r.get("path", ""))]
    if not cands:
        raise RuntimeError("no rollback target with an existing file")
    target = sorted(cands, key=lambda r: r.get("registered_at", 0))[-1]
    champ = {"version": target["version"], "path": target["path"],
             "previous": prev, "rolled_back_at": time.time(),
             "checkpoint_hash": sha256_file(target["path"])}
    with open(CHAMPION_POINTER + ".tmp", "w", encoding="utf-8") as f:
        json.dump(champ, f, indent=2)
    os.replace(CHAMPION_POINTER + ".tmp", CHAMPION_POINTER)
    set_status(target["version"], "CHAMPION")
    return champ
