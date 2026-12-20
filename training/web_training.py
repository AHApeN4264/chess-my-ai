"""Web training jobs (§88-96): presets, guards, parent/dataset resolution.

Pure logic (no threads, no torch) so the UI safety rules are unit
tested: no duplicate RUNNING job per generation, V14 frozen, sane
defaults per generation. The HTTP layer in gui/web_server.py and the
worker (training/train_scale.py --job-id) both build on this.
"""

from __future__ import annotations

import glob
import os
import time

# Preset -> epochs. LR/batch stay explicit (client or defaults below).
PRESETS: dict[str, dict] = {
    "QUICK": {"epochs": 1},
    "NORMAL": {"epochs": 3},
    "DEEP": {"epochs": 6},
    "MAX": {"epochs": 12},
}

# Data milestones offered as TRAIN AT targets (§91). Informational:
# the server always trains on the newest combined corpus available.
DATA_MILESTONES = [500_000, 750_000, 1_000_000, 2_000_000,
                   3_000_000, 4_000_000, 5_000_000]

# V14 is an immutable reference (§0, §99): the web UI must refuse to
# retrain it. All lessons go to V15+.
FROZEN_GENERATIONS = (14,)

VALID_GENERATIONS = (10, 11, 12, 13, 15, 16, 17)

# Major -> scale-trainer config name.
GENERATION_CONFIG = {10: "10M", 11: "20M", 12: "35M", 13: "50M",
                     15: "100M", 16: "150M", 17: "250M"}


def default_lr(major: int) -> float:
    return 1e-5 if int(major) >= 14 else 2e-5


def default_batch(major: int) -> int:
    # Measured 2026-09-17 on 100M/RTX5070 (true training fwd+bwd+opt):
    # 512:12438 768:13582 1024:18150 1280:18272 1536:16039 samp/s.
    # Optimizer foreach/fused showed no gain (optimizer not the bottleneck).
    return 1280 if int(major) >= 15 else 1024


def _models_dir(base: str) -> str:
    return os.path.join(base, "models")


def pick_parent(base: str, major: int) -> str | None:
    """CONTINUE same-generation latest, else transfer from previous gen.

    Only scans models/*.pt (promoted checkpoints), never candidates/.
    Returns path or None (fresh training without parent).
    """
    md = _models_dir(base)
    same = sorted(glob.glob(os.path.join(md, f"v{major}_*.pt")),
                  key=os.path.getmtime)
    if same:
        return same[-1]
    for prev in range(int(major) - 1, 9, -1):
        cands = sorted(glob.glob(os.path.join(md, f"v{prev}_*.pt")),
                       key=os.path.getmtime)
        # skip frozen-generation files as transfer parents? No: transfer
        # FROM V14 is fine (read-only); retraining V14 is what's banned.
        if cands:
            return cands[-1]
    return None


def pick_dataset(base: str) -> str | None:
    """Newest combined corpus (combined-v*.jsonl)."""
    cands = sorted(glob.glob(os.path.join(
        base, "data", "factory", "combined-v*.jsonl")),
        key=os.path.getmtime)
    return cands[-1] if cands else None


def progress_path(base: str, job_id: str) -> str:
    return os.path.join(_models_dir(base), "candidates",
                        f".progress_{job_id}.json")


def control_path(base: str, job_id: str) -> str:
    return os.path.join(_models_dir(base), "candidates",
                        f".control_{job_id}.json")


def validate_request(base: str, generation: int, preset: str,
                     running_generations: set,
                     epochs=None, lr=None, batch_size=None,
                     workers: int = 4, device: str | None = None) -> dict:
    """Returns {ok, error?, spec?}. Never raises on bad input."""
    try:
        major = int(generation)
    except Exception:
        return {"ok": False, "error": "generation must be an integer"}
    if major in FROZEN_GENERATIONS:
        return {"ok": False,
                "error": f"V{major} is a frozen reference and cannot be "
                         f"retrained from the web UI (all lessons go to "
                         f"V15+)"}
    if major not in VALID_GENERATIONS:
        return {"ok": False,
                "error": f"unknown generation V{major} "
                         f"(valid: {list(VALID_GENERATIONS)})"}
    if major in set(running_generations or ()):
        return {"ok": False,
                "error": f"a training job for V{major} is already "
                         f"RUNNING/PAUSED (duplicate jobs blocked)"}
    preset = str(preset or "NORMAL").upper()
    if preset not in PRESETS:
        return {"ok": False,
                "error": f"unknown preset {preset} "
                         f"(valid: {sorted(PRESETS)})"}
    try:
        epochs = int(epochs) if epochs else PRESETS[preset]["epochs"]
        epochs = max(1, min(epochs, 50))
    except Exception:
        return {"ok": False, "error": "epochs must be an integer"}
    try:
        lr = float(lr) if lr else default_lr(major)
        if not (1e-7 <= lr <= 1e-2):
            raise ValueError()
    except Exception:
        return {"ok": False, "error": "lr out of range [1e-7, 1e-2]"}
    try:
        batch_size = int(batch_size) if batch_size \
            else default_batch(major)
        batch_size = max(32, min(batch_size, 4096))
    except Exception:
        return {"ok": False, "error": "batch_size must be an integer"}
    dataset = pick_dataset(base)
    if not dataset:
        return {"ok": False, "error": "no combined corpus found "
                                      "(data/factory/combined-v*.jsonl)"}
    parent = pick_parent(base, major)
    ts = int(time.time())
    job_id = f"web-g{major}-{preset.lower()}-{ts}"
    version = f"{major}.1" if parent and f"v{major}_" in os.path.basename(
        parent) else f"{major}.0"
    out = os.path.join(_models_dir(base), "candidates",
                       f"v{major}_web_{preset.lower()}_{ts}.pt")
    spec = {
        "job_id": job_id,
        "generation": major,
        "config": GENERATION_CONFIG[major],
        "preset": preset,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "workers": max(0, int(workers or 0)),
        "device": device,
        "parent": parent,
        "dataset": dataset,
        "version": version,
        "attempt": f"web-{preset.lower()}",
        "out": out,
    }
    return {"ok": True, "spec": spec}
