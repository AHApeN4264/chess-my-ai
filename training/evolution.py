"""Evolution orchestrator: DIAGNOSE -> MINE -> REANALYSE -> TRAIN -> ARENA -> GATE.

State lives in data/evolution/state.json (backend-owned), so a crash/reboot
resumes with --resume instead of losing days of training. The UI reads the
same file — never a JS timer.

Pipeline per target version (e.g. champion=10.3, target=10.4):
    audit -> diagnose -> mine hard -> teacher reanalysis -> dataset update ->
    train/fine-tune (resumable, graceful Ctrl+C) -> offline validation ->
    arena A -> B -> C -> FINAL -> atomic promotion -> registry -> next version.

Only a FINAL PASS (>=70% raw wins, version_policy) promotes. Anything else
loops on the SAME version with a new attempt number.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODELS_DIR, DATA_DIR, REPORTS_DIR
from training.version_policy import (
    STAGES, PROMOTION_WIN_RATE_THRESHOLD, required_baseline, parse_version,
    next_version, param_class_for, check_param_budget,
)

STATE_PATH = os.path.join(DATA_DIR, "evolution", "state.json")
LOG_PATH = os.path.join(DATA_DIR, "evolution", "evolution.jsonl")


def _now() -> float:
    return time.time()


def load_state() -> dict:
    if os.path.isfile(STATE_PATH):
        try:
            with open(STATE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_state(state: dict) -> dict:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": _now(), **state},
                               ensure_ascii=False) + "\n")
    except Exception:
        pass
    return state


def init_state(champion: str, champion_path: str = "",
               target: str | None = None) -> dict:
    parse_version(champion)
    tgt = target or next_version(champion)
    try:
        baseline = required_baseline(tgt)
    except Exception:
        baseline = champion
    state = {"champion": champion, "champion_path": champion_path,
             "target": tgt, "required_baseline": baseline,
             "threshold": PROMOTION_WIN_RATE_THRESHOLD,
             "stages": dict(STAGES),
             "attempt": 0, "status": "DIAGNOSE",
             "gate_stage": "A", "history": [], "updated_at": _now()}
    return save_state(state)


def bump_attempt(state: dict, status: str, detail: dict | None = None) -> dict:
    state["attempt"] = int(state.get("attempt", 0)) + 1
    state["status"] = status
    state["updated_at"] = _now()
    if detail:
        hist = state.setdefault("history", [])
        hist.append({"attempt": state["attempt"], "status": status,
                     "at": _now(), **detail})
    return save_state(state)


def record_gate(state: dict, stage: str, report_path: str,
                verdict: dict) -> dict:
    state["gate_stage"] = stage
    state["last_gate"] = {"stage": stage, "report": report_path,
                          "verdict": verdict, "at": _now()}
    state["updated_at"] = _now()
    if verdict.get("promote") and str(stage).upper() == "FINAL":
        state["status"] = "PROMOTED"
        prev = state.get("champion")
        state["champion"] = state.get("target")
        try:
            state["target"] = next_version(state["champion"])
            state["required_baseline"] = required_baseline(state["target"])
        except Exception:
            pass
        state.setdefault("history", []).append(
            {"event": "promoted", "from": prev, "to": state["champion"],
             "at": _now()})
    else:
        state["status"] = "TRAINING"
    return save_state(state)


def plan_experiment(state: dict) -> dict:
    """Plateau guard: never repeat a proven-bad config; suggest the next axis.

    Compares attempt history loss deltas and proposes which axis to vary
    (lr / dataset / teacher / hard-ratio / arch) instead of blindly adding
    epochs. Consults the experiment registry (failed fingerprints are
    vetoed) and shifts the training curriculum toward the last gate FAIL
    reasons (failure-driven training).
    """
    hist = state.get("history", [])
    plan: dict = {"action": "train_baseline", "reason": "first attempts"}
    if len(hist) >= 2:
        vals = [h.get("val_loss") for h in hist
                if h.get("val_loss") is not None]
        if len(vals) >= 3 and abs(vals[-1] - vals[-2]) < 1e-4 \
                and abs(vals[-2] - vals[-3]) < 1e-4:
            plan = {"action": "vary_teacher_or_data",
                    "reason": "validation plateau over 3 attempts: do NOT "
                              "add epochs; change teacher quality / hard "
                              "ratio / LR",
                    "tried": len(vals)}
        else:
            plan = {"action": "continue_training",
                    "reason": "still improving or insufficient evidence"}
    # failure-driven curriculum: last gate FAIL reasons shift the mix
    try:
        from training.curriculum import DEFAULT_MIX, adjust_on_fail
        last = state.get("last_gate") or {}
        verdict = last.get("verdict") or {}
        reasons = verdict.get("reasons") or []
        if reasons and not verdict.get("promote"):
            plan["curriculum"] = adjust_on_fail(DEFAULT_MIX, reasons)
            plan["fail_reasons"] = reasons
    except Exception as exc:
        plan["curriculum_error"] = str(exc)
    # experiment registry veto: do not repeat a known-failed config
    try:
        from training.experiments import known_failed
        cfg = {"target": state.get("target"),
               "action": plan.get("action"),
               "curriculum": plan.get("curriculum")}
        bad = known_failed(cfg)
        if bad:
            plan["vetoed_repeat"] = bad.get("name")
            plan["action"] = "vary_teacher_or_data"
            plan["reason"] = (f"config already failed as "
                              f"{bad.get('name')}; varying axis instead")
    except Exception as exc:
        plan["experiments_error"] = str(exc)
    return plan


def status_view() -> dict:
    """Backend-owned Evolution status for the UI (survives browser reload)."""
    state = load_state()
    try:
        from training.model_registry import current_champion
        champ = current_champion()
    except Exception:
        champ = None
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        vram = (round(torch.cuda.get_device_properties(0).total_memory
                      / (1 << 30), 1) if cuda else 0.0)
    except Exception:
        cuda, vram = False, 0.0
    last = state.get("last_gate", {})
    verdict = last.get("verdict", {})
    return {
        "champion": state.get("champion"),
        "target": state.get("target"),
        "attempt": state.get("attempt", 0),
        "status": state.get("status", "IDLE"),
        "threshold": state.get("threshold", PROMOTION_WIN_RATE_THRESHOLD),
        "gate_stage": state.get("gate_stage", "A"),
        "wins": verdict.get("wins"), "draws": verdict.get("draws"),
        "losses": verdict.get("losses"),
        "win_rate": verdict.get("win_rate"),
        "draw_rate": verdict.get("draw_rate"),
        "games_completed": verdict.get("valid"),
        "gate_verdict": verdict.get("verdict"),
        "champion_pointer": champ,
        "gpu": {"cuda": cuda, "vram_gb": vram},
        "updated_at": state.get("updated_at"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", nargs="?", const="", default=None,
                    help="init state with champion version, e.g. --init 10.3")
    ap.add_argument("--champion-path", default="")
    ap.add_argument("--target", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="print resumed state and exit 0")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--attempt", action="store_true",
                    help="start next attempt (DIAGNOSE->TRAINING)")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)
    if args.status or args.resume:
        print(json.dumps(status_view(), indent=2))
        return 0
    if args.init is not None:
        champ = args.init or "10.3"
        st = init_state(champ, args.champion_path, args.target)
        print(json.dumps(st, indent=2))
        return 0
    if args.attempt:
        st = load_state()
        if not st:
            print("no evolution state; run --init first")
            return 2
        plan = plan_experiment(st)
        st = bump_attempt(st, "TRAINING", {"note": args.note, "plan": plan})
        print(json.dumps({"state": st, "plan": plan}, indent=2))
        return 0
    print(json.dumps(status_view(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
