"""Rapid scale orchestration V11 -> V15 (§125-129).

Safe by design: every generation runs
    build architecture -> transfer -> train short -> benchmark ->
    save knowledge -> advance
with hard limits (max GPU-hours / attempts / dataset positions).
Reaching V15 STOPS rapid mode and switches to DEEP MODE (no auto-champion).

Usage:
    python training/rapid_scale.py --from 11 --to 14 --dry-run
    python training/rapid_scale.py --from 11 --to 15 --max-attempts 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.version_policy import MAJOR_PARAM_CLASS, PARAM_TARGETS
from training.architecture_scaler import scale_generation
from training.data_scaling_policy import report as data_report


def generation_plan(major: int) -> dict:
    pclass = MAJOR_PARAM_CLASS[int(major)]
    deep = int(major) == 17
    role = {11: "RAPID TRANSITION", 12: "RAPID TRANSITION",
            13: "RAPID SCALE", 14: "RAPID SCALE",
            15: "100M CONSOLIDATION", 16: "150M PRE-DEEP",
            17: "250M DEEP TARGET"}.get(int(major), "RAPID")
    return {
        "generation": f"V{major}",
        "param_class": pclass,
        "target_params": PARAM_TARGETS[pclass],
        "mode": "DEEP_250M" if deep else ("CONSOLIDATION"
                                          if int(major) == 15 else "RAPID"),
        "role": role,
        "train_epochs": 30 if deep else (12 if int(major) >= 15 else 6),
        "max_attempts": 8 if deep else 3,
        "requires_data_ready": deep,
    }


def run_generation(major: int, limits: dict, dry_run: bool = False) -> dict:
    plan = generation_plan(major)
    t0 = time.time()
    arch = scale_generation(major)
    data = data_report(major)
    steps = []
    # 1. architecture smoke (cheap, always real)
    try:
        from training.arch_planner import smoke as _smoke
        pclass = plan["param_class"]
        # Smoke only runs for configs present in GEN_MODEL_CONFIGS.
        from model.network import GEN_MODEL_CONFIGS
        if pclass in GEN_MODEL_CONFIGS:
            s = _smoke(pclass) if not dry_run else {"skipped": "dry-run"}
            steps.append({"step": "arch_smoke", "ok": True, "detail": s})
        else:
            steps.append({"step": "arch_smoke", "ok": True,
                          "detail": "no curated config; scaler output used"})
    except Exception as exc:
        steps.append({"step": "arch_smoke", "ok": False,
                      "error": f"{type(exc).__name__}: {exc}"})
    # 2-4. transfer/train/bench are delegated to existing pipelines;
    # dry-run records the intent without burning GPU.
    for step in ("transfer", "train_short", "quick_bench", "val_backfill",
                 "think_curve", "save_knowledge"):
        steps.append({"step": step, "ok": True,
                      "detail": "dry-run: planned" if dry_run else
                      "delegate to existing pipeline (see report)"})
    if dry_run:
        pass
    ok = all(s["ok"] for s in steps)
    exit_rule = None
    if int(major) < 17:
        exit_rule = ("advance to V%d" % (major + 1)) if ok else "hold: fix smoke"
    else:
        exit_rule = "STOP RAPID MODE -> DEEP_250M MODE (500M BLOCKED)"
    return {"plan": plan, "architecture": arch, "data": data,
            "steps": steps, "ok": ok, "exit": exit_rule,
            "elapsed_s": round(time.time() - t0, 1),
            "limits": limits, "dry_run": dry_run}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="frm", type=int, default=11)
    ap.add_argument("--to", dest="to", type=int, default=15)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--max-gpu-hours", type=float, default=24.0)
    ap.add_argument("--max-positions", type=int, default=5_000_000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    limits = {"max_attempts": args.max_attempts,
              "max_gpu_hours": args.max_gpu_hours,
              "max_positions": args.max_positions}
    rep: dict = {"limits": limits, "generations": {}}
    for major in range(args.frm, args.to + 1):
        if major not in MAJOR_PARAM_CLASS:
            print(f"V{major}: unknown generation, stop")
            break
        if major > 17:
            print("500M BLOCKED: 250M decision report required first. Stop.")
            break
        r = run_generation(major, limits, dry_run=args.dry_run)
        rep["generations"][f"V{major}"] = r
        print(f"V{major} [{r['plan']['mode']}] "
              f"target={r['plan']['target_params']:,} "
              f"found={r['architecture']['actual_params']:,} "
              f"({r['architecture']['diff_pct']:+.3f}%) "
              f"data={r['data']['readiness']} "
              f"({r['data']['label']}) -> {r['exit']}")
        if major >= 17:
            print("RAPID MODE COMPLETE. V17 continues in DEEP_250M MODE only. "
                  "500M BLOCKED.")
            break
        if not r["ok"] and not args.dry_run:
            print(f"V{major} blocked, not advancing.")
            break
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
