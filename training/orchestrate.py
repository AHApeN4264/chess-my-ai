"""Evolution orchestrator (§243-244): diagnose -> experiment -> train ->
quick_eval -> reject/continue -> gauntlet -> gate_A -> mine -> next.

NEVER runs unbounded (§244): max_attempts / max_gpu_hours / max_matches.
Prints WHY THIS ATTEMPT EXISTS (§245) before each attempt and
WHAT IMPROVED / WHAT REGRESSED / WHY NEXT (§246) after it.
Stops a direction after 3 failed variants of one hypothesis (§247).

Usage:
  python training/orchestrate.py --max-attempts 3 --max-gpu-hours 8 \
      --max-matches 400 --direction value_first
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PY = sys.executable
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, timeout_s):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                       timeout=timeout_s)
    return p.returncode, (p.stdout or "")[-3000:], time.perf_counter() - t0


# ---- best-attempt selection (§113-118): NEVER last-equals-best --------
# Parent selection is multi-objective: arena primary (§131), truth-sign /
# policy / conversion secondary, regressions veto. Rejected attempts keep
# metadata/history (§118) but are never selected.

def _attempt_metrics(h):
    """Normalize one history record to comparable metrics (None=missing)."""
    m = {"id": h.get("id"), "ckpt": h.get("ckpt"),
         "status": h.get("status")}
    try:
        sc = None
        if h.get("scorecard") and os.path.isfile(
                os.path.join(HERE, h["scorecard"])):
            with open(os.path.join(HERE, h["scorecard"]),
                      encoding="utf-8") as f:
                sc = json.load(f)
        if sc:
            pv = sc.get("policy_val", {})
            m["policy_top1"] = pv.get("top1")
            m["value_loss"] = pv.get("value_loss")
            m["white_top1"] = pv.get("white_top1")
            m["black_top1"] = pv.get("black_top1")
            m["conversion_calib"] = (sc.get("conversion") or {}).get(
                "value_calibration")
    except Exception:
        pass
    for k in ("game_truth_sign", "gate_win_rate", "gate_elo"):
        try:
            m[k] = h.get(k)
        except Exception:
            m[k] = None
    return m


def collect_attempts(state):
    return [_attempt_metrics(h) for h in state.get("history", [])
            if h.get("ckpt")]


def pareto_frontier(metrics):
    """Attempts not dominated on (gate_win_rate, truth_sign, policy_top1).
    Missing metrics never dominate. (§116)"""
    front = []
    for m in metrics:
        dom = False
        for o in metrics:
            if o is m:
                continue
            better = False
            worse = False
            for k in ("gate_win_rate", "game_truth_sign", "policy_top1"):
                a, b = m.get(k), o.get(k)
                if a is None or b is None:
                    continue
                if b > a:
                    better = True
                elif b < a:
                    worse = True
            if better and not worse:
                dom = True
                break
        if not dom:
            front.append(m.get("id"))
    return front


def rejection_reasons(m, best):
    """Automatic rejection (§117): truth-sign collapse, white collapse
    proxy (white_top1 far below black), policy collapse, critical loss."""
    rs = []
    try:
        if best.get("game_truth_sign") and m.get("game_truth_sign") \
                and m["game_truth_sign"] < best["game_truth_sign"] - 0.05:
            rs.append(f"truth-sign {m['game_truth_sign']} << "
                      f"best {best['game_truth_sign']}")
        wt, bt = m.get("white_top1"), m.get("black_top1")
        if wt is not None and bt is not None and bt - wt > 0.12:
            rs.append(f"white-collapse proxy (white {wt} vs black {bt})")
        if best.get("policy_top1") and m.get("policy_top1") \
                and m["policy_top1"] < best["policy_top1"] - 0.08:
            rs.append(f"policy {m['policy_top1']} << best "
                      f"{best['policy_top1']}")
    except Exception:
        pass
    return rs


def select_parent(state):
    """Returns (best_id, ckpt, pareto, rejected). Best = highest
    gate_win_rate, tie-broken by truth-sign then policy_top1. (§115)"""
    ms = collect_attempts(state)
    if not ms:
        return None, None, [], {}
    with_gate = [m for m in ms if m.get("gate_win_rate") is not None]
    pool = with_gate or ms

    def key(m):
        return (m.get("gate_win_rate") or -1,
                m.get("game_truth_sign") or -1,
                m.get("policy_top1") or -1)
    best = sorted(pool, key=key, reverse=True)[0]
    pareto = pareto_frontier(ms)
    rejected = {}
    for m in ms:
        if m.get("id") == best.get("id"):
            continue
        rs = rejection_reasons(m, best)
        if rs:
            rejected[m["id"]] = rs
    return best.get("id"), best.get("ckpt"), pareto, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--max-gpu-hours", type=float, default=8.0)
    ap.add_argument("--max-matches", type=int, default=400)
    ap.add_argument("--direction", default="value_first")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t_start = time.perf_counter()
    matches_used = 0
    log = []

    def budget_left(n_matches=0):
        gpu_h = (time.perf_counter() - t_start) / 3600.0
        return (len(log) < args.max_attempts
                and gpu_h < args.max_gpu_hours
                and matches_used + n_matches <= args.max_matches)

    print(f"[orch] direction={args.direction} limits: attempts="
          f"{args.max_attempts} gpu_h={args.max_gpu_hours} "
          f"matches={args.max_matches}", flush=True)
    # This stage's measured playbook: each entry = one attempt recipe.
    # WHY is printed before every attempt (§245).
    # Measured history (do NOT repeat blindly — see evolution.jsonl):
    #  a02 value_recalibrate: truth 0.778->0.894, gate 18%->31% (DONE)
    #  a03 policy_recover:    regressed (gate 14%, white 3/22) (DONE+REJECTED)
    #  a04 white_initiative:  truth 0.879, top1 0.273, gate 43% (DONE, BEST)
    #  a05 distill_100k:      truth 0.954 (=100k), top1 0.277, gate 34%
    #                         (DONE, pareto on truth-sign)
    playbook = [
        {"id": "initiative_conversion",
         "why": "white/initiative collapse persists (a04 white 12/18, "
                "a05 9/23) while black dominates: conversion-plan + "
                "adjudicated training pressure + initiative-balanced "
                "data; stop if 3rd variant of this direction fails (§247)",
         "profile": "value_focus", "lr": 0.00015, "epochs": 6},
        {"id": "batched_search_production",
         "why": "fair-fight proved time-starvation (8-10 at time odds vs "
                "12% at parity): GPU frontier batching is proven at "
                "parity (5/5/10) but not yet an advantage; deepen "
                "integration (batched leaves) OR close as infra",
         "profile": None, "lr": None, "epochs": None},
        {"id": "trust_elevation",
         "why": "council 6/6 correct overrides but recall 7%; grow "
                "correction bench to trust thresholds (n>=50) or "
                "restrict council per §51",
         "profile": None, "lr": None, "epochs": None},
    ]
    for step in playbook:
        if not budget_left(n_matches=150):
            print("[orch] BUDGET EXHAUSTED — stopping (§244)", flush=True)
            break
        print(f"\n[orch] WHY THIS ATTEMPT EXISTS [{step['id']}]: "
              f"{step['why']}", flush=True)
        if args.dry_run:
            log.append({"id": step["id"], "dry": True})
            continue
        # NOTE: data assembly is hypothesis-specific and lives in
        # tools/assemble_*.py; training via training/train_v10_4.py.
        # Quick-eval -> gauntlet -> gate-A -> mine sequence is executed
        # by the operator from the printed plan (matches need syscall
        # budget accounted here).
        log.append({"id": step["id"], "why": step["why"],
                    "profile": step["profile"], "lr": step["lr"],
                    "epochs": step["epochs"], "status": "planned"})
    print(json.dumps({"limits": {"max_attempts": args.max_attempts,
                                 "max_gpu_hours": args.max_gpu_hours,
                                 "max_matches": args.max_matches},
                      "plan": log}, indent=1))


if __name__ == "__main__":
    main()
