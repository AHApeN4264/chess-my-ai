"""Architecture scaler: automatic search for configs hitting a parameter
target within tolerance (±2% by default).

Strategy (master prompt §1-4): do NOT scale by hand and do NOT scale only
width. The search explores (hidden1, hidden2, policy_dim) jointly so the
input trunk, residual depth capacity and policy/value heads grow in a
balanced way. num_residual_blocks stays 3 (fast-evaluator kernel).

Usage:
    python training/architecture_scaler.py --target 50000000
    python training/architecture_scaler.py --all
    python training/architecture_scaler.py --check 20M
"""

from __future__ import annotations

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.arch_planner import count_params
from training.version_policy import PARAM_TARGETS, PARAM_TOLERANCE

FEATURE_DIM = 909

# Search grids: balanced scaling, not width-only. Extended to reach 250M
# (500M BLOCKED — no grids beyond 250M by design).
_H1_GRID = [3400, 3800, 4300, 4800, 5000, 5200, 5600, 6000, 6400, 6800,
            7200, 7600, 8000, 8300, 8600, 9000, 9500, 10000, 11000, 12000,
            13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000]
_H2_GRID = [1024, 1152, 1280, 1350, 1408, 1536, 1550, 1664, 1792, 1920,
            2048, 2100, 2304, 2560, 2816, 3072, 3300, 3584, 3840, 4096,
            4352, 4608, 4864, 5120, 5500, 6000, 6200, 6400, 6800]
_H2_GRID = [1024, 1152, 1280, 1350, 1408, 1536, 1550, 1664, 1792, 1920,
            2048, 2100, 2304, 2560, 2816, 3072, 3300, 3584, 3840, 4096,
            4352, 4608, 4864, 5120, 5500, 6000]
_PD_GRID = [64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 896,
            1024]


def estimate_flops(cfg: dict) -> int:
    try:
        from model.network import model_forward_flops
        return int(model_forward_flops(cfg))
    except Exception:
        f, h1, h2, pd = (cfg.get("feature_dim", FEATURE_DIM),
                         cfg["hidden1"], cfg["hidden2"], cfg["policy_dim"])
        macs = f * h1 + h1 * h2 + 3 * h2 * h2 + h2 + h2 * pd + 2 * pd * 64
        return 2 * macs


def estimate_vram_mb(params: int, hidden2: int, batch: int = 64) -> float:
    # FP32 weights + rough activation buffer (hidden1+hidden2 per sample).
    weights = params * 4 / (1 << 20)
    acts = batch * (hidden2 * 4 * 4) / (1 << 20)
    return round(weights + acts, 1)


def quality_per_param_proxy(cfg: dict, params: int) -> dict:
    # Structural proxy (§4): policy share + residual share. Real
    # val/policy/value deltas come from training benchmarks, not here.
    h1, h2, pd = cfg["hidden1"], cfg["hidden2"], cfg["policy_dim"]
    policy_params = h2 * pd + pd + 2 * (pd * 64 + 64)
    resid_params = 3 * (h2 * h2 + h2)
    return {
        "policy_share_pct": round(100.0 * policy_params / params, 2),
        "residual_share_pct": round(100.0 * resid_params / params, 2),
        "note": "structural proxy; real quality/M-param from val benchmarks",
    }


def scale_to_target(target: int, tolerance: float = PARAM_TOLERANCE,
                    feature_dim: int = FEATURE_DIM,
                    num_residual_blocks: int = 3) -> dict:
    best = None
    cands = 0
    for h1 in _H1_GRID:
        for h2 in _H2_GRID:
            # Prune: input trunk dominates; skip absurd aspect ratios early.
            if h1 < 2 * h2 or h1 > 6 * h2:
                continue
            for pd in _PD_GRID:
                cands += 1
                p = count_params(feature_dim, h1, h2, pd,
                                 num_residual_blocks)
                rel = p / target - 1.0
                if abs(rel) <= tolerance:
                    # Balance score: prefer configs where residual capacity
                    # is significant and policy is not starved (<1%) nor
                    # bloated (>12%). Lower score = better.
                    policy_share = (h2 * pd) / max(1, p)
                    resid_share = (3 * h2 * h2) / max(1, p)
                    score = abs(rel) * 10.0
                    if not (0.01 <= policy_share <= 0.12):
                        score += 1.0
                    if resid_share < 0.15:
                        score += 0.5
                    # Prefer rounder, smaller dims on ties (cheaper matmuls).
                    score += (h1 + h2 + pd) / 1e8
                    if best is None or score < best["_score"]:
                        cfg = {"feature_dim": feature_dim, "hidden1": h1,
                               "hidden2": h2, "policy_dim": pd,
                               "value_dim": 1,
                               "num_residual_blocks": num_residual_blocks,
                               "num_heads": 0, "family": "gen-v10"}
                        flops = estimate_flops(cfg)
                        best = {"config": cfg, "actual_params": p,
                                "target": target,
                                "diff_pct": round(rel * 100, 3),
                                "hidden_dims": [h1, h2],
                                "policy_dim": pd,
                                "num_residual_blocks": num_residual_blocks,
                                "estimated_flops_forward": flops,
                                "estimated_vram_mb_bs64": estimate_vram_mb(
                                    p, h2),
                                "estimated_inference_cost": {
                                    "flops_forward": flops,
                                    "note": "ESTIMATED, not measured",
                                },
                                "quality_proxy": quality_per_param_proxy(
                                    cfg, p),
                                "_score": score}
    if best is None:
        raise RuntimeError(
            f"no config within ±{tolerance * 100:.1f}% of {target:,} "
            f"(searched {cands} candidates)")
    best = dict(best)
    best.pop("_score", None)
    best["candidates_searched"] = cands
    return best


def scale_generation(major: int,
                     tolerance: float = PARAM_TOLERANCE) -> dict:
    from training.version_policy import MAJOR_PARAM_CLASS
    from model.network import GEN_MODEL_CONFIGS
    pclass = MAJOR_PARAM_CLASS[int(major)]
    target = PARAM_TARGETS[pclass]
    found = scale_to_target(target, tolerance)
    # Compare against the curated config (if present).
    curated = GEN_MODEL_CONFIGS.get(pclass)
    if curated:
        actual = count_params(curated["feature_dim"], curated["hidden1"],
                              curated["hidden2"], curated["policy_dim"],
                              curated.get("num_residual_blocks", 3))
        found["curated_config"] = dict(curated)
        found["curated_actual"] = actual
        found["curated_diff_pct"] = round(actual / target * 100 - 100, 3)
    found["generation"] = f"V{major}"
    found["param_class"] = pclass
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--tolerance", type=float, default=PARAM_TOLERANCE)
    ap.add_argument("--all", action="store_true",
                    help="scale V11..V15 (20/35/50/75/100M)")
    ap.add_argument("--check", default=None, help="param class, e.g. 20M")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rep: dict = {}
    if args.all:
        for major in (11, 12, 13, 14, 15):
            r = scale_generation(major, args.tolerance)
            rep[f"V{major}"] = r
            print(f"V{major} ({r['param_class']}): "
                  f"h1={r['config']['hidden1']} h2={r['config']['hidden2']} "
                  f"pd={r['config']['policy_dim']} "
                  f"params={r['actual_params']:,} diff={r['diff_pct']:+.3f}% "
                  f"FLOPs={r['estimated_flops_forward']:,} "
                  f"VRAM={r['estimated_vram_mb_bs64']}MB")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
        return 0
    if args.check:
        target = PARAM_TARGETS[args.check]
        r = scale_to_target(target, args.tolerance)
        print(json.dumps(r, indent=2))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({args.check: r}, f, indent=2)
        return 0
    if args.target:
        r = scale_to_target(args.target, args.tolerance)
        print(json.dumps(r, indent=2))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
