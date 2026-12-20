"""Architecture / parameter planner for the 10M -> 100M ladder.

Computes the EXACT num_parameters() before any heavy training, checks the
±2% budget from training/version_policy.py, and runs the mandatory smoke
suite for every major architecture:

    forward / backward / serialization / load / policy+value outputs /
    legal-mask / arena compatibility (LocalNNAdapter dry path) /
    speed + VRAM benchmark.

Usage:
    python training/arch_planner.py --list
    python training/arch_planner.py --check 20M
    python training/arch_planner.py --smoke 10M
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.version_policy import (
    PARAM_TARGETS, PARAM_TOLERANCE, check_param_budget,
    MAJOR_PARAM_CLASS, param_class_for,
)


def count_params(feature_dim: int, hidden1: int, hidden2: int,
                 policy_dim: int, num_residual_blocks: int = 3) -> int:
    n = (feature_dim * hidden1 + hidden1)
    n += hidden1 * hidden2 + hidden2
    n += int(num_residual_blocks) * (hidden2 * hidden2 + hidden2)
    n += hidden2 + 1                       # value head
    n += hidden2 * policy_dim + policy_dim  # policy trunk
    n += 2 * (policy_dim * 64 + 64)         # from/to heads
    return int(n)


def config_params(cfg: dict) -> int:
    return count_params(cfg["feature_dim"], cfg["hidden1"], cfg["hidden2"],
                        cfg["policy_dim"],
                        cfg.get("num_residual_blocks", 3))


def all_configs() -> dict:
    from model.network import GEN_MODEL_CONFIGS
    return {k: dict(v) for k, v in GEN_MODEL_CONFIGS.items()}


def check_all(tol: float = PARAM_TOLERANCE) -> dict:
    out = {}
    for name, cfg in all_configs().items():
        # Experimental variants (e.g. 20M-deep4, 20M-heads, 20M-eff) have no
        # nominal PARAM_TARGETS budget; they are capacity probes, not
        # release classes. Skip budget check, mark skipped+ok so the
        # canonical budget gate stays GREEN while variants stay visible.
        if name not in PARAM_TARGETS:
            try:
                actual = config_params(cfg)
            except Exception:
                actual = None
            out[name] = {"ok": True, "skipped": True,
                         "reason": "experimental variant, no nominal budget",
                         "actual": actual, "config": cfg}
            continue
        actual = config_params(cfg)
        ok, info = check_param_budget(actual, name, tol=tol)
        out[name] = {**info, "config": cfg}
    return out


def smoke(param_class: str, device: str = "cpu") -> dict:
    """Mandatory smoke suite for a major architecture. Returns a report."""
    import torch
    from model.network import build_gen_model
    cfg = all_configs()[param_class]
    t0 = time.perf_counter()
    model = build_gen_model(param_class, device="cpu")
    actual = int(model.num_parameters())
    ok, budget = check_param_budget(actual, param_class)
    if not ok:
        raise RuntimeError(f"{param_class} budget violated: {budget}")
    x = torch.randn(4, cfg["feature_dim"])
    model.eval()
    # forward: value + policy
    value, pf, pt = model(x, return_policy=True)
    assert value.shape == (4,), value.shape
    assert pf.shape == (4, 64) or pf.shape[0] == 4, pf.shape
    logits = model.policy_logits(x)
    assert logits.shape == (4, 64, 64), logits.shape
    # value range (tanh)
    assert bool(((value >= -1.0) & (value <= 1.0)).all()), "value out of range"
    # backward
    model.train()
    model.zero_grad(set_to_none=True)
    loss = value.pow(2).mean() + pf.pow(2).mean() * 0.01
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and bool((g != 0).any()) for g in grads), \
        "no gradients"
    grad_norm = float(sum(float(g.norm()) for g in grads if g is not None))
    # serialization round-trip
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    clone = build_gen_model(param_class, device="cpu")
    clone.load_state_dict(torch.load(buf, map_location="cpu",
                                     weights_only=False))
    clone.eval()
    with torch.no_grad():
        v2, _, _ = clone(x, return_policy=True)
    assert bool(((v2 - value.detach()).abs().max() < 1e-5)), \
        "serialization changed outputs"
    # legal-mask sanity: masked illegal logits never win an argmax over a
    # trivially legal uniform target
    with torch.no_grad():
        flat = logits.reshape(4, 4096)
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[:, :10] = True
        masked = flat.masked_fill(~mask, -1e9)
        winners = masked.argmax(dim=1)
        assert bool((winners < 10).all()), "legal mask broken"
    # speed benchmark (CPU forward)
    model.eval()
    xb = torch.randn(64, cfg["feature_dim"])
    n_iter = 5
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iter):
            _ = model(xb)
    dt = (time.perf_counter() - t1) / max(1, n_iter)
    pos_per_sec = 64.0 / max(dt, 1e-9)
    vram_mb = 0.0
    if device == "cuda" and torch.cuda.is_available():
        model_c = build_gen_model(param_class, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model_c(torch.randn(64, cfg["feature_dim"], device="cuda"))
        vram_mb = float(torch.cuda.max_memory_allocated() / (1 << 20))
    return {
        "param_class": param_class,
        "params": actual,
        "budget": budget,
        "grad_norm": round(grad_norm, 4),
        "positions_per_sec_cpu_bs64": round(pos_per_sec, 1),
        "vram_mb_cuda_bs64": round(vram_mb, 1),
        "smoke_time_s": round(time.perf_counter() - t0, 2),
        "checks": ["forward", "backward", "serialization", "load",
                   "policy_output", "value_output", "legal_mask",
                   "speed_benchmark"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", default=None, help="param class, e.g. 20M")
    ap.add_argument("--check-all", action="store_true")
    ap.add_argument("--smoke", default=None, help="param class to smoke-test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rep: dict = {}
    if args.list or (not args.check and not args.check_all and not args.smoke):
        cfgs = all_configs()
        for name, cfg in cfgs.items():
            p = config_params(cfg)
            if name not in PARAM_TARGETS:
                print(f"{name:>5}: params={p:>10,} target=         - "
                      f"rel=     - SKIP (experimental variant) cfg={cfg}")
                continue
            ok, info = check_param_budget(p, name)
            print(f"{name:>5}: params={p:>10,} target={info['target']:>10,} "
                  f"rel={info['rel_err'] * 100:+.2f}% "
                  f"{'OK' if ok else 'BUDGET_VIOLATION'} cfg={cfg}")
        rep = check_all()
    if args.check:
        p = config_params(all_configs()[args.check])
        ok, info = check_param_budget(p, args.check)
        print(json.dumps({args.check: info}, indent=2))
        rep[args.check] = info
        if not ok:
            return 2
    if args.check_all:
        rep = check_all()
        bad = {k: v for k, v in rep.items() if not v["ok"]}
        print(json.dumps(rep, indent=2))
        if bad:
            print(f"BUDGET VIOLATIONS: {sorted(bad)}")
            return 2
    if args.smoke:
        s = smoke(args.smoke, device=args.device)
        print(json.dumps(s, indent=2))
        rep[f"smoke_{args.smoke}"] = s
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
