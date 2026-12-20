"""V11 architecture candidates experiment (§4): efficiency comparison.

A: wider V10 (20M config, minimal-change baseline).
B: deeper trunk (20M-deep4, 4 residual blocks, new deep4 kernel).
C: heads variant (bigger policy + value tower + experimental heads).
D: rebalanced widths (standard keys, residual-heavy).

Measured (no training, honest): exact params, nominal check ±2%,
analytic forward FLOPs (ESTIMATED), CPU eval/s (numba where supported),
GPU eval/s batch 1/64/256 + VRAM.
Quality-per-param REQUIRES training and is NOT claimed here.
Writes reports/arch_candidates.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model.network import build_gen_model, GEN_MODEL_CONFIGS, model_forward_flops

CANDS = {
    "A_20M": "20M",
    "B_20M_deep4": "20M-deep4",
    "C_20M_heads": "20M-heads",
    "D_20M_eff": "20M-eff",
}


def bench_cpu(model, n=300):
    from engine.fast_evaluate import FastNNUEEvaluator
    import chess
    ev = FastNNUEEvaluator(model, device="cpu")
    boards = []
    b = chess.Board()
    for m in list(b.legal_moves)[:20]:
        c = b.copy(stack=False)
        c.push(m)
        boards.append(c)
    # warmup
    for bb in boards[:4]:
        ev.evaluate(bb)
    t0 = time.perf_counter()
    it = 0
    while time.perf_counter() - t0 < 3.0:
        for bb in boards:
            ev.evaluate(bb)
            it += 1
    dt = time.perf_counter() - t0
    return {"eval_s": round(it / dt, 1), "kind": ev.kind}


def bench_gpu(model, cfg):
    model = model.to("cuda").eval()
    x = torch.randn(256, 909, device="cuda")
    torch.cuda.synchronize()
    # warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
    torch.cuda.synchronize()
    out = {}
    with torch.no_grad():
        for bs in (1, 64, 256):
            xb = torch.randn(bs, 909, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            it = 0
            while time.perf_counter() - t0 < 2.0:
                _ = model(xb)
                it += 1
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            out[f"bs{bs}"] = {"pos_s": round(it * bs / dt, 1),
                              "ms": round(dt / it * 1000, 2)}
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(torch.randn(256, 909, device="cuda"))
    out["vram_peak_mb"] = round(
        torch.cuda.max_memory_allocated() / 1e6, 1)
    return out


def main():
    rep = {"candidates": {}}
    for name, cfg_name in CANDS.items():
        cfg = dict(GEN_MODEL_CONFIGS[cfg_name])
        model = build_gen_model(cfg_name, device="cpu")
        n = model.num_parameters()
        nominal = 20_000_000
        entry = {
            "config": cfg_name,
            "params": n,
            "nominal_ok": bool(0.98 * nominal <= n <= 1.02 * nominal),
            "rel_err": round(n / nominal - 1.0, 4),
            "flops_forward_est": model_forward_flops(cfg),
            "family": cfg.get("family"),
            "arch": ("gen-v11-a" if cfg.get("family") == "gen-v11-a"
                     else "gen-v10"),
        }
        try:
            entry["cpu"] = bench_cpu(model)
        except Exception as e:
            entry["cpu"] = {"error": str(e)[:200]}
        try:
            entry["gpu"] = bench_gpu(model, cfg)
        except Exception as e:
            entry["gpu"] = {"error": str(e)[:200]}
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        rep["candidates"][name] = entry
        print(name, n, entry["nominal_ok"],
              entry.get("cpu"), entry.get("gpu", {}).get("bs64"))
    with open("reports/arch_candidates.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("wrote reports/arch_candidates.json")


if __name__ == "__main__":
    main()
