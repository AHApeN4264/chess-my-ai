"""True training-throughput autotune (§45-46): forward+backward+optimizer
+loader samples/sec per batch size on the real 100M arch. NOT forward-only.

    .venv\\Scripts\\python.exe tools/bench_train.py \\
        --batches 512 768 1024 1280 1536 --steps 25 --out reports/train_autotune_100m.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", type=int,
                    default=[512, 768, 1024, 1280, 1536])
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--parent", default=os.path.join(
        "models", "v15_100m_a01.pt"))
    ap.add_argument("--data", default=os.path.join(
        "data", "factory", "combined-v13.jsonl"))
    ap.add_argument("--out", default=os.path.join(
        "reports", "train_autotune_100m.json"))
    ap.add_argument("--opt", default="adamw",
                    choices=["adamw", "foreach", "fused"])
    args = ap.parse_args(argv)

    from model.network import build_gen_model
    from training.train_v8_3m_strong import V8Dataset, load_rows

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_rows(args.data)[:20000]
    ds = V8Dataset(rows)
    cp = torch.load(args.parent, map_location="cpu", weights_only=False)
    cfg = dict(cp["model_config"])
    rep = {"device": device, "rows": len(rows), "steps": args.steps,
           "opt": args.opt, "sizes": {}}
    for bs in args.batches:
        try:
            model = build_gen_model(cfg, device="cpu")
            model.load_state_dict(cp["model_state_dict"], strict=False)
            model = model.to(device).train()
            if args.opt == "foreach":
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5,
                                        foreach=True)
            elif args.opt == "fused":
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5,
                                        fused=True)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
            dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4,
                            pin_memory=(device == "cuda" and torch.cuda.is_available()),
                            persistent_workers=True, prefetch_factor=2)
            it = iter(dl)
            # warmup
            for _ in range(args.warmup):
                try:
                    b = next(it)
                except StopIteration:
                    it = iter(dl)
                    b = next(it)
                x = b[0].to(device, non_blocking=True)
                y = b[1].to(device, non_blocking=True)
                lm = b[5].to(device, non_blocking=True)
                mt = b[6].to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    v, pf, pt = model(x, return_policy=True)
                    logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                        x.size(0), 4096).masked_fill(~lm, -1e4)
                    loss = (F.smooth_l1_loss(v, y) + 0.75 * F.kl_div(
                        F.log_softmax(logits, dim=1), mt,
                        reduction="batchmean"))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            n = 0
            oom = False
            for _ in range(args.steps):
                try:
                    b = next(it)
                except StopIteration:
                    it = iter(dl)
                    b = next(it)
                x = b[0].to(device, non_blocking=True)
                y = b[1].to(device, non_blocking=True)
                lm = b[5].to(device, non_blocking=True)
                mt = b[6].to(device, non_blocking=True)
                try:
                    with torch.autocast(device_type="cuda",
                                        dtype=torch.float16):
                        v, pf, pt = model(x, return_policy=True)
                        logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                            x.size(0), 4096).masked_fill(~lm, -1e4)
                        loss = (F.smooth_l1_loss(v, y) + 0.75 * F.kl_div(
                            F.log_softmax(logits, dim=1), mt,
                            reduction="batchmean"))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    n += x.size(0)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        oom = True
                        break
                    raise
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated() / 2**30
                    if device == "cuda" else 0.0)
            rep["sizes"][bs] = {"samples_per_sec": round(n / max(dt, 1e-9), 1),
                                "ms_per_step": round(dt / max(1, args.steps)
                                                     * 1000, 1),
                                "vram_gb": round(vram, 2), "oom": oom}
            print(f"[autotune] bs={bs}: {n / max(dt, 1e-9):.0f} samp/s "
                  f"{dt / max(1, args.steps) * 1000:.0f}ms/step "
                  f"vram={vram:.2f}GB oom={oom}", flush=True)
            del model, opt
            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        except Exception as exc:
            rep["sizes"][bs] = {"error": str(exc)}
            print(f"[autotune] bs={bs} ERROR {exc}", flush=True)
    best = max((k for k in rep["sizes"] if not rep["sizes"][k].get("oom")
                and rep["sizes"][k].get("samples_per_sec")),
               key=lambda k: rep["sizes"][k]["samples_per_sec"],
               default=None)
    rep["best"] = best
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[autotune] best={best} -> {args.out}")
    return 0


if __name__ == "__main__":
    try:
        from telemetry import start_session, report_stage
        start_session("tools/bench_train.py")
        report_stage("training_started", "training", component="tools/bench_train.py")
    except Exception:
        pass
    raise SystemExit(main())
