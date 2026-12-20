"""Init arms A/B/C (§15-17): CONTINUE vs FRESH TRANSFER vs PARTIAL REINIT.

Same data subset, same LR (LR-sweep winner), same steps. Selection by
holdout + policy/value probe — never by train loss.

Usage:
    .venv\\Scripts\\python.exe tools/init_arms.py --steps 120 --lr 5e-5
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def fresh_transfer(cfg, parent_sd):
    from model.network import build_gen_model
    from training.transfer_v11 import transfer_weights
    m = build_gen_model(dict(cfg), device="cpu")
    new_sd, _ = transfer_weights(parent_sd, dict(cfg))
    m.load_state_dict(new_sd, strict=False)
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="50M")
    ap.add_argument("--continue-from", default="models/v13_50m_a02.pt")
    ap.add_argument("--parent", default="models/v12_35m_a01.pt")
    ap.add_argument("--data", default="data/factory/combined-v1.jsonl")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=414)
    ap.add_argument("--diff-lr", action="store_true",
                    help="extra arm D: trunk LR x0.5, value x0.75 (§14)")
    ap.add_argument("--out", default="reports/init_arms_v13.json")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from config import resolve_device
    device = resolve_device()
    from model.network import build_gen_model, GEN_MODEL_CONFIGS
    from training.train_v8_3m_strong import V8Dataset, load_rows
    from tools.lr_sweep import policy_value_probe, drift_norm

    cfg = dict(GEN_MODEL_CONFIGS[args.config])
    rows = load_rows(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    train_rows, val_rows = rows[:8000], rows[8000:10000]

    cpt = torch.load(args.continue_from, map_location="cpu",
                     weights_only=False)
    cpt_sd = cpt.get("model_state_dict", cpt)
    psd = torch.load(args.parent, map_location="cpu", weights_only=False)
    psd = psd.get("model_state_dict", psd)

    use_amp = device == "cuda"

    def run_short(model, tag, diff_lr=False):
        before = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
        p0 = policy_value_probe(model, val_rows, device)
        if diff_lr:
            from tools.lr_sweep import split_groups
            g = split_groups(model)
            opt = torch.optim.AdamW(
                [{"params": g["trunk"], "lr": args.lr * 0.5},
                 {"params": g["policy"], "lr": args.lr},
                 {"params": g["value"], "lr": args.lr * 0.75}],
                weight_decay=1e-5)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                    weight_decay=1e-5)
        loader = DataLoader(V8Dataset(train_rows), batch_size=args.batch_size,
                            shuffle=True, num_workers=0,
                            pin_memory=(device == "cuda"))
        opt.zero_grad(set_to_none=True)
        model.train()
        first = last = None
        steps = 0
        for batch in loader:
            if steps >= args.steps:
                break
            x, y = batch[0].to(device), batch[1].to(device)
            lm, mt = batch[5].to(device), batch[6].to(device)
            ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
                   if use_amp else torch.autocast(device_type="cpu",
                                                  enabled=False))
            with ctx:
                value, pf, pt = model(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                    x.size(0), 4096).masked_fill(
                        ~lm, -1e4 if use_amp else -1e9)
                loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                    F.log_softmax(logits, dim=1), mt, reduction="batchmean"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            lv = float(loss.item())
            first = lv if first is None else first
            last = lv
            steps += 1
        p1 = policy_value_probe(model, val_rows, device)
        return {
            "arm": tag,
            "train_delta": round(last - first, 5),
            "top1_before": p0["top1"], "top1_after": p1["top1"],
            "top1_delta": round(p1["top1"] - p0["top1"], 4)
            if p0["top1"] is not None else None,
            "mae_before": p0["mae"], "mae_after": p1["mae"],
            "drift": drift_norm(before, model),
        }

    arms = {}
    # Arm A: CONTINUE V13-a02.
    m = build_gen_model(dict(cfg), device="cpu")
    m.load_state_dict(copy.deepcopy(cpt_sd), strict=False)
    arms["A_CONTINUE"] = run_short(m.to(device), "A_CONTINUE")
    del m
    # Arm B: FRESH TRANSFER from strongest smaller parent.
    m = fresh_transfer(cfg, copy.deepcopy(psd))
    arms["B_FRESH_TRANSFER"] = run_short(m.to(device), "B_FRESH_TRANSFER")
    del m
    # Arm C: PARTIAL REINIT (trunk from a02, heads fresh).
    m = build_gen_model(dict(cfg), device="cpu")
    m.load_state_dict(copy.deepcopy(cpt_sd), strict=False)
    import torch.nn as _nn
    for mod in (m.policy_layer, m.policy_from, m.policy_to,
                m.output_layer):
        if isinstance(mod, _nn.Linear):
            _nn.init.kaiming_uniform_(mod.weight, a=1.0)
            _nn.init.zeros_(mod.bias)
    arms["C_PARTIAL_REINIT"] = run_short(m.to(device), "C_PARTIAL_REINIT")
    del m
    if args.diff_lr:
        m = fresh_transfer(cfg, copy.deepcopy(psd))
        arms["D_DIFF_LR_TRUNK05"] = run_short(m.to(device),
                                             "D_DIFF_LR_TRUNK05",
                                             diff_lr=True)
        del m

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"lr": args.lr, "steps": args.steps, "arms": arms}, f,
                  indent=2)
    for tag, r in arms.items():
        print(f"[arms] {tag}: train_delta={r['train_delta']} "
              f"top1 {r['top1_before']}->{r['top1_after']} "
              f"(d={r['top1_delta']}) mae {r['mae_before']}->{r['mae_after']} "
              f"drift={r['drift']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
