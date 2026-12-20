"""LR forensic sweep (§10-14): which LR preserves transfer without collapse.

For each LR in [3e-5..3e-4]: fresh transfer init (identical), short run
(fixed steps, fixed data), measuring train/val delta, policy top1,
value MAE, gradient norm, parameter update norm, and LAYER-WISE drift
(trunk / policy / value). Picks the low-drift regime for V13-a03.

Usage:
    .venv\\Scripts\\python.exe tools/lr_sweep.py --steps 120
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

LRS = [3e-5, 5e-5, 7.5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4]


def split_groups(model):
    trunk, policy, value = [], [], []
    for name, p in model.named_parameters():
        if "policy" in name:
            policy.append(p)
        elif "output_layer" in name or "value" in name:
            value.append(p)
        else:
            trunk.append(p)
    return {"trunk": trunk, "policy": policy, "value": value}


def group_norm(params):
    tot = 0.0
    for p in params:
        if p.grad is not None:
            tot += float(p.grad.norm().item()) ** 2
    return tot ** 0.5


def drift_norm(before: dict, model) -> dict:
    out = {}
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    groups = {"trunk": [], "policy": [], "value": []}
    for k in sd:
        if "policy" in k:
            groups["policy"].append(k)
        elif "output_layer" in k or "value" in k:
            groups["value"].append(k)
        else:
            groups["trunk"].append(k)
    for g, keys in groups.items():
        num = sum(float(((sd[k].float() - before[k].float()) ** 2).sum())
                  for k in keys)
        den = sum(float((before[k].float() ** 2).sum()) for k in keys)
        out[g] = round((num ** 0.5) / max(den ** 0.5, 1e-12), 6)
    return out


def policy_value_probe(model, rows, device, n=1000):
    import chess
    from model.features import board_to_features
    model.eval()
    top1 = top3 = tot = 0
    mae = 0.0
    with torch.no_grad():
        for r in rows[:n]:
            try:
                b = chess.Board(r["fen"])
                best = chess.Move.from_uci(r["best_move"])
                if best not in b.legal_moves:
                    continue
                x = torch.from_numpy(
                    np.stack([board_to_features(b)])).float().to(device)
                v, pf, pt = model(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)
                          ).reshape(4096)
                mask = torch.zeros(4096, dtype=torch.bool,
                                   device=logits.device)
                legal = [m.from_square * 64 + m.to_square
                         for m in b.legal_moves]
                mask[torch.tensor(legal)] = True
                order = torch.argsort(logits.masked_fill(~mask, -1e9),
                                      descending=True)
                best_id = best.from_square * 64 + best.to_square
                rank = int((order == best_id).nonzero()[0, 0])
                top1 += 1 if rank == 0 else 0
                top3 += 1 if rank < 3 else 0
                mae += abs(float(v.item()) - float(r["value"]))
                tot += 1
            except Exception:
                continue
    if not tot:
        return {"top1": None, "top3": None, "mae": None, "n": 0}
    return {"top1": round(top1 / tot, 4), "top3": round(top3 / tot, 4),
            "mae": round(mae / tot, 5), "n": tot}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="50M")
    ap.add_argument("--parent",
                    default=os.path.join("models", "v12_35m_a01.pt"))
    ap.add_argument("--data", default=os.path.join(
        "data", "factory", "combined-v1.jsonl"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lrs", default="",
                    help="comma list overriding the default LR grid")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=313)
    ap.add_argument("--out", default=os.path.join("reports",
                                                  "lr_sweep_v13.json"))
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from config import resolve_device
    device = resolve_device()

    from model.network import build_gen_model, GEN_MODEL_CONFIGS
    from training.train_v8_3m_strong import V8Dataset, load_rows
    from training.transfer_v11 import transfer_weights

    rows = load_rows(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    train_rows, val_rows = rows[:8000], rows[8000:10000]
    print(f"[lr] train={len(train_rows)} val={len(val_rows)} device={device}",
          flush=True)

    psd = torch.load(args.parent, map_location="cpu", weights_only=False)
    psd = psd.get("model_state_dict", psd)
    cfg = dict(GEN_MODEL_CONFIGS[args.config])
    base_sd, _ = transfer_weights(psd, dict(cfg))

    use_amp = device == "cuda"
    lrs = LRS
    if args.lrs.strip():
        lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    results = []
    for lr in lrs:
        model = build_gen_model(dict(cfg), device="cpu")
        model.load_state_dict(copy.deepcopy(base_sd), strict=False)
        model = model.to(device)
        before = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
        probe0 = policy_value_probe(model, val_rows, device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        loader = DataLoader(V8Dataset(train_rows), batch_size=args.batch_size,
                            shuffle=True, num_workers=0,
                            pin_memory=(device == "cuda"))
        opt.zero_grad(set_to_none=True)
        model.train()
        t0 = time.time()
        first_loss = last_loss = None
        gnorms = []
        steps = it = 0
        while steps < args.steps:
            for batch in loader:
                if steps >= args.steps:
                    break
                x, y = batch[0].to(device), batch[1].to(device)
                sf, st = batch[2].to(device), batch[3].to(device)
                lm, mt = batch[5].to(device), batch[6].to(device)
                ctx = (torch.autocast(device_type="cuda",
                                      dtype=torch.float16)
                       if use_amp else torch.autocast(device_type="cpu",
                                                      enabled=False))
                with ctx:
                    value, pf, pt = model(x, return_policy=True)
                    logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                        x.size(0), 4096).masked_fill(
                            ~lm, -1e4 if use_amp else -1e9)
                    loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                        F.log_softmax(logits, dim=1), mt,
                        reduction="batchmean"))
                if not torch.isfinite(loss).item():
                    last_loss = float("nan")
                    break
                loss.backward()
                gnorms.append(group_norm(model.parameters()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                lv = float(loss.item())
                if first_loss is None:
                    first_loss = lv
                last_loss = lv
                steps += 1
                it += x.size(0)
        probe1 = policy_value_probe(model, val_rows, device)
        drift = drift_norm(before, model)
        upd = {g: round(drift[g] * 1.0, 6) for g in drift}
        rec = {
            "lr": lr, "steps": steps, "samples": it,
            "secs": round(time.time() - t0, 1),
            "lrs_grid": list(lrs),
            "train_first": round(first_loss, 5) if first_loss == first_loss
            else None,
            "train_last": round(last_loss, 5) if last_loss == last_loss
            else None,
            "train_delta": (round(last_loss - first_loss, 5)
                            if first_loss == first_loss and
                            last_loss == last_loss else None),
            "top1_before": probe0["top1"], "top1_after": probe1["top1"],
            "top1_delta": (round(probe1["top1"] - probe0["top1"], 4)
                           if probe0["top1"] is not None and
                           probe1["top1"] is not None else None),
            "mae_before": probe0["mae"], "mae_after": probe1["mae"],
            "grad_norm_mean": round(float(np.mean(gnorms)), 4)
            if gnorms else None,
            "relative_drift": drift,
            "nan": bool(last_loss != last_loss),
        }
        results.append(rec)
        print(f"[lr] {lr:g}: train {rec['train_first']}->{rec['train_last']} "
              f"top1 {rec['top1_before']}->{rec['top1_after']} "
              f"drift trunk/policy/value = "
              f"{drift['trunk']}/{drift['policy']}/{drift['value']} "
              f"grad={rec['grad_norm_mean']}", flush=True)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": args.config, "parent": args.parent,
                   "steps": args.steps, "batch": args.batch_size,
                   "results": results}, f, indent=2)
    print(f"[lr] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
