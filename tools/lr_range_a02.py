"""LR range test + per-head gradient audit (§32-35).

- Fresh V10.3 copy per LR; 60 steps on a fixed 2048-row subset; records
  loss curve per LR.
- One-batch per-head gradient norms (value/policy/pf/pt/tact/win/mate/
  conv/mat) to see which head dominates and whether value learns.
Writes reports/lr_range_a02.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
try:
    import torch._dynamo  # noqa: F401
except ImportError:
    import types as _types
    _dyn_stub = _types.ModuleType("torch._dynamo")
    def _dyn_disable(fn=None, *a, **k):
        if fn is None:
            return lambda f: f
        return fn
    _dyn_stub.disable = _dyn_disable
    _dyn_stub.graph_break = lambda: None
    _dyn_stub.skip = lambda fn=None, *a, **k: (fn if fn is not None else (lambda f: f))
    sys.modules["torch._dynamo"] = _dyn_stub
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from config import resolve_device
from model.network import build_gen_model
from training.train_v8_3m_strong import V8Dataset, load_rows


def build_loss(out, batch, w):
    value, pf, pt = out
    (x, y, sf, st, _mid, legal_mask, move_target, tac, winp, mate, conv,
     _alt, mat) = batch
    logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(pf.size(0), 4096)
    masked = logits.masked_fill(~legal_mask, -1e4)
    loss_v = F.smooth_l1_loss(value, y)
    loss_policy = F.kl_div(F.log_softmax(masked, dim=1), move_target,
                           reduction="batchmean")
    loss_pf = F.cross_entropy(pf, sf)
    loss_pt = F.cross_entropy(pt, st)
    tact_pred = torch.sigmoid(
        (value.abs() + pf.max(1).values + pt.max(1).values) * 0.5)
    loss_t = F.smooth_l1_loss(tact_pred, tac)
    vf = value.float()
    win_logits = 4.5 * vf
    win_t = winp.float().clamp(0.0, 1.0)
    mate_t = mate.float().clamp(0.0, 1.0)
    conv_t = torch.maximum(conv.float(), win_t * 0.5).clamp(0.0, 1.0)
    loss_win = F.binary_cross_entropy_with_logits(win_logits, win_t)
    mmask = (mate_t != 0.5)
    loss_mate = (F.binary_cross_entropy_with_logits(
        win_logits[mmask], mate_t[mmask])
        if bool(mmask.any()) else torch.zeros((), device=value.device))
    loss_conv = F.binary_cross_entropy_with_logits(win_logits, conv_t)
    loss_mat = F.smooth_l1_loss(vf, mat.float().clamp(-1.0, 1.0))
    parts = {"value": loss_v, "policy": loss_policy, "pf": loss_pf,
             "pt": loss_pt, "tact": loss_t, "win": loss_win,
             "mate": loss_mate, "conv": loss_conv, "mat": loss_mat}
    total = sum(w[k] * parts[k] for k in parts)
    return total, parts, {k: float(v.item()) for k, v in parts.items()}


W_BASE = {"value": 1.0, "policy": 0.75, "pf": 0.20, "pt": 0.20,
          "tact": 0.18, "win": 0.28, "mate": 0.20, "conv": 0.22,
          "mat": 0.45}


def main():
    device = resolve_device()
    rows = load_rows("data/v10_10m_v10_4_a01.jsonl")[:2048]
    ds = V8Dataset(rows)
    base_sd = torch.load("models/v10_10m_v10_3.pt", map_location="cpu",
                         weights_only=False)
    base_sd = base_sd.get("model_state_dict", base_sd)

    # ---- gradient audit: one batch, per-head grad norms ----
    model = build_gen_model("10M", device=device)
    model.load_state_dict(base_sd, strict=False)
    model.train()
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    batch = next(iter(dl))
    batch = tuple(t.to(device) if hasattr(t, "to") else t for t in batch)
    # batch tensors need device move individually
    names = ["x", "y", "sf", "st", "mid", "lm", "mt", "tac", "winp",
             "mate", "conv", "alt", "mat"]
    bd = {k: (v.to(device) if torch.is_tensor(v) else v)
          for k, v in zip(names, batch)}
    order = [bd[k] for k in names]
    grads = {}
    for head in ["value", "policy", "pf", "pt", "tact", "win", "mate",
                 "conv", "mat"]:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=(device == "cuda")):
            out = model(order[0], return_policy=True)
            tot, tensors, parts = build_loss(out, order, W_BASE)
            g = torch.autograd.grad(tensors[head], model.parameters(),
                                    retain_graph=True, allow_unused=True)
        n = sum(float(x.norm()) for x in g if x is not None)
        grads[head] = {"grad_norm": round(n, 3), "loss": round(parts[head], 4)}
    print("HEAD GRADS:", json.dumps(grads, indent=1))

    # ---- LR range: 60 steps each ----
    lrs = [3e-5, 1e-4, 3e-4, 1e-3]
    curves = {}
    for lr in lrs:
        torch.manual_seed(1044)
        m = build_gen_model("10M", device=device)
        m.load_state_dict(base_sd, strict=False)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-5)
        dli = DataLoader(ds, batch_size=256, shuffle=True, num_workers=0,
                         generator=torch.Generator().manual_seed(1044))
        it = iter(dli)
        losses = []
        t0 = time.perf_counter()
        for step in range(60):
            try:
                b = next(it)
            except StopIteration:
                it = iter(dli)
                b = next(it)
            bo = tuple(t.to(device) if torch.is_tensor(t) else t for t in b)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=(device == "cuda")):
                tot, _, _ = build_loss(m(bo[0], return_policy=True), bo,
                                       W_BASE)
            opt.zero_grad(set_to_none=True)
            tot.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(round(float(tot.item()), 4))
        curves[str(lr)] = {"loss0": losses[0], "loss60": losses[-1],
                           "drop": round(losses[0] - losses[-1], 4),
                           "sec": round(time.perf_counter() - t0, 1)}
        print(f"LR {lr}: {losses[0]:.4f} -> {losses[-1]:.4f} "
              f"(drop {losses[0]-losses[-1]:.4f})", flush=True)
        del m
        torch.cuda.empty_cache() if device == "cuda" else None

    rep = {"heads": grads, "lr_curves": curves, "device": device}
    with open("reports/lr_range_a02.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("wrote reports/lr_range_a02.json")


if __name__ == "__main__":
    main()
