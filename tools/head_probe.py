"""Frozen-trunk policy-head probe (§18): same a04 trunk, fresh heads.

head256: policy 1024->256->64/64 (A-shape capacity reference).
head512: policy 1024->512->64/64 (C-shape candidate).
Same data (fixed 8k subset), same steps/seed/optimizer. Metric: KL to
teacher targets + top1 on a fixed 2k holdout. If 512 does not win
clearly, the bigger policy head is REJECTED (no blind capacity).
Writes reports/head_probe.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from config import resolve_device
from model.network import build_gen_model
from training.train_v8_3m_strong import V8Dataset, load_rows


class HeadProbe(nn.Module):
    def __init__(self, trunk, policy_dim):
        super().__init__()
        self.trunk = trunk  # frozen a04 encode (no grad)
        for p in self.trunk.parameters():
            p.requires_grad = False
        self.policy_layer = nn.Linear(1024, policy_dim)
        self.policy_from = nn.Linear(policy_dim, 64)
        self.policy_to = nn.Linear(policy_dim, 64)
        nn.init.kaiming_uniform_(self.policy_layer.weight, a=1.0)
        nn.init.zeros_(self.policy_layer.bias)
        nn.init.kaiming_uniform_(self.policy_from.weight, a=1.0)
        nn.init.zeros_(self.policy_from.bias)
        nn.init.kaiming_uniform_(self.policy_to.weight, a=1.0)
        nn.init.zeros_(self.policy_to.bias)

    def forward(self, x):
        with torch.no_grad():
            h = self.trunk(x)
        p = torch.clamp(self.policy_layer(h), 0.0, 1.0)
        return self.policy_from(p), self.policy_to(p)


class FrozenTrunk(nn.Module):
    """a04 encode() only, frozen."""

    def __init__(self, src):
        super().__init__()
        self.input_layer = src.input_layer
        self.hidden_layer = src.hidden_layer
        self.residual_layer = src.residual_layer
        self.residual_layer2 = src.residual_layer2
        self.residual_layer3 = src.residual_layer3

    def forward(self, x):
        act = torch.clamp
        h = act(self.input_layer(x), 0.0, 1.0)
        h = act(self.hidden_layer(h), 0.0, 1.0)
        h = act(h + act(self.residual_layer(h), 0.0, 1.0), 0.0, 1.0)
        h = act(h + act(self.residual_layer2(h), 0.0, 1.0), 0.0, 1.0)
        h = act(h + act(self.residual_layer3(h), 0.0, 1.0), 0.0, 1.0)
        return h


def run_arm(policy_dim, train_ds, hold_ds, device, steps=300, seed=7):
    torch.manual_seed(seed)
    cp = torch.load("models/v10_10m_v10_4_a04.pt", map_location="cpu",
                    weights_only=False)
    src = build_gen_model("10M", device="cpu")
    src.load_state_dict(cp.get("model_state_dict", cp), strict=False)
    probe = HeadProbe(FrozenTrunk(src).to(device), policy_dim).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-4)
    loader = DataLoader(train_ds, batch_size=512, shuffle=True,
                        num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    it = iter(loader)
    for _ in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        x = batch[0].to(device)
        mt = batch[6].to(device)
        lm = batch[5].to(device)
        pf, pt = probe(x)
        logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
            pf.size(0), 4096).masked_fill(~lm, -1e9)
        loss = F.kl_div(F.log_softmax(logits, dim=1), mt,
                        reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # holdout eval
    probe.eval()
    kl = top1 = top3 = n = 0
    hloader = DataLoader(hold_ds, batch_size=512, shuffle=False,
                         num_workers=0)
    with torch.no_grad():
        for batch in hloader:
            x = batch[0].to(device)
            mt = batch[6].to(device)
            lm = batch[5].to(device)
            mid = batch[4]
            pf, pt = probe(x)
            logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                pf.size(0), 4096).masked_fill(~lm, -1e9)
            kl += float(F.kl_div(F.log_softmax(logits, dim=1), mt,
                                 reduction="batchmean")) * x.size(0)
            pred = torch.argsort(logits, dim=1, descending=True).cpu()
            for i in range(x.size(0)):
                r = (pred[i] == int(mid[i])).nonzero()
                rank = int(r[0]) + 1 if len(r) else 9999
                top1 += rank <= 1
                top3 += rank <= 3
                n += 1
    return {"kl": round(kl / n, 4), "top1": round(top1 / n, 4),
            "top3": round(top3 / n, 4), "n": n}


def main():
    device = resolve_device()
    rows = load_rows("data/a06_mix.jsonl")
    assert len(rows) >= 10000, len(rows)
    train_ds = V8Dataset(rows[:8000])
    hold_ds = V8Dataset(rows[8000:10000])
    out = {}
    for pd in (256, 512):
        r = run_arm(pd, train_ds, hold_ds, device)
        out[f"head{pd}"] = r
        print(f"head{pd}:", r, flush=True)
    k256, k512 = out["head256"]["kl"], out["head512"]["kl"]
    out["verdict"] = ("head512 WINS" if k512 < k256 - 0.02 else
                      "head256 WINS" if k256 < k512 - 0.02 else "TIE")
    json.dump(out, open("reports/head_probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
