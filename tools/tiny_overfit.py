"""Tiny-dataset overfit sanity (§21): pipeline MUST memorize ~100 positions.

Protocol: 100 rows, 60 epochs, batch 32, lr 3e-4, single convention arm.
Verdict PASS if final train top1 >= 0.95 (else training bug — no big runs).
Writes reports/tiny_overfit.json with the loss/top1 curve.
"""
import json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from config import DATA_DIR, resolve_device
from model.network import build_gen_model
from training.train_v8_3m_strong import V8Dataset, load_rows

N, EPOCHS, BS, LR, SEED = 100, 60, 32, 3e-4, 7
CONV = "legacy_raw_policy"


def main():
    device = resolve_device()
    rows = load_rows(os.path.join(DATA_DIR, "policy_ab_600.jsonl"))[:N]
    assert len(rows) == N, "need %d rows, have %d" % (N, len(rows))
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = build_gen_model("10M", device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    tl = DataLoader(V8Dataset(rows, policy_convention=CONV), batch_size=BS,
                    shuffle=True, num_workers=0)
    curve = []
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for batch in tl:
            x, y = batch[0].to(device), batch[1].to(device)
            lm, mt = batch[5].to(device), batch[6].to(device)
            value, pf, pt = model(x, return_policy=True)
            logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                pf.size(0), 4096).masked_fill(~lm, -1e9)
            loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                F.log_softmax(logits, dim=1), mt, reduction="batchmean"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * x.size(0)
        # train top1 probe (cheap, every 10 + last)
        if ep % 10 == 0 or ep == EPOCHS:
            model.eval()
            hit = 0
            with torch.no_grad():
                ds = V8Dataset(rows, policy_convention=CONV)
                for i in range(len(ds)):
                    xx = ds[i][0].unsqueeze(0).to(device)
                    lmm = ds[i][5].unsqueeze(0).to(device)
                    _, pff, ptt = model(xx, return_policy=True)
                    lg = (pff.unsqueeze(2) + ptt.unsqueeze(1)).reshape(1, 4096)
                    lg = lg.masked_fill(~lmm, -1e9)
                    if int(torch.argmax(lg[0]).cpu()) == int(ds[i][4]):
                        hit += 1
            top1 = hit / len(ds)
            curve.append({"epoch": ep, "train_loss": round(tot / N, 4),
                          "train_top1": round(top1, 4)})
            print("epoch=%d loss=%.4f top1=%.4f" % (ep, tot / N, top1),
                  flush=True)
    verdict = "PASS" if curve[-1]["train_top1"] >= 0.95 else "FAIL"
    rep = {"n": N, "epochs": EPOCHS, "lr": LR, "seed": SEED,
           "convention": CONV, "device": device,
           "seconds": round(time.time() - t0, 1),
           "curve": curve, "final_top1": curve[-1]["train_top1"],
           "verdict": verdict}
    json.dump(rep, open("reports/tiny_overfit.json", "w"), indent=2)
    print("tiny_overfit verdict=%s top1=%.4f" % (verdict, curve[-1]["train_top1"]))


if __name__ == "__main__":
    main()
