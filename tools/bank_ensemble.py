"""V11 bank ensemble pass (§11 partial, §165 secondary signal).

GPU-batched agreement of a04 + a05 against bank labels:
  policy_top1_agree (per model), value_sign_agree (per model).
Confidence tiers per position (honest, no teacher claims beyond runs):
  high   : both models agree with labels on policy AND value
  medium : 3/4 agreements
  low    : <=2/4
Also records per-model agreement rates (= teacher-ensemble disagreement
diagnostic for §28 active learning).
Resumable via data/v11_bank/ensemble.json (stores only aggregate +
per-FEN tiers appended to merged records? No — separate tiers file to
keep merged.jsonl immutable).
Writes data/v11_bank/tiers.jsonl + ensemble.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from config import resolve_device
from model.network import build_gen_model
from training.train_v8_3m_strong import V8Dataset

BANK = os.path.join("data", "v11_bank")
TIERS = os.path.join(BANK, "tiers.jsonl")
ENSEMBLE = os.path.join(BANK, "ensemble.json")
CKPT = {"a04": "models/v10_10m_v10_4_a04.pt",
        "a05": "models/v10_10m_v10_4_a05.pt"}


def load_rows():
    rows = []
    with open(os.path.join(BANK, "merged.jsonl"), encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


@torch.no_grad()
def main():
    import chess
    device = resolve_device()
    assert device == "cuda", "ensemble pass needs CUDA batching"
    models = {}
    for name, path in CKPT.items():
        cp = torch.load(path, map_location="cpu", weights_only=False)
        m = build_gen_model("10M", device=device)
        m.load_state_dict(cp.get("model_state_dict", cp), strict=False)
        m.eval()
        models[name] = m
    rows = load_rows()
    ds = V8Dataset([r["row"] for r in rows])
    loader = torch.utils.data.DataLoader(ds, batch_size=1024,
                                         shuffle=False, num_workers=0)
    stats = {n: {"p": 0, "v": 0, "n": 0} for n in models}
    tiers = {"high": 0, "medium": 0, "low": 0}
    t0 = time.perf_counter()
    done = 0
    with open(TIERS, "w", encoding="utf-8") as out:
        idx = 0
        for batch in loader:
            x = batch[0].to(device)
            y = batch[1]
            mid = batch[4]
            lm = batch[5].to(device)
            B = x.size(0)
            agree = {}
            for name, m in models.items():
                value, pf, pt = m(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(B, 4096)
                logits = logits.masked_fill(~lm, -1e9)
                pred = torch.argmax(logits, dim=1).cpu()
                pa = (pred == mid).tolist()
                vs = ((value.cpu() > 0) == (y > 0)).tolist()
                agree[name] = (pa, vs)
                for a, b in zip(pa, vs):
                    stats[name]["p"] += int(a)
                    stats[name]["v"] += int(b)
                    stats[name]["n"] += 1
            for i in range(B):
                s = sum([agree["a04"][0][i], agree["a04"][1][i],
                         agree["a05"][0][i], agree["a05"][1][i]])
                tier = "high" if s == 4 else ("medium" if s == 3 else "low")
                tiers[tier] += 1
                out.write(json.dumps(
                    {"fen": rows[idx]["fen"], "tier": tier,
                     "score": s}) + "\n")
                idx += 1
            done += B
            if done % 20480 == 0:
                print(f"[ensemble] {done}/{len(rows)} "
                      f"{time.perf_counter()-t0:.0f}s", flush=True)
    rep = {"models": {
        n: {"policy_agree": round(s["p"] / max(1, s["n"]), 4),
            "value_agree": round(s["v"] / max(1, s["n"]), 4),
            "n": s["n"]} for n, s in stats.items()},
        "tiers": tiers,
        "seconds": round(time.perf_counter() - t0, 1)}
    json.dump(rep, open(ENSEMBLE, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
