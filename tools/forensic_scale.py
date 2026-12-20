"""Cross-scale decision-quality forensic (§34-36, §70-74).

Same fixed sample for every model: teacher top1/3/5, MRR, value MAE,
plus a hand-built material suite (free P/N/B/R/Q captures + 2 poisoned
captures). Explains 'bigger predicts better but plays worse' WITHOUT
inventing match results.

Usage:
    .venv\\Scripts\\python.exe tools/forensic_scale.py \\
        --models models/v10_10m_v10_4_a06.pt models/v13_50m_a03.pt \\
                 models/v14_75m_a02.pt models/v15_100m_a01.pt \\
                 models/candidates/v15_100m_a02_e1.pt \\
        --n 600 --seed 20260917 --out reports/forensic_scale.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import numpy as np
import torch

# (name, fen, good_uci or None, bad_uci or None)
# good = free capture the model SHOULD find; bad = poisoned capture to avoid.
MATERIAL_SUITE = [
    ("free_pawn", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
     "e4d5", None),
    ("free_knight", "4k3/8/8/3n4/8/8/5PPP/3QK3 w - - 0 1",
     "d1d5", None),
    ("free_bishop", "4k3/8/5b2/8/3Q4/8/5PPP/4K3 w - - 0 1",
     "d4f6", None),
    ("free_rook", "r3k3/8/8/8/8/8/5PPP/R3K3 w - - 0 1",
     "a1a8", None),
    ("free_queen", "4k3/8/8/3q4/4P3/8/5PPP/4K3 w - - 0 1",
     "e4d5", None),
    ("poisoned_knight",
     "rnbqkbnr/pp2pppp/2p5/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1",
     None, "c3d5"),
    ("poisoned_queen",
     "4k3/8/4b3/3p4/8/8/5PPP/3QK3 w - - 0 1",
     None, "d1d5"),
]


def load_model(path, device):
    from model.network import build_gen_model
    cp = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(cp["model_config"])
    m = build_gen_model(cfg, device="cpu")
    m.load_state_dict(cp["model_state_dict"], strict=False)
    m.eval().to(device)
    return m, int(cp.get("params", 0))


def batch_eval(model, boards, device, bs=512):
    from model.features import board_to_features
    vals, top_moves, ranks = [], [], []
    with torch.no_grad():
        for i in range(0, len(boards), bs):
            chunk = boards[i:i + bs]
            x = torch.from_numpy(np.stack(
                [board_to_features(b) for b in chunk])).float().to(device)
            v, pf, pt = model(x, return_policy=True)
            flat = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                len(chunk), 4096)
            for j, b in enumerate(chunk):
                legal = [mv.from_square * 64 + mv.to_square
                         for mv in b.legal_moves]
                mask = torch.zeros(4096, dtype=torch.bool)
                mask[torch.tensor(legal)] = True
                row = flat[j].masked_fill(~mask, -1e9).cpu()
                order = row.argsort(descending=True).tolist()
                vals.append(float(v[j].item()))
    return vals


def rank_of(model, board, target_uci, device):
    from model.features import board_to_features
    with torch.no_grad():
        x = torch.from_numpy(np.stack(
            [board_to_features(board)])).float().to(device)
        v, pf, pt = model(x, return_policy=True)
        flat = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(4096)
        legal = [mv.from_square * 64 + mv.to_square
                 for mv in board.legal_moves]
        mask = torch.zeros(4096, dtype=torch.bool, device=flat.device)
        mask[torch.tensor(legal, device=flat.device)] = True
        row = flat.masked_fill(~mask, -1e9).cpu()
        tgt = chess.Move.from_uci(target_uci)
        t = tgt.from_square * 64 + tgt.to_square
        order = row.argsort(descending=True).tolist()
        r = order.index(t) + 1 if t in order else 999
        return r, int(order[0]), float(v.item())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.join(
        "data", "factory", "combined-v11.jsonl"))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(
        "reports", "forensic_scale.json"))
    args = ap.parse_args(argv)
    from config import resolve_device
    from training.train_v8_3m_strong import load_rows
    device = args.device or resolve_device()

    rows = load_rows(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    sample = [r for r in rows if r.get("fen") and r.get("best_move")][:args.n]
    boards, targets, tvals = [], [], []
    for r in sample:
        try:
            b = chess.Board(r["fen"])
            m = chess.Move.from_uci(r["best_move"])
            if m not in b.legal_moves:
                continue
            boards.append(b)
            targets.append(r["best_move"])
            tvals.append(float(r["value"]))
        except Exception:
            continue
    print(f"[forensic] sample={len(boards)} device={device}", flush=True)

    rep = {"sample": len(boards), "seed": args.seed, "models": {}}
    for path in args.models:
        t0 = time.time()
        model, params = load_model(path, device)
        top1 = top3 = top5 = 0
        mrr, ae, n = 0.0, 0.0, 0
        for b, tgt, tv in zip(boards, targets, tvals):
            try:
                r, _top, val = rank_of(model, b, tgt, device)
            except Exception:
                continue
            n += 1
            if r == 1:
                top1 += 1
            if r <= 3:
                top3 += 1
            if r <= 5:
                top5 += 1
            mrr += 1.0 / max(1, r)
            ae += abs(val - tv)
        mat = {}
        for name, fen, good, bad in MATERIAL_SUITE:
            try:
                b = chess.Board(fen)
                entry = {"fen": fen}
                if good:
                    r, top, _ = rank_of(model, b, good, device)
                    gm = chess.Move.from_uci(good)
                    entry["good_rank"] = r
                    entry["good_top1"] = (r == 1)
                    entry["top1_uci"] = chess.Move(
                        top // 64, top % 64).uci()
                if bad:
                    r, top, _ = rank_of(model, b, bad, device)
                    entry["bad_rank"] = r
                    entry["avoids_top1"] = (r != 1)
                mat[name] = entry
            except Exception as exc:
                mat[name] = {"error": str(exc)}
        free = [v for k, v in mat.items() if k.startswith("free")]
        pois = [v for k, v in mat.items() if k.startswith("poisoned")]
        rep["models"][os.path.basename(path)] = {
            "params": params,
            "n": n,
            "top1": round(top1 / max(1, n), 4),
            "top3": round(top3 / max(1, n), 4),
            "top5": round(top5 / max(1, n), 4),
            "mrr": round(mrr / max(1, n), 4),
            "mae": round(ae / max(1, n), 4),
            "material_free_top1": sum(
                1 for v in free if v.get("good_top1")) / max(1, len(free)),
            "material_poisoned_avoided": sum(
                1 for v in pois if v.get("avoids_top1")) / max(1, len(pois)),
            "material_detail": mat,
            "seconds": round(time.time() - t0, 1),
        }
        print("[forensic] %s: %s" % (
            os.path.basename(path),
            json.dumps(rep["models"][os.path.basename(path)])),
            flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"[forensic] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
