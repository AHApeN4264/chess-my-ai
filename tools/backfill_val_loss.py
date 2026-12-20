"""Val-loss backfill: posthoc validation metrics for every compatible model.

- QUICK suite (default): deterministic 2000-position holdout
  (VAL_SUITE_V3) from data/v10_10m.jsonl. Identical loss core for every
  model: 1.0*value_smoothL1 + 0.75*policy_KL + 0.20*fromCE + 0.20*toCE.
- Heads a model lacks (WDL/tactical/conversion/mate) report N/A, never 0.
- Historical training_val_loss shown only if the checkpoint stores it,
  else TRAIN LOSS = UNKNOWN. Posthoc is labeled posthoc, never historical.
- Calibration: value MAE/RMSE, policy top-1/3/5 vs best_move.

Usage: python tools/backfill_val_loss.py [--all] [--model PATH]
       [--positions 2000] [--batch 256]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VAL_SUITE_VERSION = "VAL_SUITE_V3"
QUICK_POSITIONS = 2000

try:
    from config import DATA_DIR, MODELS_DIR
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "data")
    MODELS_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "models")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_holdout(dataset_path: str, n: int):
    rows = []
    with open(dataset_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows[:max(1, int(n))]


def _as_alternatives(r: dict):
    alts = r.get("alternatives", [])
    if isinstance(alts, str):
        try:
            alts = ast.literal_eval(alts)
        except Exception:
            return []
    out = []
    for item in (alts or [])[:6]:
        try:
            u, s = item[0], float(item[1])
            out.append((str(u), s))
        except Exception:
            continue
    return out


def build_like_checkpoint(path: str):
    """Instantiate the matching architecture from weight shapes, then
    strict-load. Raises on mismatch (never silent)."""
    import torch
    from model.network import (ChessNNUE, StrongChessNNUE5M,
                               StrongChessNNUE3M, MasterChessNNUE,
                               GenChessNNUE)
    cp = torch.load(path, map_location="cpu", weights_only=False)
    sd = cp.get("model_state_dict", cp) if isinstance(cp, dict) else {}
    try:
        h1 = int(sd["input_layer.weight"].shape[0])
        fd = int(sd["input_layer.weight"].shape[1])
        h2 = int(sd["hidden_layer.weight"].shape[0])
        pd = int(sd["policy_from.weight"].shape[1])
    except Exception as exc:
        raise RuntimeError(f"unreadable arch shapes in {path}: {exc}")
    n_res = sum(1 for k in ("residual_layer", "residual_layer2",
                            "residual_layer3", "residual_layer4")
                if f"{k}.weight" in sd)
    has_aux = "aux_head.weight" in sd
    if n_res >= 3 and not has_aux and (pd != 64 or h1 > 2000):
        model = GenChessNNUE(feature_dim=fd, hidden1=h1, hidden2=h2,
                             policy_dim=pd)
    elif n_res >= 4 and has_aux:
        model = MasterChessNNUE(feature_dim=fd, hidden1=h1, hidden2=h2,
                                policy_dim=pd)
    elif n_res >= 3:
        model = StrongChessNNUE3M(feature_dim=fd, hidden1=h1, hidden2=h2,
                                  policy_dim=pd)
    elif has_aux:
        model = ChessNNUE(feature_dim=fd, hidden1=h1, hidden2=h2,
                          policy_dim=pd)
    else:
        model = StrongChessNNUE5M(feature_dim=fd, hidden1=h1, hidden2=h2,
                                  policy_dim=pd)
    missing, unexpected = model.load_state_dict(sd, strict=False), None
    try:
        mk = list(getattr(missing, "missing_keys", []) or [])
        uk = list(getattr(missing, "unexpected_keys", []) or [])
    except Exception:
        mk, uk = [], []
    if mk or uk:
        raise RuntimeError(f"arch mismatch for {path}: missing={mk[:4]} "
                           f"unexpected={uk[:4]}")
    return model, {"hidden1": h1, "hidden2": h2, "policy_dim": pd,
                   "residuals": n_res, "aux": has_aux,
                   "class": type(model).__name__}


def evaluate_model(model_path: str, rows: list, batch: int = 256) -> dict:
    import chess
    import torch
    import torch.nn.functional as F
    from model.features import board_to_features
    model, arch = build_like_checkpoint(model_path)
    model.eval()
    tot_v = tot_p = tot_pf = tot_pt = 0.0
    ae = se = 0.0
    top1 = top3 = top5 = n = skipped = 0
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            xs, ys, sfs, sts, masks, best_ids, legal_lists = \
                [], [], [], [], [], [], []
            ok_rows = []
            for r in chunk:
                try:
                    b = chess.Board(r["fen"])
                    best = chess.Move.from_uci(r["best_move"])
                    if best not in b.legal_moves:
                        skipped += 1
                        continue
                    xs.append(board_to_features(b))
                    ys.append(float(r["value"]))
                    sfs.append(best.from_square)
                    sts.append(best.to_square)
                    mask = torch.zeros(4096, dtype=torch.bool)
                    legal = [m.from_square * 64 + m.to_square
                             for m in b.legal_moves]
                    mask[torch.tensor(legal)] = True
                    masks.append(mask)
                    best_ids.append(best.from_square * 64 + best.to_square)
                    legal_lists.append(legal)
                    ok_rows.append(r)
                except Exception:
                    skipped += 1
                    continue
            if not xs:
                continue
            import numpy as _np
            x = torch.from_numpy(_np.stack(xs)).float()
            y = torch.tensor(ys, dtype=torch.float32)
            sf = torch.tensor(sfs)
            st = torch.tensor(sts)
            lm = torch.stack(masks)
            out = model(x, return_policy=True)
            value, pf, pt = out[0], out[1], out[2]
            value = value.float().view(-1)
            logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                x.size(0), 4096).masked_fill(~lm, -1e9)
            logp = F.log_softmax(logits, dim=1)
            # soft targets mirrored from V8Dataset (best 0.70 + alts);
            # batchmean KL matches the training recipe.
            tgt_batch = []
            for j, r in enumerate(ok_rows):
                tgt = torch.zeros(4096)
                tgt[best_ids[j]] = 0.70
                alts = _as_alternatives(r)
                if alts:
                    import math as _m
                    bv = float(r["value"])
                    ws = [_m.exp(min(0.0, (s - bv)) / 0.15) for _, s in alts]
                    ssum = sum(ws) or 1.0
                    for (u, _s), w in zip(alts, ws):
                        try:
                            m = chess.Move.from_uci(u)
                            mid = m.from_square * 64 + m.to_square
                            if lm[j][mid]:
                                tgt[mid] += 0.30 * (w / ssum)
                        except Exception:
                            pass
                tgt = tgt * lm[j].float()
                tgt = tgt / tgt.sum().clamp_min(1e-6)
                tgt_batch.append(tgt)
                # top-k over legal moves
                scores = (pf[j][torch.tensor(
                    [m // 64 for m in legal_lists[j]])] +
                    pt[j][torch.tensor(
                        [m % 64 for m in legal_lists[j]])])
                order = torch.argsort(scores, descending=True)
                rank = int((order == legal_lists[j].index(
                    best_ids[j])).nonzero()[0, 0]) \
                    if best_ids[j] in legal_lists[j] else 999
                top1 += 1 if rank == 0 else 0
                top3 += 1 if rank < 3 else 0
                top5 += 1 if rank < 5 else 0
            tgt_stack = torch.stack(tgt_batch)
            tot_p += float(F.kl_div(logp, tgt_stack,
                                    reduction="batchmean")) * len(xs)
            tot_v += float(F.smooth_l1_loss(value, y,
                                            reduction="sum"))
            tot_pf += float(F.cross_entropy(pf, sf, reduction="sum"))
            tot_pt += float(F.cross_entropy(pt, st, reduction="sum"))
            ae += float((value - y).abs().sum())
            se += float(((value - y) ** 2).sum())
            n += len(xs)
    if n == 0:
        raise RuntimeError("no usable rows for " + model_path)
    v = tot_v / n
    p = tot_p / n
    pf = tot_pf / n
    pt = tot_pt / n
    total = 1.0 * v + 0.75 * p + 0.20 * pf + 0.20 * pt
    import math as _m
    return {"n": n, "skipped": skipped,
            "total_val_loss": round(total, 5),
            "policy_val_loss": round(p, 5),
            "value_val_loss": round(v, 5),
            "from_loss": round(pf, 5), "to_loss": round(pt, 5),
            "wdl_val_loss": "N/A", "tactical_loss": "N/A",
            "conversion_loss": "N/A", "mate_loss": "N/A",
            "value_mae": round(ae / n, 5),
            "value_rmse": round(_m.sqrt(se / n), 5),
            "policy_top1": round(top1 / n, 4),
            "policy_top3": round(top3 / n, 4),
            "policy_top5": round(top5 / n, 4),
            "arch": arch}


def historical_loss(model_path: str):
    import math as _m
    import torch
    try:
        cp = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(cp, dict):
            for k in ("validation_loss", "holdout_loss"):
                v = cp.get(k)
                # finite only: NaN/inf stored in old checkpoints (e.g. a
                # diverging run) must surface as UNKNOWN, never as a number.
                if isinstance(v, (int, float)) and _m.isfinite(v):
                    return {"training_val_loss": float(v), "loss_type":
                            "historical", k: float(v)}
    except Exception:
        pass
    return {"training_val_loss": "UNKNOWN", "loss_type": "UNKNOWN"}


def evaluate_value_only(model_path: str, rows: list) -> dict:
    """Fallback for legacy value-only checkpoints (no policy heads, no
    loadable torch class). Scale-free sign agreement via the production
    FastNNUEEvaluator: no invented cp<->tanh mapping. Policy = N/A."""
    import chess
    from engine.fast_evaluate import FastNNUEEvaluator
    ev = FastNNUEEvaluator(model_path)
    agree = n = skipped = 0
    for r in rows:
        try:
            b = chess.Board(r["fen"])
            if b.is_game_over():
                skipped += 1
                continue
            cp = float(ev.evaluate(b))
            t = float(r["value"])
            if (cp > 0) == (t > 0) and (cp < 0) == (t < 0):
                agree += 1
            n += 1
        except Exception:
            skipped += 1
            continue
    if n == 0:
        raise RuntimeError("no usable rows for " + model_path)
    return {"n": n, "skipped": skipped,
            "total_val_loss": "N/A (value-only arch)",
            "policy_val_loss": "N/A", "value_val_loss": "N/A",
            "from_loss": "N/A", "to_loss": "N/A",
            "wdl_val_loss": "N/A", "tactical_loss": "N/A",
            "conversion_loss": "N/A", "mate_loss": "N/A",
            "value_mae": "N/A (scale-free fallback)",
            "value_rmse": "N/A (scale-free fallback)",
            "value_sign_accuracy": round(agree / n, 4),
            "policy_top1": "N/A", "policy_top3": "N/A",
            "policy_top5": "N/A",
            "arch": {"class": "legacy-value-only", "policy": False}}


def backfill_one(model_path: str, rows: list, suite_meta: dict,
                 batch: int = 256) -> dict:
    import torch
    t0 = time.time()
    try:
        metrics = evaluate_model(model_path, rows, batch=batch)
    except RuntimeError as exc:
        if "unreadable arch shapes" not in str(exc):
            raise
        metrics = evaluate_value_only(model_path, rows)
    hist = historical_loss(model_path)
    try:
        ver = None
        from engine.capabilities import version_for_model_path
        ver = version_for_model_path(model_path)
    except Exception:
        pass
    rec = {"model": os.path.basename(model_path), "path": model_path,
           "suite": VAL_SUITE_VERSION, "suite_meta": suite_meta,
           "suite_kind": "QUICK", "version": ver,
           "posthoc_val_loss": metrics, **hist,
           "elapsed_s": round(time.time() - t0, 1)}
    out_dir = os.path.join(DATA_DIR, "model_lab")
    os.makedirs(out_dir, exist_ok=True)
    tag = (ver or os.path.splitext(os.path.basename(model_path))[0])
    with open(os.path.join(out_dir, f"{tag}_val.json"), "w",
              encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    return rec


def compatible_models():
    import glob
    outs = []
    for p in sorted(glob.glob(os.path.join(MODELS_DIR, "*.pt"))):
        try:
            if os.path.getsize(p) > 0:
                outs.append(p)
        except Exception:
            continue
    return outs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--positions", type=int, default=QUICK_POSITIONS)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--dataset", default=os.path.join(DATA_DIR,
                                                      "v10_10m.jsonl"))
    args = ap.parse_args(argv)
    ds_hash = sha256_file(args.dataset)
    rows = load_holdout(args.dataset, args.positions)
    suite_meta = {"dataset": os.path.basename(args.dataset),
                  "dataset_hash": ds_hash, "positions": len(rows)}
    targets = compatible_models() if args.all else [args.model]
    if not targets or targets == [None]:
        print("no models selected")
        return 2
    results = []
    for p in targets:
        try:
            rec = backfill_one(p, rows, suite_meta, batch=args.batch)
            m = rec["posthoc_val_loss"]
            print(f"{rec['model']}: posthoc_total={m['total_val_loss']} "
                  f"policy={m['policy_val_loss']} value={m['value_val_loss']} "
                  f"top1={m['policy_top1']} "
                  f"train_loss={rec['training_val_loss']}")
            results.append(rec)
        except Exception as exc:
            print(f"{p}: FAILED {type(exc).__name__}: {exc}")
    print(f"backfilled {len(results)}/{len(targets)} "
          f"(suite {VAL_SUITE_VERSION}, QUICK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
