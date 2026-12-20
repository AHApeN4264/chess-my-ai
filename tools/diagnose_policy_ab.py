"""Policy A/B + tiny-overfit + target-integrity + white/black gap (§15-22, §79).

Controlled: SAME data, SAME seed, SAME epochs/optimizer for both arms.
  arm A: legacy_raw_policy targets
  arm B: stm_aligned_policy_v2 targets (+ matching inference frame)

Metrics per arm: val loss, policy loss, top1/top3/top5, white/black top1+gap.
Tiny-overfit verdict: train-set top1 after N epochs on ~500 rows (must be
near-perfect or the pipeline is broken — no million-pos training then).
Target integrity: random batch FEN/teacher/decode/value audit.
White/black gap: production V10.3 policy top1 vs teacher, by color.

Usage:
  python tools/diagnose_policy_ab.py --positions 600 --epochs 6 --seed 7
  python tools/diagnose_policy_ab.py --skip-train          # only integrity+gap
  python tools/diagnose_policy_ab.py --white-black-only    # only V10.3 gap
"""
import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import chess

from config import DATA_DIR, MODELS_DIR, resolve_device
from model.network import build_gen_model
from training.train_v8_3m_strong import (
    V8Dataset, generate_rows, save_rows, load_rows)
from engine.policy_mapper import (
    LEGACY_RAW_POLICY, STM_ALIGNED_POLICY_V2, move_id, decode_move)


def topk_metrics(model, rows, conv, device, k=(1, 3, 5)):
    model.eval()
    ds = V8Dataset(rows, policy_convention=conv)
    tot = w_tot = b_tot = 0
    top1 = top3 = top5 = 0
    w_top1 = b_top1 = 0
    w_n = b_n = 0
    ploss = vsum = 0.0
    with torch.no_grad():
        for i in range(len(ds)):
            x, y, sf, st, mid, lm, mt, tac, winp, mate, conv_, alt, mat = ds[i]
            b = chess.Board(rows[i]["fen"])
            white = (b.turn == chess.WHITE)
            logits_t = model(x.unsqueeze(0).to(device), return_policy=True)
            value, pf, pt = (t.cpu() for t in logits_t)
            logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(1, 4096)
            logits = logits.masked_fill(~lm.unsqueeze(0), -1e9)
            logp = torch.log_softmax(logits, dim=1)
            ploss += float(F.kl_div(logp, mt.unsqueeze(0),
                                    reduction="batchmean"))
            vsum += float(F.smooth_l1_loss(value, y.unsqueeze(0)))
            pred = torch.argsort(logits[0], descending=True)
            truth = int(mid)
            r = (pred == truth).nonzero()
            rank = int(r[0]) + 1 if len(r) else 9999
            tot += 1
            top1 += rank <= 1
            top3 += rank <= 3
            top5 += rank <= 5
            if white:
                w_n += 1
                w_top1 += rank <= 1
            else:
                b_n += 1
                b_top1 += rank <= 1
    n = max(1, tot)
    return {
        "n": tot, "policy_loss": round(ploss / n, 4),
        "value_loss": round(vsum / n, 4),
        "top1": round(top1 / n, 4), "top3": round(top3 / n, 4),
        "top5": round(top5 / n, 4),
        "white_top1": round(w_top1 / max(1, w_n), 4),
        "black_top1": round(b_top1 / max(1, b_n), 4),
        "white_n": w_n, "black_n": b_n,
        "wb_gap": round(abs(w_top1 / max(1, w_n) - b_top1 / max(1, b_n)), 4),
    }


def train_arm(rows_train, rows_val, conv, args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_gen_model("10M", device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    tl = DataLoader(V8Dataset(rows_train, policy_convention=conv),
                    batch_size=args.batch_size, shuffle=True, num_workers=0)
    for ep in range(args.epochs):
        model.train()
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    train_m = topk_metrics(model, rows_train, conv, device)
    val_m = topk_metrics(model, rows_val, conv, device)
    return model, train_m, val_m


def target_integrity(rows, conv, n=12):
    """Random-batch audit: FEN/teacher/decode/value consistency."""
    issues = []
    checked = 0
    for r in random.sample(rows, min(n, len(rows))):
        try:
            b = chess.Board(r["fen"])
            m = chess.Move.from_uci(r["best_move"])
            assert m in b.legal_moves, "teacher move illegal"
            mid = move_id(b, m, conv)
            back = decode_move(b, mid, conv)
            assert back is not None, "decode failed"
            assert (back.from_square, back.to_square) == \
                (m.from_square, m.to_square), "decode mismatch"
            assert -1.0 <= float(r["value"]) <= 1.0, "value out of range"
            checked += 1
        except Exception as e:
            issues.append({"fen": r.get("fen"), "err": str(e)})
    return {"checked": checked, "issues": issues,
            "verdict": "PASS" if not issues and checked else "FAIL"}


def white_black_gap_production(rows, ckpt_path, device):
    """V10.3 (frozen) policy top1 vs teacher best_move, by color."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_gen_model("10M", device=device)
    model.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    model.eval()
    conv = sd.get("policy_coordinate_system", LEGACY_RAW_POLICY)
    res = {"white": [0, 0], "black": [0, 0]}
    with torch.no_grad():
        for r in rows:
            try:
                b = chess.Board(r["fen"])
                m = chess.Move.from_uci(r["best_move"])
                ds = V8Dataset([r], policy_convention=conv)
                x, y, sf, st, mid, lm, mt, *_ = ds[0]
                value, pf, pt = model(x.unsqueeze(0).to(device),
                                     return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(1, 4096)
                logits = logits.masked_fill(~lm.unsqueeze(0).to(device), -1e9)
                pred = int(torch.argmax(logits[0]).cpu())
                hit = (pred == int(mid))
                k = "white" if b.turn == chess.WHITE else "black"
                res[k][0] += hit
                res[k][1] += 1
            except Exception:
                pass
    out = {}
    for k in ("white", "black"):
        h, t = res[k]
        out[k + "_top1"] = round(h / max(1, t), 4)
        out[k + "_n"] = t
    out["wb_gap"] = round(abs(out["white_top1"] - out["black_top1"]), 4)
    out["convention"] = conv
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--teacher", default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    ap.add_argument("--teacher-depth", type=int, default=4)
    ap.add_argument("--teacher-time", type=int, default=30)
    ap.add_argument("--data", default=os.path.join(DATA_DIR, "policy_ab_600.jsonl"))
    ap.add_argument("--out", default="reports/policy_ab.json")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--white-black-only", action="store_true")
    args = ap.parse_args()
    device = resolve_device()
    print("device=%s" % device, flush=True)
    teacher_path = args.teacher
    if not os.path.isfile(teacher_path):
        # fallback: V10.3 itself as teacher source is circular; use v8
        alt = os.path.join(MODELS_DIR, "v8_3m_strong.pt")
        teacher_path = alt if os.path.isfile(alt) else teacher_path
    rows = []
    if os.path.isfile(args.data):
        try:
            rows = load_rows(args.data)
        except Exception:
            rows = []
    if args.white_black_only:
        rows = rows or []
    if not rows and not args.white_black_only:
        from engine.fast_evaluate import FastNNUEEvaluator
        teacher = FastNNUEEvaluator(teacher_path)
        print("generating %d rows teacher=%s" % (args.positions, teacher_path),
              flush=True)
        rows = generate_rows(args.positions, teacher, args.teacher_depth,
                             args.teacher_time, 0)
        save_rows(rows, args.data)
    print("rows=%d" % len(rows), flush=True)
    rep = {"seed": args.seed, "epochs": args.epochs, "lr": args.lr,
           "device": device, "teacher": teacher_path, "rows": len(rows)}
    # target integrity (both conventions)
    rep["integrity_legacy"] = target_integrity(rows, LEGACY_RAW_POLICY)
    rep["integrity_stm"] = target_integrity(rows, STM_ALIGNED_POLICY_V2)
    # production white/black gap (V10.3 frozen, never modified)
    v103 = os.path.join(MODELS_DIR, "v10_10m_v10_3.pt")
    if os.path.isfile(v103) and rows:
        rep["v10_3_white_black_gap"] = white_black_gap_production(
            rows, v103, device)
        print("V10.3 gap: %s" % rep["v10_3_white_black_gap"], flush=True)
    if not args.skip_train and not args.white_black_only and len(rows) >= 100:
        random.seed(args.seed)
        idx = list(range(len(rows)))
        random.shuffle(idx)
        cut = int(len(idx) * 0.7)
        rtr = [rows[i] for i in idx[:cut]]
        rva = [rows[i] for i in idx[cut:]]
        for name, conv in (("A_legacy", LEGACY_RAW_POLICY),
                           ("B_stm", STM_ALIGNED_POLICY_V2)):
            t0 = time.time()
            _, tr_m, va_m = train_arm(rtr, rva, conv, args, device)
            rep[name] = {"convention": conv, "train": tr_m, "val": va_m,
                         "seconds": round(time.time() - t0, 1)}
            print("%s train_top1=%.3f val_top1=%.3f wb_gap=%.3f" % (
                name, tr_m["top1"], va_m["top1"], va_m["wb_gap"]), flush=True)
        a, b = rep["A_legacy"]["val"], rep["B_stm"]["val"]
        rep["tiny_overfit_verdict"] = (
            "PASS" if max(rep["A_legacy"]["train"]["top1"],
                          rep["B_stm"]["train"]["top1"]) >= 0.95 else "FAIL")
        rep["ab_verdict"] = {
            "better_val_top1": ("A_legacy" if a["top1"] >= b["top1"] else "B_stm"),
            "smaller_wb_gap": ("A_legacy" if a["wb_gap"] <= b["wb_gap"] else "B_stm"),
            "black_top1_A": a["black_top1"], "black_top1_B": b["black_top1"],
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(rep, open(args.out, "w"), indent=2)
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
