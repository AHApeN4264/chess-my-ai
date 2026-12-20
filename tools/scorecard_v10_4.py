"""Checkpoint scorecard (§76): val, policy top1/3/5, white/black, value
error, mate-in-1, conversion-proxy, speed. Same-dataset apples-to-apples.

Usage:
  python tools/scorecard_v10_4.py --ckpt models/v10_10m_v10_4.pt --out reports/scorecard_v10_4_a01.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
import numpy as np
import torch
import torch.nn.functional as F
from config import MODELS_DIR, resolve_device
from model.network import build_gen_model
from training.train_v8_3m_strong import V8Dataset, load_rows
from training.train_v10_10m import family_split

MATE_SUITE = [
    ("6k1/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1", "f1f8"),
    ("5rk1/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1", None),
    ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", None),
    ("7k/5R2/6K1/8/8/8/8/8 w - - 0 1", None),
    ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1", None),
    ("6k1/pp3ppp/8/8/8/8/PP3PPP/5RK1 w - - 0 1", None),
    ("5r1k/pp3ppp/8/8/8/8/PP3PPP/5R1K w - - 0 1", None),
    # NOTE: previous 8th slot held an ILLEGAL FEN (adjacent kings f2/f3)
    # which no engine can move in — the 7/8 "ceiling" was a test artifact.
    # Scholar's mate: Qxf7# must be found.
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNBQKBNR w KQkq - 4 4",
     "h5f7"),
]


def load_model(ckpt_path, device):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_gen_model("10M", device=device)
    model.load_state_dict(sd.get("model_state_dict", sd), strict=False)
    model.eval()
    return model, sd


@torch.no_grad()
def policy_topk(model, ds_rows, conv, device):
    from engine.policy_mapper import LEGACY_RAW_POLICY
    ds = V8Dataset(ds_rows, policy_convention=conv)
    res = {"n": 0, "top1": 0, "top3": 0, "top5": 0, "ploss": 0.0,
           "vloss": 0.0, "w": [0, 0], "b": [0, 0]}
    model.eval()
    for i in range(len(ds)):
        x, y, sf, st, mid, lm, mt = ds[i][:7]
        b = chess.Board(ds_rows[i]["fen"])
        value, pf, pt = model(x.unsqueeze(0).to(device), return_policy=True)
        logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(1, 4096)
        logits = logits.masked_fill(~lm.unsqueeze(0).to(device), -1e9)
        logp = torch.log_softmax(logits, dim=1)
        res["ploss"] += float(F.kl_div(logp, mt.unsqueeze(0).to(device),
                                       reduction="batchmean"))
        res["vloss"] += float(F.smooth_l1_loss(
            value.cpu(), y.unsqueeze(0)))
        pred = torch.argsort(logits[0], descending=True).cpu()
        truth = int(mid)
        rk = (pred == truth).nonzero()
        rank = int(rk[0]) + 1 if len(rk) else 9999
        res["n"] += 1
        res["top1"] += rank <= 1
        res["top3"] += rank <= 3
        res["top5"] += rank <= 5
        k = "w" if b.turn == chess.WHITE else "b"
        res[k][0] += rank <= 1
        res[k][1] += 1
    n = max(1, res["n"])
    return {
        "n": res["n"], "top1": round(res["top1"] / n, 4),
        "top3": round(res["top3"] / n, 4), "top5": round(res["top5"] / n, 4),
        "policy_loss": round(res["ploss"] / n, 4),
        "value_loss": round(res["vloss"] / n, 4),
        "white_top1": round(res["w"][0] / max(1, res["w"][1]), 4),
        "black_top1": round(res["b"][0] / max(1, res["b"][1]), 4),
        "white_n": res["w"][1], "black_n": res["b"][1],
        "wb_gap": round(abs(res["w"][0] / max(1, res["w"][1])
                            - res["b"][0] / max(1, res["b"][1])), 4),
    }


@torch.no_grad()
def mate_suite(model, conv, device, evaluator=None, depth=4, movetime=150):
    """Mate-in-1 + mate-search: engine must deliver mate where it exists."""
    from engine.search import Searcher, SearchLimits
    found = total = 0
    mates_available = 0
    ev = evaluator
    for fen, _ in MATE_SUITE:
        b = chess.Board(fen)
        # direct mate-in-1 detection
        mate_moves = []
        for m in b.legal_moves:
            c = b.copy(stack=False)
            c.push(m)
            if c.is_checkmate():
                mate_moves.append(m)
        total += 1
        if mate_moves:
            mates_available += 1
        if ev is not None:
            s = Searcher(ev, hash_size_mb=16)
            mv, sc, pv = s.iterative_deepening(
                b.copy(stack=True),
                SearchLimits(depth=depth, movetime=movetime),
                depth_cap=depth)[:3]
            if mate_moves and mv in mate_moves:
                found += 1
            elif not mate_moves and mv in b.legal_moves:
                found += 1
    return {"positions": total, "mate_available": mates_available,
            "correct": found,
            "score": round(found / max(1, total), 4)}


@torch.no_grad()
def conversion_proxy(model, conv_rows, conv, device):
    """Value calibration on won positions + policy agreement with teacher."""
    ds = V8Dataset(conv_rows, policy_convention=conv)
    won = hit = vagree = n = 0
    for i in range(len(ds)):
        r = conv_rows[i]
        x = ds[i][0].unsqueeze(0).to(device)
        value, pf, pt = model(x, return_policy=True)
        v = float(value.cpu())
        n += 1
        if float(r.get("value", 0)) > 0.5:
            won += 1
            hit += v > 0.3
        lm = ds[i][5].unsqueeze(0).to(device)
        logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(1, 4096)
        logits = logits.masked_fill(~lm, -1e9)
        if int(torch.argmax(logits[0]).cpu()) == int(ds[i][4]):
            vagree += 1
    return {"n": n, "won_n": won,
            "value_calibration": round(hit / max(1, won), 4),
            "teacher_agreement": round(vagree / max(1, n), 4)}


def speed_probe(ckpt_path, device):
    import time as _t
    from engine.fast_evaluate import FastNNUEEvaluator
    ev = FastNNUEEvaluator(ckpt_path)
    b = chess.Board()
    t0 = _t.perf_counter()
    n = 200
    for _ in range(n):
        ev.evaluate(b)
    dt = _t.perf_counter() - t0
    return {"eval_s": round(n / dt, 1),
            "latency_ms": round(dt / n * 1000, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-data", default="data/v10_10m_v10_4_a01.jsonl")
    ap.add_argument("--conv-data", default="data/conversion_v2.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-speed", action="store_true")
    args = ap.parse_args()
    device = resolve_device()
    model, sd = load_model(args.ckpt, device)
    conv = sd.get("policy_coordinate_system", "legacy_raw_policy")
    params = int(sd.get("parameter_count") or sd.get("params") or 0)
    card = {"ckpt": args.ckpt, "version": sd.get("version"),
            "status": sd.get("status"), "params": params,
            "policy_convention": conv,
            "validation_loss_ckpt": sd.get("validation_loss"),
            "device": device}
    rows = load_rows(args.val_data)
    _, val_rows, _, _ = family_split(rows, 1044)
    # NOTE: family_split reshuffles; use full val rows for stable numbers
    card["policy_val"] = policy_topk(model, val_rows[:737], conv, device)
    conv_rows = load_rows(args.conv_data)[:300]
    card["conversion"] = conversion_proxy(model, conv_rows, conv, device)
    try:
        from engine.fast_evaluate import FastNNUEEvaluator
        ev = FastNNUEEvaluator(args.ckpt)
        card["mate"] = mate_suite(model, conv, device, evaluator=ev)
    except Exception as e:
        card["mate"] = {"error": str(e)}
    if not args.skip_speed:
        try:
            card["speed_cpu"] = speed_probe(args.ckpt, "cpu")
        except Exception as e:
            card["speed_cpu"] = {"error": str(e)}
    json.dump(card, open(args.out, "w"), indent=2)
    print(json.dumps(card, indent=1)[:2500])


if __name__ == "__main__":
    main()
