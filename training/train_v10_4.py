"""V10.4 candidate training: CONTINUE from V10.3, never a blind copy.

V10.4 = V10.3 weights + further training on (base teacher data + hard-mined
failures + conversion failures). It is saved as a NEW file
(models/v10_10m_v10_4.pt); V10.3 is never overwritten.

Provenance records parent=V10.3 (path/hash), teacher, dataset id/hash, seed,
config, so any promotion decision can be audited. Status stays EXPERIMENTAL
until the V10.4-vs-V10.3 gate (tools.legacy.tools_gate_v10_4, 70% experimental
threshold + full W/L/D report) passes on a large sample.

Usage:
  python training/train_v10_4.py --positions 4000 --epochs 4
  python training/train_v10_4.py --positions 50000 --epochs 8 --hard-data data/v10_hard.jsonl
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
try:
    # Eager check: torch>=2.x lazily imports torch._dynamo on the first
    # optimizer construction. If that import is broken in this env,
    # install a passthrough stub so training (which never uses
    # torch.compile) proceeds. Zero effect on healthy installs.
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
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR, MODELS_DIR, resolve_device
from engine.fast_evaluate import FastNNUEEvaluator
from engine.checkpoint_manager import JobManager, CheckpointManager, is_shutdown_requested
from model.network import build_gen_model, GEN_MODEL_CONFIGS
from training.train_v8_3m_strong import V8Dataset, generate_rows, save_rows, load_rows
from training.train_v10_10m import dataset_provenance, family_split, sha256_file

V10_3_PATH = os.path.join(MODELS_DIR, "v10_10m_v10_3.pt")
V10_4_PATH = os.path.join(MODELS_DIR, "v10_10m_v10_4.pt")
DATA_PATH = os.path.join(DATA_DIR, "v10_10m_v10_4.jsonl")
V8_PATH = os.path.join(MODELS_DIR, "v8_3m_strong.pt")

_JM = JobManager()
_CM = CheckpointManager()


def _load_rows_safely(path):
    if not path or not os.path.isfile(path):
        return []
    try:
        return load_rows(path)
    except Exception as exc:
        print(f"[v10.4] WARN: could not load {path}: {exc}", flush=True)
        return []


def _epoch_probe(model, probe_rows, device, pconv):
    """§91 cheap epoch metrics on a fixed val subset (CPU, no grad).

    Returns policy top1/white/black, value-sign vs teacher, conversion
    calibration. Never raises (caller guards anyway).
    """
    import chess
    from training.train_v8_3m_strong import V8Dataset
    ds = V8Dataset(probe_rows, policy_convention=pconv)
    model.eval()
    top1 = w1 = b1 = wn = bn = 0
    vsign = vsn = 0
    conv_hit = conv_n = 0
    with torch.no_grad():
        for i in range(len(ds)):
            row = ds[i]
            x, y, sf, st, mid, lm, mt = row[:7]
            board = chess.Board(probe_rows[i]["fen"])
            white = (board.turn == chess.WHITE)
            xx = x.unsqueeze(0).to(device)
            value, pf, pt = model(xx, return_policy=True)
            logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(1, 4096)
            logits = logits.masked_fill(~lm.unsqueeze(0).to(device), -1e9)
            pred = int(torch.argmax(logits[0]).cpu())
            hit = (pred == int(mid))
            top1 += hit
            if white:
                wn += 1
                w1 += hit
            else:
                bn += 1
                b1 += hit
            vv = float(value.cpu())
            yy = float(y)
            if (vv > 0) == (yy > 0):
                vsign += 1
            vsn += 1
            if float(probe_rows[i].get("value", 0)) > 0.5:
                conv_n += 1
                conv_hit += (vv > 0.3)
    n = max(1, len(ds))
    return {"top1": round(top1 / n, 4),
            "white_top1": round(w1 / max(1, wn), 4),
            "black_top1": round(b1 / max(1, bn), 4),
            "value_sign": round(vsign / max(1, vsn), 4),
            "conv_calib": round(conv_hit / max(1, conv_n), 4)}


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device()

    if not os.path.isfile(args.init_from):
        raise FileNotFoundError(f"V10.3 base not found: {args.init_from}")
    out_abs = os.path.abspath(args.out or V10_4_PATH)
    for protected in (V8_PATH, os.path.abspath(args.init_from)):
        if out_abs == os.path.abspath(protected):
            raise RuntimeError(f"Refusing to overwrite protected file: {protected}")
    if not os.path.isfile(args.teacher):
        raise FileNotFoundError(f"Teacher not found: {args.teacher}")

    job = _JM.create_job(
        operation="train-v10.4",
        config_dict={"model": "v10_10m_v10_4", "init_from": args.init_from,
                     "positions": args.positions, "teacher": args.teacher,
                     "epochs": args.epochs, "seed": args.seed,
                     "lr": args.lr, "hard_data": args.hard_data,
                     "policy_convention": getattr(
                         args, "policy_convention", "legacy_raw_policy"),
                     "loss_profile": getattr(args, "loss_profile", "a01"),
                     "hypothesis": getattr(args, "hypothesis", "")},
        model_path=out_abs, target=args.epochs, seed=args.seed)
    if job["status"] == "COMPLETE":
        print("[v10.4] job already COMPLETE")
        return
    _JM.update_job_status(job["job_id"], "TRAINING_RUNNING")

    print(f"[v10.4] device={device} init_from={args.init_from} teacher={args.teacher}",
          flush=True)
    teacher = FastNNUEEvaluator(args.teacher)

    # ---- dataset: base teacher rows + hard rows (dedup by FEN) ----
    rows = [] if args.regenerate or not os.path.isfile(args.data) else _load_rows_safely(args.data)
    if len(rows) < max(32, min(args.positions, 256)):
        print(f"[v10.4] generating {args.positions} base positions ...", flush=True)
        rows = generate_rows(args.positions, teacher, args.teacher_depth,
                             args.teacher_time, args.data_workers)
        if len(rows) < 2:
            raise RuntimeError("V10.4 dataset generation failed (<2 rows).")
    hard_rows = _load_rows_safely(args.hard_data)
    if hard_rows:
        seen = {r.get("fen") for r in rows if r.get("fen")}
        extra = [r for r in hard_rows if r.get("fen") not in seen]
        rows = rows + extra
        print(f"[v10.4] mixed hard rows: +{len(extra)} (hard file had {len(hard_rows)})",
              flush=True)
    save_rows(rows, args.data)
    prov = dataset_provenance(args.data, args.teacher, args.teacher_depth,
                              args.teacher_time, args.dataset_id)
    print(f"[v10.4] dataset id={prov['dataset_id']} rows={prov['size']} "
          f"unique={prov['unique_positions']} hash={prov['hash'][:16]}...", flush=True)

    train_rows, val_rows, hold_rows, n_fam = family_split(rows, args.seed)
    print(f"[v10.4] split families={n_fam} train={len(train_rows)} "
          f"val={len(val_rows)} holdout={len(hold_rows)} (leakage-safe)", flush=True)

    # ---- model: CONTINUE from V10.3 weights (strict arch match) ----
    cfg = dict(GEN_MODEL_CONFIGS["10M"])
    model = build_gen_model("10M", device=device)
    base = torch.load(args.init_from, map_location="cpu", weights_only=False)
    base_sd = base.get("model_state_dict", base)
    missing, unexpected = model.load_state_dict(base_sd, strict=False), None
    try:
        # load_state_dict returns NamedTuple in recent torch
        missing_keys = list(getattr(missing, "missing_keys", []) or [])
        unexpected_keys = list(getattr(missing, "unexpected_keys", []) or [])
    except Exception:
        missing_keys, unexpected_keys = [], []
    if missing_keys or unexpected_keys:
        raise RuntimeError(f"V10.3 arch mismatch: missing={missing_keys[:5]} "
                           f"unexpected={unexpected_keys[:5]}")
    model = model.to(device)
    params = model.num_parameters()
    print(f"[v10.4] init_from=V10.3 params={params} "
          f"base_ckpt={sha256_file(args.init_from)[:16]}...", flush=True)
    if not (9_500_000 <= params <= 10_500_000):
        raise RuntimeError(f"V10 param budget violated: {params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.08)
    use_amp = device == "cuda" and os.environ.get("CHESSNNUE_DISABLE_AMP", "0") != "1"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    bs = args.batch_size if device == "cuda" else min(args.batch_size, 256)
    _pconv = getattr(args, "policy_convention", "legacy_raw_policy")
    _profile = getattr(args, "loss_profile", "a01")
    # §35-37 grad-audit rebalancing: conv head grad dominated the trunk
    # 47x over value (19.32 vs 0.41). value_focus demotes conv/mat and
    # promotes value/WDL/mate. Documented experiment, not a tweak.
    if _profile == "value_focus":
        LW = {"value": 2.5, "policy": 0.75, "pf": 0.20, "pt": 0.20,
              "tact": 0.18, "win": 0.50, "mate": 0.40, "conv": 0.08,
              "mat": 0.20}
    elif _profile == "policy_recover":
        LW = {"value": 1.5, "policy": 1.0, "pf": 0.30, "pt": 0.30,
              "tact": 0.20, "win": 0.40, "mate": 0.30, "conv": 0.10,
              "mat": 0.20}
    elif _profile == "rank_focus":
        # a06: value-preserving base + pairwise move ranking (§5-7).
        LW = {"value": 2.0, "policy": 0.75, "pf": 0.25, "pt": 0.25,
              "tact": 0.18, "win": 0.45, "mate": 0.35, "conv": 0.10,
              "mat": 0.20, "rank": 0.50}
    else:
        LW = {"value": 1.0, "policy": 0.75, "pf": 0.20, "pt": 0.20,
              "tact": 0.18, "win": 0.28, "mate": 0.20, "conv": 0.22,
              "mat": 0.45}
    print(f"[v10.4] policy_convention={_pconv} loss_profile={_profile} "
          f"hypothesis={getattr(args, 'hypothesis', '')!r}", flush=True)
    _use_ema = bool(getattr(args, "ema", False))
    _ema_state = None
    _EMA_DECAY = 0.999
    train_loader = DataLoader(V8Dataset(train_rows, policy_convention=_pconv),
                              batch_size=bs,
                              shuffle=True, num_workers=0,
                              pin_memory=(device == "cuda" and torch.cuda.is_available()))
    val_loader = DataLoader(V8Dataset(val_rows, policy_convention=_pconv),
                            batch_size=bs,
                            shuffle=False, num_workers=0,
                            pin_memory=(device == "cuda" and torch.cuda.is_available()))

    best_metric, best_state, best_epoch = float("inf"), None, 0
    # §91-94 epoch probe + epoch candidates: fixed 200-row val subset,
    # policy/value/white split/conversion mini-metrics every epoch.
    _probe_rows = (val_rows[:200] if len(val_rows) >= 200 else val_rows)
    _probe_hist = []
    _epoch_cands = []  # (val, epoch, state) top-3
    _white_baseline = None
    # §42-43 compute accounting.
    _train_t0 = time.time()
    _opt_steps = 0
    _pos_processed = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        _ep_t0 = time.time()
        for batch in train_loader:
            if len(batch) == 13:
                (x, y, sf, st, _mid, legal_mask, move_target, tac, winp,
                 mate, conv, _alt, mat) = batch
            else:
                (x, y, sf, st, _mid, legal_mask, move_target, tac, winp,
                 mate, conv, _alt) = batch
                mat = None
            x = x.to(device); y = y.to(device)
            sf = sf.to(device); st = st.to(device)
            legal_mask = legal_mask.to(device); move_target = move_target.to(device)
            tac = tac.to(device); winp = winp.to(device)
            mate = mate.to(device); conv = conv.to(device)
            mat_t = mat.to(device).float() if mat is not None else None
            try:
                _alt = _alt.to(device).float()
            except Exception:
                pass
            try:
                _mid = _mid.to(device)
            except Exception:
                pass
            ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
                   if use_amp else torch.autocast(device_type="cpu", enabled=False))
            mask_val = -1e4 if use_amp else -1e9
            with ctx:
                value, pf, pt = model(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(pf.size(0), 4096)
                masked = logits.masked_fill(~legal_mask, mask_val)
                loss_v = F.smooth_l1_loss(value, y)
                loss_policy = F.kl_div(F.log_softmax(masked, dim=1),
                                       move_target, reduction="batchmean")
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
                mate_mask = (mate_t != 0.5)
                loss_mate = (F.binary_cross_entropy_with_logits(
                    win_logits[mate_mask], mate_t[mate_mask])
                    if bool(mate_mask.any()) else torch.zeros((), device=device))
                loss_conv = F.binary_cross_entropy_with_logits(win_logits, conv_t)
                loss_mat = (F.smooth_l1_loss(vf, mat_t.clamp(-1.0, 1.0))
                            if mat_t is not None else torch.zeros((), device=device))
                loss = (LW["value"] * loss_v
                        + LW["policy"] * loss_policy + LW["pf"] * loss_pf
                        + LW["pt"] * loss_pt + LW["tact"] * loss_t
                        + LW["win"] * loss_win + LW["mate"] * loss_mate
                        + LW["conv"] * loss_conv + LW["mat"] * loss_mat)
                if LW.get("rank", 0.0) > 0.0:
                    # §5-7 pairwise move ranking: teacher-best logit must
                    # outscore the model's current worst legal logit by a
                    # margin — gated by teacher confidence (best clearly
                    # better than alternatives' mean), so quiet/equal
                    # positions are untouched (§21 soft-target spirit).
                    with torch.no_grad():
                        _alt_mean = _alt.float().mean(
                            dim=1).clamp(-1.0, 1.0)
                        _gap = (y.float() - _alt_mean).clamp_min(0.0)
                        # 0 when teacher sees no clear best (§21 quiet
                        # positions untouched); up to 3x on blunder gaps
                        # (§7: +300 vs -200 matters more than +20/+15).
                        _imp = (_gap / 0.3).clamp(0.0, 3.0)
                    _s_best = masked.gather(
                        1, _mid.clamp(0, 4095).unsqueeze(1)).squeeze(1)
                    # worst over LEGAL moves only (masked entries hold
                    # -1e4 and must not participate).
                    _legal_logits = torch.where(
                        legal_mask,
                        logits,
                        torch.full_like(logits, float("inf")))
                    _s_worst = _legal_logits.min(dim=1).values
                    loss_rank = torch.relu(
                        1.0 - (_s_best - _s_worst)) * _imp
                    loss = loss + LW["rank"] * loss_rank.mean()
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            if _use_ema:
                # EMA shadow (§38): no-grad exponential moving average.
                with torch.no_grad():
                    if _ema_state is None:
                        _ema_state = {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()}
                    else:
                        msd = model.state_dict()
                        for k, v in _ema_state.items():
                            try:
                                v.mul_(_EMA_DECAY).add_(
                                    msd[k].detach().cpu(),
                                    alpha=1.0 - _EMA_DECAY)
                            except Exception:
                                pass
            total += float(loss.item()) * x.size(0)
            _opt_steps += 1
            _pos_processed += int(x.size(0))
        scheduler.step()
        # §42 live throughput: pos/sec, GPU util, VRAM (§42).
        try:
            _ep_dt = max(1e-6, time.time() - _ep_t0)
            _vram = (round(torch.cuda.memory_allocated() / 1e6, 1)
                     if device == "cuda" else 0.0)
            _util = ""
            try:
                _util = (f" gpu_util={torch.cuda.utilization()}%"
                         if device == "cuda" else "")
            except Exception:
                pass
            print(f"[v10.4] epoch={epoch} pos_per_sec="
                  f"{len(train_rows) / _ep_dt:.0f} vram_MB={_vram}"
                  f"{_util}", flush=True)
        except Exception:
            pass

        model.eval()
        vsum, vn = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x, y = batch[0].to(device), batch[1].to(device)
                lm, mt = batch[5].to(device), batch[6].to(device)
                ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
                       if use_amp else torch.autocast(device_type="cpu", enabled=False))
                with ctx:
                    value, pf, pt = model(x, return_policy=True)
                    logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                        pf.size(0), 4096).masked_fill(~lm, -1e4 if use_amp else -1e9)
                    loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                        F.log_softmax(logits, dim=1), mt, reduction="batchmean"))
                vsum += float(loss.item()) * x.size(0)
                vn += x.size(0)
        train_avg = total / max(1, len(train_rows))
        val_avg = vsum / max(1, vn)
        print(f"[v10.4] epoch={epoch} train={train_avg:.6f} val={val_avg:.6f}",
              flush=True)
        if val_avg < best_metric:
            best_metric = val_avg
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        # §91 epoch probe (cheap, CPU): policy top1 + white split +
        # value-sign vs teacher + conversion calib on fixed subset.
        try:
            _pr = _epoch_probe(model, _probe_rows, device, _pconv)
            _probe_hist.append({"epoch": epoch, **_pr})
            print(f"[v10.4] probe ep{epoch}: top1={_pr['top1']} "
                  f"white={_pr['white_top1']} black={_pr['black_top1']} "
                  f"vsign={_pr['value_sign']} conv={_pr['conv_calib']}",
                  flush=True)
            if _white_baseline is None:
                _white_baseline = _pr["white_top1"]
            # §92 stop bad epoch direction: white collapse starting?
            if _pr["white_top1"] < _white_baseline - 0.05 and epoch >= 3:
                print(f"[v10.4] EARLY STOP: white_top1 {_pr['white_top1']} "
                      f"<< baseline {_white_baseline} (§92)", flush=True)
                break
        except Exception as _pe:
            print(f"[v10.4] probe failed: {_pe}", flush=True)
        # §94 keep top-3 epoch states (RAM; saved to candidates/ at end).
        try:
            _epoch_cands.append(
                (val_avg, epoch,
                 {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}))
            _epoch_cands.sort(key=lambda t: t[0])
            _epoch_cands = _epoch_cands[:3]
        except Exception:
            pass
        _JM.update_job_status(job["job_id"], None, completed=epoch,
                              progress=epoch / max(1, args.epochs))
        if is_shutdown_requested():
            print(f"[v10.4] interrupted at epoch {epoch}", flush=True)
            _JM.update_job_status(job["job_id"], "INTERRUPTED",
                                  completed=epoch, finished_at=time.time())
            return

    model.load_state_dict(best_state or model.state_dict())

    # §38 EMA report: raw-vs-EMA on the same val loader (documented,
    # selection stays on the configured metric; arena decides §131).
    ema_val = None
    if _use_ema and _ema_state is not None:
        try:
            _ema_model = build_gen_model("10M", device=device)
            _ema_model.load_state_dict(_ema_state, strict=False)
            _ema_model.eval()
            _es, _en = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    x, y = batch[0].to(device), batch[1].to(device)
                    lm, mt = batch[5].to(device), batch[6].to(device)
                    value, pf, pt = _ema_model(x, return_policy=True)
                    logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                        pf.size(0), 4096).masked_fill(~lm, -1e9)
                    loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                        F.log_softmax(logits, dim=1), mt,
                        reduction="batchmean"))
                    _es += float(loss.item()) * x.size(0)
                    _en += x.size(0)
            ema_val = _es / max(1, _en)
            print(f"[v10.4] EMA val={ema_val:.6f} vs raw best={best_metric:.6f}",
                  flush=True)
        except Exception as exc:
            print(f"[v10.4] EMA eval failed: {exc}", flush=True)

    hold_loss = None
    if hold_rows:
        model.eval()
        hs, hn = 0.0, 0
        with torch.no_grad():
            for batch in DataLoader(
                    V8Dataset(hold_rows, policy_convention=_pconv),
                    batch_size=bs):
                x, y = batch[0].to(device), batch[1].to(device)
                lm, mt = batch[5].to(device), batch[6].to(device)
                value, pf, pt = model(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                    pf.size(0), 4096).masked_fill(~lm, -1e9)
                loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                    F.log_softmax(logits, dim=1), mt, reduction="batchmean"))
                hs += float(loss.item()) * x.size(0)
                hn += x.size(0)
        hold_loss = hs / max(1, hn)
        print(f"[v10.4] holdout_loss={hold_loss:.6f} (never trained on)", flush=True)

    # §94 epoch candidates to disk (top-3 val) for micro-arena (§93).
    out = args.out or V10_4_PATH
    _cand_files = []
    try:
        _cdir = os.path.join(MODELS_DIR, "candidates")
        os.makedirs(_cdir, exist_ok=True)
        _tag = os.path.splitext(os.path.basename(out))[0]
        for _val, _ep, _st in _epoch_cands:
            _cf = os.path.join(_cdir, f"{_tag}_e{_ep}.pt")
            torch.save({"model_state_dict": _st, "version": "10.4",
                        "epoch": _ep, "val": _val,
                        "status": "EPOCH_CANDIDATE"}, _cf)
            _cand_files.append(_cf)
        print(f"[v10.4] epoch candidates: {_cand_files}", flush=True)
    except Exception as _ce:
        print(f"[v10.4] epoch-candidate save failed: {_ce}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    arch_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": "v10_10m_v10_4",
        # Explicit version stamp: capability/feature routing reads THIS,
        # never guesses from filenames (see engine/capabilities.py).
        "version": "10.4",
        "introduced_features": ["multi_agent_council", "conversion_mode",
                                "speculative_reply_search"],
        "inherited_features": ["deep_search", "strong_repetition_guard",
                               "adaptive_depth", "batched_leaf_eval"],
        "generation": "v10",
        "status": "EXPERIMENTAL",
        "params": params,
        "parameter_count": params,
        "architecture": "gen-v10",
        "model_config": cfg,
        "architecture_hash": arch_hash,
        "feature_dim": cfg["feature_dim"],
        "hidden1": cfg["hidden1"],
        "hidden2": cfg["hidden2"],
        "policy_dim": cfg["policy_dim"],
        "epoch": args.epochs,
        "best_epoch": best_epoch,
        "optimizer": "AdamW",
        "learning_rate": args.lr,
        "training_seed": args.seed,
        "training": "finetune_v10_3_plus_hard",
        "dataset_id": prov["dataset_id"],
        "dataset_version": args.dataset_id,
        "dataset_hash": prov["hash"],
        "dataset_size": prov["size"],
        "dataset_unique": prov["unique_positions"],
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "holdout_size": len(hold_rows),
        "teacher": args.teacher,
        "validation_loss": best_metric,
        "best_selection_loss": best_metric,
        "holdout_loss": hold_loss,
        "parent_model": os.path.basename(args.init_from),
        "parent_hash": sha256_file(args.init_from),
        "distilled": False,
        "job_id": job["job_id"],
        # §18 coordinate-system metadata (engine routing reads THIS).
        # V10.4-a01 keeps the legacy convention for a clean A/B baseline;
        # stm_aligned_policy_v2 attempts flip this flag AND the dataset
        # targets AND inference mapping as one coherent fix (§89).
        "policy_coordinate_system": getattr(
            args, "policy_convention", "legacy_raw_policy"),
        "feature_coordinate_system": "stm_mirrored_v1",
        "value_pov": "stm",
        "loss_profile": _profile,
        "loss_weights": LW,
        "epoch_probe": _probe_hist,
        "epoch_candidates": _cand_files,
        "hypothesis": getattr(args, "hypothesis", ""),
        "ema_val": ema_val,
        "compute": {
            "optimizer_steps": _opt_steps,
            "positions_processed": _pos_processed,
            "wall_s": round(time.time() - _train_t0, 1),
            "gpu_hours": round((time.time() - _train_t0) / 3600.0, 4),
            # ESTIMATED: 6 flops/param/sample-step (fwd 2P + bwd 4P).
            "est_train_tflops": round(
                6.0 * params * _pos_processed / 1e12, 2),
        },
    }
    tmp = out + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out)
    payload["checkpoint_hash"] = sha256_file(out)
    print(f"[v10.4] saved EXPERIMENTAL {out} params={params} "
          f"ckpt={payload['checkpoint_hash'][:16]}...", flush=True)
    print("[v10.4] NOT promoted: needs V10.4>=70% wins vs V10.3 gate first "
          "(tools.legacy.tools_gate_v10_4).", flush=True)
    _JM.mark_complete(job["job_id"])


if __name__ == "__main__":
    try:
        from telemetry import start_session, report_stage
        start_session("training/train_v10_4.py")
        report_stage("training_started", "training", component="training/train_v10_4.py")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", default=V10_3_PATH)
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--hard-data", default=None,
                    help="extra hard-mined rows to mix in (dedup by FEN)")
    ap.add_argument("--out", default=V10_4_PATH)
    ap.add_argument("--positions", type=int, default=4000)
    ap.add_argument("--teacher-depth", type=int, default=6)
    ap.add_argument("--teacher-time", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1044)
    ap.add_argument("--policy-convention", default="legacy_raw_policy",
                    choices=("legacy_raw_policy", "stm_aligned_policy_v2"),
                    help="policy coordinate convention for targets+checkpoint (§15-19)")
    ap.add_argument("--loss-profile", default="a01",
                    choices=("a01", "value_focus", "policy_recover",
                             "rank_focus"),
                    help="a01=original weights (conv-dominated trunk); "
                         "value_focus=rebalanced for value/WDL/mate "
                         "(grad-audit driven, §35-37); "
                         "policy_recover=a02-followup: keep value gains, "
                         "restore policy (white attack weakness)")
    ap.add_argument("--ema", action="store_true",
                    help="maintain EMA shadow (decay 0.999) and report "
                         "raw-vs-EMA (§38)")
    ap.add_argument("--hypothesis", default="",
                    help="WHY THIS ATTEMPT EXISTS (recorded, §245)")
    ap.add_argument("--dataset-id", default="v10.4-001")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--data-workers", type=int, default=0)
    train(ap.parse_args())
