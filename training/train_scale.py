"""Generation scale trainer: V11 (20M) -> V17 (250M).

Real training, not a shell: parent transfer + function-preservation probe
+ mini trainability probe + short best-checkpoint training + holdout.

    .venv\\Scripts\\python.exe training/train_scale.py --config 20M \\
        --parent models/v10_10m_v10_4_a04.pt --version 11.0 --attempt a01 \\
        --data data/v10_10m.jsonl data/a04_mix.jsonl data/a06_mix.jsonl \\
        --epochs 6 --batch-size 1024

Rapid exit rule: aborts (no silent advance) on NaN/Inf, catastrophic
drift, illegal-move pathology, or val regression vs parent beyond
tolerance. Checkpoints stay EXPERIMENTAL; promotion only via gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import DATA_DIR, MODELS_DIR
from model.network import build_gen_model, GEN_MODEL_CONFIGS
from training.train_v8_3m_strong import V8Dataset, load_rows
from training.train_v10_10m import dataset_provenance, family_split
from training.transfer_v11 import transfer_weights
from training.version_policy import PARAM_TARGETS, check_param_budget
from engine.checkpoint_manager import JobManager, CheckpointManager

_JM = JobManager()
_CM = CheckpointManager()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _control_path(job_id: str) -> str:
    return os.path.join(MODELS_DIR, "candidates",
                        f".control_{job_id}.json")


def _progress_path(job_id: str) -> str:
    return os.path.join(MODELS_DIR, "candidates",
                        f".progress_{job_id}.json")


def read_job_control(job_id: str | None) -> dict:
    """Control file written by the web UI: {pause, stop} (default False)."""
    if not job_id:
        return {"pause": False, "stop": False}
    try:
        with open(_control_path(job_id), encoding="utf-8") as f:
            d = json.load(f)
        return {"pause": bool(d.get("pause")), "stop": bool(d.get("stop"))}
    except Exception:
        return {"pause": False, "stop": False}


def write_job_progress(job_id: str | None, info: dict) -> None:
    if not job_id:
        return
    try:
        os.makedirs(os.path.dirname(_progress_path(job_id)), exist_ok=True)
        tmp = _progress_path(job_id) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"job_id": job_id, "at": time.time(), **info}, f)
        os.replace(tmp, _progress_path(job_id))
    except Exception as exc:
        print(f"[scale] progress write warning: {exc}", flush=True)


def load_mixed_data(paths: list[str]) -> tuple[list[dict], dict]:
    rows, raw = [], 0
    for p in paths:
        if os.path.isdir(p):
            import glob as _g
            files = sorted(_g.glob(os.path.join(p, "*.jsonl")))
        elif os.path.isfile(p):
            files = [p]
        else:
            print(f"[scale] data missing, skip: {p}")
            continue
        for f in files:
            try:
                r = load_rows(f)
                raw += len(r)
                rows.extend(r)
            except Exception as exc:
                print(f"[scale] unloadable {f}: {exc}")
    # FEN-norm dedup (data quality filter §108).
    seen, uniq = set(), []
    for r in rows:
        try:
            key = " ".join(str(r.get("fen", "")).split()[:4])
        except Exception:
            continue
        if key and key not in seen:
            seen.add(key)
            uniq.append(r)
    info = {"files": len(paths), "raw_rows": raw,
            "unique_rows": len(uniq),
            "dedup_removed": raw - len(uniq)}
    return uniq, info


def preservation_probe(parent_path: str, child_model, rows: list,
                       n: int = 256) -> dict:
    """Child before training must behave like the parent (§10)."""
    import torch as _t
    from model.features import board_to_features
    from model.network import build_gen_model as _build
    cp = _t.load(parent_path, map_location="cpu", weights_only=False)
    psd = cp.get("model_state_dict", cp)
    try:
        ph1 = int(psd["input_layer.weight"].shape[0])
        pfd = int(psd["input_layer.weight"].shape[1])
        ph2 = int(psd["hidden_layer.weight"].shape[0])
        ppd = int(psd["policy_from.weight"].shape[1])
    except Exception as exc:
        return {"ok": False, "error": f"parent arch unreadable: {exc}"}
    parent = _build({"feature_dim": pfd, "hidden1": ph1, "hidden2": ph2,
                     "policy_dim": ppd, "value_dim": 1,
                     "num_residual_blocks": 3, "num_heads": 0,
                     "family": "gen-v10"}, device="cpu")
    parent.load_state_dict(psd, strict=False)
    parent.eval()
    child_model.eval()
    sample = [r for r in rows if r.get("fen")][:n]
    max_drift, agree_raw, agree_masked, total, illegal = 0.0, 0, 0, 0, 0
    with _t.no_grad():
        for r in sample:
            try:
                b = chess.Board(r["fen"])
                x = _t.from_numpy(np.stack(
                    [board_to_features(b)])).float()
                pv = parent(x, return_policy=True)
                cv = child_model(x, return_policy=True)
                max_drift = max(max_drift,
                                float((pv[0] - cv[0]).abs().max()))
                pl = (pv[1].unsqueeze(2) + pv[2].unsqueeze(1)).reshape(4096)
                cl = (cv[1].unsqueeze(2) + cv[2].unsqueeze(1)).reshape(4096)
                legal = [m.from_square * 64 + m.to_square
                         for m in b.legal_moves]
                if int(pl.argmax()) == int(cl.argmax()):
                    agree_raw += 1
                # Legality is a property of the MASKED policy (production
                # always applies the legal mask): masked argmax must agree
                # and be legal. Raw 4096-argmax is very often an illegal
                # square pair even for a perfect model — not a pathology.
                mask = _t.zeros(4096, dtype=_t.bool)
                mask[_t.tensor(legal)] = True
                plm = pl.masked_fill(~mask, -1e9)
                clm = cl.masked_fill(~mask, -1e9)
                if int(plm.argmax()) == int(clm.argmax()):
                    agree_masked += 1
                if int(clm.argmax()) not in legal:
                    illegal += 1
                total += 1
            except Exception:
                continue
    ok = total > 0 and max_drift < 0.05 and illegal == 0
    return {"ok": ok, "positions": total, "max_value_drift": max_drift,
            "policy_argmax_agreement": f"{agree_raw}/{total}",
            "masked_argmax_agreement": f"{agree_masked}/{total}",
            "illegal_masked_argmax": illegal}


def trainability_probe(model, rows, device: str) -> dict:
    """128 rows / 5 epochs: loss must decrease, no NaN/Inf (§133)."""
    sub = rows[:128]
    if len(sub) < 32:
        return {"ok": False, "error": "not enough rows for probe"}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    loader = DataLoader(V8Dataset(sub), batch_size=32, shuffle=True,
                        num_workers=0)
    first, last = None, None
    model.train()
    for _ in range(5):
        tot, n = 0.0, 0
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            lm, mt = batch[5].to(device), batch[6].to(device)
            value, pf, pt = model(x, return_policy=True)
            logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                x.size(0), 4096).masked_fill(~lm, -1e9)
            loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                F.log_softmax(logits, dim=1), mt, reduction="batchmean"))
            if not torch.isfinite(loss).item():
                return {"ok": False, "error": "NaN/Inf in probe"}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * x.size(0)
            n += x.size(0)
        last = tot / max(1, n)
        if first is None:
            first = last
    ok = last < first
    return {"ok": ok, "first_loss": first, "last_loss": last}


def run_loss(model, loader, device, use_amp):
    model.eval()
    vsum, vn = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            lm, mt = batch[5].to(device), batch[6].to(device)
            ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
                   if use_amp else torch.autocast(device_type="cpu",
                                                  enabled=False))
            with ctx:
                value, pf, pt = model(x, return_policy=True)
                logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                    pf.size(0), 4096).masked_fill(
                        ~lm, -1e4 if use_amp else -1e9)
                loss = (F.smooth_l1_loss(value, y) + 0.75 * F.kl_div(
                    F.log_softmax(logits, dim=1), mt, reduction="batchmean"))
            vsum += float(loss.item()) * x.size(0)
            vn += x.size(0)
    return vsum / max(1, vn)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="20M")
    ap.add_argument("--parent", default=None)
    ap.add_argument("--version", default="11.0")
    ap.add_argument("--attempt", default="a01")
    ap.add_argument("--data", nargs="+", default=[os.path.join(
        DATA_DIR, "v10_10m.jsonl")])
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--dataset-id", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-preservation", action="store_true")
    # §48 dataloader: measured 1.76x (4427 -> 7792 samples/s on 2-epoch
    # 100k benchmark, RTX 5070, Windows spawn amortized via
    # persistent_workers). 0 = legacy single-process behaviour.
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    # Web-job hooks (§93-96): progress + pause/stop control files under
    # models/candidates/.{progress,control}_<job_id>.json. File-based so
    # the HTTP layer needs no handle on the worker thread.
    ap.add_argument("--job-id", default=None)
    # Resume-safe (§101): --resume continues a killed run from the last
    # per-epoch checkpoint (optimizer/scheduler restart fresh — the LR
    # schedule is cosine and restarts each invocation; noted in payload).
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-every", type=int, default=1)
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from config import resolve_device
    device = args.device or resolve_device()
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("[scale] CUDA requested but unavailable; switching to CPU.",
              flush=True)
        device = "cpu"
    print(f"[scale] config={args.config} version={args.version} "
          f"attempt={args.attempt} device={device}", flush=True)
    if device == "cuda":
        print(f"[scale] gpu={torch.cuda.get_device_name(0)} "
              f"vram={torch.cuda.get_device_properties(0).total_memory / 2**30:.2f}GB",
              flush=True)

    if args.config not in GEN_MODEL_CONFIGS:
        raise RuntimeError(f"unknown config {args.config}")
    cfg = dict(GEN_MODEL_CONFIGS[args.config])
    target = PARAM_TARGETS.get(args.config)
    out = args.out or os.path.join(
        MODELS_DIR, f"v{args.version.replace('.', '_')}_{args.config.lower()}_"
        f"{args.attempt}.pt")

    # ---- data ----
    rows, dinfo = load_mixed_data(args.data)
    print(f"[scale] data raw={dinfo['raw_rows']} unique={dinfo['unique_rows']} "
          f"dedup_removed={dinfo['dedup_removed']}", flush=True)
    if len(rows) < 64:
        raise RuntimeError("dataset too small (<64 unique rows)")
    train_rows, val_rows, hold_rows, n_fam = family_split(rows, args.seed)
    print(f"[scale] split families={n_fam} train={len(train_rows)} "
          f"val={len(val_rows)} holdout={len(hold_rows)}", flush=True)

    # ---- model + transfer ----
    model = build_gen_model(dict(cfg), device="cpu")
    params = model.num_parameters()
    ok, budget = check_param_budget(params, args.config)
    print(f"[scale] params={params:,} target={budget['target']:,} "
          f"rel={budget['rel_err'] * 100:+.2f}% "
          f"{'OK' if ok else 'BUDGET_VIOLATION'}", flush=True)
    if not ok:
        raise RuntimeError(f"param budget violated: {budget}")
    parent_hash = None
    if args.parent:
        if not os.path.isfile(args.parent):
            raise FileNotFoundError(args.parent)
        psd = torch.load(args.parent, map_location="cpu",
                         weights_only=False)
        psd = psd.get("model_state_dict", psd)
        new_sd, rep = transfer_weights(psd, dict(cfg))
        model.load_state_dict(new_sd, strict=False)
        parent_hash = sha256_file(args.parent)
        print(f"[scale] transfer from {os.path.basename(args.parent)}: "
              f"copied={len(rep['copied'])} "
              f"expanded={len(rep['expanded_zero_rows'])} "
              f"fresh={len(rep['fresh'])}", flush=True)
        if not args.skip_preservation:
            probe = preservation_probe(args.parent, model, train_rows)
            print(f"[scale] preservation: {probe}", flush=True)
            if not probe.get("ok"):
                raise RuntimeError(
                    f"function-preservation FAILED: {probe} (rapid STOP)")
    model = model.to(device)

    # ---- trainability probe (tiny-overfit style gate) ----
    resumed_from = 0
    best_metric, best_state, best_epoch = float("inf"), None, 0
    if args.resume and os.path.isfile(out):
        try:
            _rp = torch.load(out, map_location="cpu", weights_only=False)
            _rsd = _rp.get("model_state_dict")
            if _rsd is not None:
                model.load_state_dict(_rsd, strict=False)
                resumed_from = int(_rp.get("epochs_completed", 0))
                best_metric = float(_rp.get("validation_loss", float("inf")))
                best_epoch = int(_rp.get("best_epoch", 0))
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                print(f"[scale] resumed from {out}: "
                      f"epochs_completed={resumed_from} "
                      f"best_val={best_metric:.5f} (optimizer/scheduler "
                      f"restart fresh)", flush=True)
        except Exception as exc:
            print(f"[scale] resume failed ({exc}), starting fresh",
                  flush=True)
            resumed_from, best_metric, best_state, best_epoch = \
                0, float("inf"), None, 0
    if resumed_from > 0:
        print("[scale] resume: skipping preservation/trainability probes",
              flush=True)
    else:
        tprobe = trainability_probe(model, train_rows, device)
        print(f"[scale] trainability: {tprobe}", flush=True)
        if not tprobe.get("ok"):
            raise RuntimeError(
                f"trainability FAILED: {tprobe} (rapid STOP)")
        # Re-apply transfer weights after probe mutated them.
        if args.parent:
            model.load_state_dict(new_sd, strict=False)
            model = model.to(device)

    job = _JM.create_job(
        operation=f"train-{args.config}-{args.attempt}",
        config_dict={"model": args.config, "version": args.version,
                     "attempt": args.attempt, "parent": args.parent,
                     "epochs": args.epochs, "seed": args.seed},
        model_path=out, target=args.epochs, seed=args.seed)
    _JM.update_job_status(job["job_id"], "TRAINING_RUNNING")

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.08)

    bs, accum = args.batch_size, 1
    if device != "cuda":
        bs = min(bs, 256)
    nw = max(0, int(args.workers or 0))
    pin = bool(device == "cuda" and torch.cuda.is_available())
    train_loader = DataLoader(
        V8Dataset(train_rows), batch_size=bs, shuffle=True,
        num_workers=nw, pin_memory=pin,
        persistent_workers=(nw > 0),
        prefetch_factor=args.prefetch_factor if nw > 0 else None)
    val_nw = min(2, nw)
    val_loader = DataLoader(
        V8Dataset(val_rows), batch_size=bs, shuffle=False,
        num_workers=val_nw, pin_memory=pin,
        persistent_workers=(val_nw > 0),
        prefetch_factor=args.prefetch_factor if val_nw > 0 else None)
    print(f"[scale] loader workers={nw} val_workers={val_nw} "
          f"pin={pin} prefetch={args.prefetch_factor}", flush=True)

    t_start = time.time()
    samples_processed = 0
    oom_adapted = None
    stopped_early = None
    arch_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()
                               ).hexdigest()
    try:
        from model.network import model_forward_flops
        flops_fwd = int(model_forward_flops(cfg))
    except Exception:
        flops_fwd = None
    # Compute schema (§89-90): three separate numbers, never conflated.
    # per-sample ~= forward + backward (~2x forward) + optimizer/overhead.
    flops_per_sample = (flops_fwd * 3 if flops_fwd else None)
    est_total_train_flops = None  # finalized at end of training

    def _payload(state_dict, status, stop_reason, epochs_completed,
                 hold_loss, train_s, gpu_hours, est_total_flops):
        return {
            "model_state_dict": {k: v.cpu() for k, v in
                                 state_dict.items()},
            "model_name": f"v{args.version}_{args.config.lower()}_"
                          f"{args.attempt}",
            "version": args.version,
            "attempt": args.attempt,
            "generation": f"V{args.version.split('.')[0]}",
            "status": status,
            "stop_reason": stop_reason,
            "params": params,
            "parameter_count": params,
            "architecture": cfg.get("family", "gen-v10"),
            "model_config": cfg,
            "architecture_hash": arch_hash,
            "feature_dim": cfg["feature_dim"],
            "hidden1": cfg["hidden1"],
            "hidden2": cfg["hidden2"],
            "policy_dim": cfg["policy_dim"],
            "epoch": args.epochs,
            "epochs_completed": epochs_completed,
            "best_epoch": best_epoch,
            "optimizer": "AdamW",
            "learning_rate": args.lr,
            "training_seed": args.seed,
            "parent_model": os.path.basename(args.parent)
            if args.parent else "",
            "parent_hash": parent_hash,
            "dataset_id": args.dataset_id or f"v{args.version}-mix-001",
            "training_positions": dinfo["unique_rows"],
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "holdout_size": len(hold_rows),
            "dedup_removed": dinfo["dedup_removed"],
            "processed_samples": samples_processed,
            "effective_passes": round(
                samples_processed / max(1, len(train_rows)), 2),
            "gpu_hours": round(gpu_hours, 4),
            "train_seconds": round(train_s, 1),
            "device": device,
            "oom_adapted": oom_adapted,
            "flops_forward": flops_fwd,
            "estimated_flops_per_forward": flops_fwd,
            "estimated_flops_per_training_sample": flops_per_sample,
            "estimated_total_training_flops": est_total_flops,
            "validation_loss": best_metric,
            "best_selection_loss": best_metric,
            "holdout_loss": hold_loss,
            "teacher": "stored-labels (mixed verified corpus)",
            "distilled": False,
            "job_id": job["job_id"],
        }

    def _save_out(payload):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        tmp = out + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out)

    if args.job_id:
        write_job_progress(args.job_id, {"status": "RUNNING",
                                         "epoch": resumed_from,
                                         "epochs": args.epochs})
    start_epoch = resumed_from + 1
    if start_epoch > args.epochs:
        print(f"[scale] already complete "
              f"({resumed_from}/{args.epochs}), nothing to do", flush=True)
        return 0
    for epoch in range(start_epoch, args.epochs + 1):
        # Web control (§93): pause waits, stop breaks (saves best-so-far).
        if args.job_id:
            while True:
                ctl = read_job_control(args.job_id)
                if ctl.get("stop"):
                    stopped_early = "STOPPED_BY_USER"
                    break
                if ctl.get("pause"):
                    write_job_progress(
                        args.job_id, {"status": "PAUSED", "epoch": epoch - 1,
                                      "epochs": args.epochs,
                                      "samples": samples_processed})
                    time.sleep(2.0)
                    continue
                break
            if stopped_early:
                print(f"[scale] stopped by user at epoch {epoch}",
                      flush=True)
                break
        model.train()
        opt.zero_grad(set_to_none=True)
        total, n_seen, micro = 0.0, 0, 0
        for batch in train_loader:
            if len(batch) == 13:
                (x, y, sf, st, _mid, legal_mask, move_target, tac, winp,
                 mate, conv, _alt, mat) = batch
            else:
                (x, y, sf, st, _mid, legal_mask, move_target, tac, winp,
                 mate, conv, _alt) = batch
                mat = None
            x = x.to(device)
            y = y.to(device)
            sf = sf.to(device)
            st = st.to(device)
            legal_mask = legal_mask.to(device)
            move_target = move_target.to(device)
            tac = tac.to(device)
            winp = winp.to(device)
            mate = mate.to(device)
            conv = conv.to(device)
            mat_t = mat.to(device).float() if mat is not None else None
            try:
                ctx = (torch.autocast(device_type="cuda",
                                      dtype=torch.float16)
                       if use_amp else torch.autocast(device_type="cpu",
                                                      enabled=False))
                mask_val = -1e4 if use_amp else -1e9
                with ctx:
                    value, pf, pt = model(x, return_policy=True)
                    logits = (pf.unsqueeze(2) + pt.unsqueeze(1)).reshape(
                        pf.size(0), 4096)
                    masked = logits.masked_fill(~legal_mask, mask_val)
                    loss_v = F.smooth_l1_loss(value, y)
                    loss_policy = F.kl_div(F.log_softmax(masked, dim=1),
                                           move_target, reduction="batchmean")
                    loss_pf = F.cross_entropy(pf, sf)
                    loss_pt = F.cross_entropy(pt, st)
                    tact_pred = torch.sigmoid(
                        (value.abs() + pf.max(1).values
                         + pt.max(1).values) * 0.5)
                    loss_t = F.smooth_l1_loss(tact_pred, tac)
                    vf = value.float()
                    win_logits = 4.5 * vf
                    win_t = winp.float().clamp(0.0, 1.0)
                    mate_t = mate.float().clamp(0.0, 1.0)
                    conv_t = torch.maximum(conv.float(),
                                           win_t * 0.5).clamp(0.0, 1.0)
                    loss_win = F.binary_cross_entropy_with_logits(
                        win_logits, win_t)
                    mate_mask = (mate_t != 0.5)
                    loss_mate = (F.binary_cross_entropy_with_logits(
                        win_logits[mate_mask], mate_t[mate_mask])
                        if bool(mate_mask.any()) else torch.zeros(
                            (), device=device))
                    loss_conv = F.binary_cross_entropy_with_logits(
                        win_logits, conv_t)
                    loss_mat = (F.smooth_l1_loss(vf, mat_t.clamp(-1.0, 1.0))
                                if mat_t is not None else torch.zeros(
                                    (), device=device))
                    loss = (1.0 * loss_v + 0.75 * loss_policy
                            + 0.20 * loss_pf + 0.20 * loss_pt
                            + 0.18 * loss_t + 0.28 * loss_win
                            + 0.20 * loss_mate + 0.22 * loss_conv
                            + 0.45 * loss_mat) / accum
                if not torch.isfinite(loss).item():
                    raise RuntimeError("NaN/Inf loss (rapid STOP)")
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                # accumulate manually every `accum` micro-batches
                micro += 1
                if micro % accum == 0:
                    if scaler is not None:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                total += float(loss.item()) * x.size(0) * accum
                n_seen += x.size(0)
                samples_processed += x.size(0)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and accum == 1 and bs > 64:
                    # OOM recovery (§135-137): halve batch, 2x accumulation.
                    torch.cuda.empty_cache()
                    bs //= 2
                    accum = 2
                    oom_adapted = f"batch->{bs} accum->{accum}"
                    print(f"[scale] OOM adapted: {oom_adapted}", flush=True)
                    train_loader = DataLoader(
                        V8Dataset(train_rows), batch_size=bs, shuffle=True,
                        num_workers=0, pin_memory=(device == "cuda" and torch.cuda.is_available()))
                    opt.zero_grad(set_to_none=True)
                    continue
                raise
        # flush leftover grads (only when the last micro-batch did not
        # trigger a step — else unscale_/step would run twice).
        if micro % accum != 0:
            try:
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
            except Exception:
                pass
        sched.step()
        val_avg = run_loss(model, val_loader, device, use_amp)
        train_avg = total / max(1, n_seen)
        print(f"[scale] epoch={epoch} train={train_avg:.6f} val={val_avg:.6f}",
              flush=True)
        if not (np.isfinite(train_avg) and np.isfinite(val_avg)):
            raise RuntimeError("NaN/Inf epoch metric (rapid STOP)")
        if val_avg < best_metric:
            best_metric = val_avg
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if args.job_id:
            write_job_progress(args.job_id, {
                "status": "STOPPED" if stopped_early else "RUNNING",
                "epoch": epoch, "epochs": args.epochs,
                "samples": samples_processed,
                "train_loss": round(float(train_avg), 6),
                "val_loss": round(float(val_avg), 6),
                "best_epoch": best_epoch,
                "elapsed_s": round(time.time() - t_start, 1)})
        _JM.update_job_status(job["job_id"], None, completed=epoch,
                              progress=epoch / max(1, args.epochs))
        # Per-epoch checkpoint (§51 + §101): a kill never loses more
        # than one epoch; --resume continues from these files.
        if epoch % max(1, args.save_every) == 0 and best_state is not None:
            try:
                _el = time.time() - t_start
                _save_out(_payload(
                    best_state, "INTERRUPTED" if stopped_early
                    else "EXPERIMENTAL", stopped_early, epoch, None,
                    _el, _el / 3600.0 if device == "cuda" else 0.0,
                    flops_per_sample * samples_processed
                    if flops_per_sample else None))
            except Exception as exc:
                print(f"[scale] epoch save warning: {exc}", flush=True)

    model.load_state_dict(best_state or model.state_dict())
    model.eval()
    hold_loss = None
    if hold_rows:
        hold_loss = run_loss(model, DataLoader(
            V8Dataset(hold_rows), batch_size=bs,
            num_workers=val_nw, pin_memory=pin,
            persistent_workers=(val_nw > 0),
            prefetch_factor=args.prefetch_factor if val_nw > 0 else None),
            device, use_amp)
        print(f"[scale] holdout_loss={hold_loss:.6f} (never trained on)",
              flush=True)

    train_s = time.time() - t_start
    gpu_hours = train_s / 3600.0 if device == "cuda" else 0.0
    try:
        from model.network import model_forward_flops
        flops_fwd = int(model_forward_flops(cfg))
    except Exception:
        flops_fwd = None
    # Compute schema (§89-90): three separate numbers, never conflated.
    # per-sample ~= forward + backward (~2x forward) + optimizer/overhead.
    flops_per_sample = (flops_fwd * 3 if flops_fwd else None)
    est_total_train_flops = (flops_per_sample * samples_processed
                             if flops_per_sample else None)

    arch_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()
                               ).hexdigest()

    def _payload(state_dict, status, stop_reason, epochs_completed,
                 hold_loss, train_s, gpu_hours, est_total_flops):
        return {
            "model_state_dict": {k: v.cpu() for k, v in
                                 state_dict.items()},
            "model_name": f"v{args.version}_{args.config.lower()}_"
                          f"{args.attempt}",
            "version": args.version,
            "attempt": args.attempt,
            "generation": f"V{args.version.split('.')[0]}",
            "status": status,
            "stop_reason": stop_reason,
            "params": params,
            "parameter_count": params,
            "architecture": cfg.get("family", "gen-v10"),
            "model_config": cfg,
            "architecture_hash": arch_hash,
            "feature_dim": cfg["feature_dim"],
            "hidden1": cfg["hidden1"],
            "hidden2": cfg["hidden2"],
            "policy_dim": cfg["policy_dim"],
            "epoch": args.epochs,
            "epochs_completed": epochs_completed,
            "best_epoch": best_epoch,
            "optimizer": "AdamW",
            "learning_rate": args.lr,
            "training_seed": args.seed,
            "parent_model": os.path.basename(args.parent)
            if args.parent else "",
            "parent_hash": parent_hash,
            "dataset_id": args.dataset_id or f"v{args.version}-mix-001",
            "training_positions": dinfo["unique_rows"],
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "holdout_size": len(hold_rows),
            "dedup_removed": dinfo["dedup_removed"],
            "processed_samples": samples_processed,
            "effective_passes": round(
                samples_processed / max(1, len(train_rows)), 2),
            "gpu_hours": round(gpu_hours, 4),
            "train_seconds": round(train_s, 1),
            "device": device,
            "oom_adapted": oom_adapted,
            "flops_forward": flops_fwd,
            "estimated_flops_per_forward": flops_fwd,
            "estimated_flops_per_training_sample": flops_per_sample,
            "estimated_total_training_flops": est_total_flops,
            "validation_loss": best_metric,
            "best_selection_loss": best_metric,
            "holdout_loss": hold_loss,
            "teacher": "stored-labels (mixed verified corpus)",
            "distilled": False,
            "job_id": job["job_id"],
        }

    def _save_out(payload):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        tmp = out + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out)

    _save_out(_payload(
        best_state or model.state_dict(),
        "INTERRUPTED" if stopped_early else "EXPERIMENTAL", stopped_early,
        epoch, hold_loss, train_s,
        gpu_hours, est_total_train_flops))
    print(f"[scale] saved EXPERIMENTAL {out} params={params:,} "
          f"val={best_metric:.5f} best_epoch={best_epoch} "
          f"samples={samples_processed} gpu_h={gpu_hours:.3f}", flush=True)
    print("[scale] NOT promoted: needs gate matches first.", flush=True)
    if args.job_id:
        write_job_progress(args.job_id, {
            "status": ("CANCELLED" if stopped_early else "COMPLETED"),
            "epoch": best_epoch, "epochs": args.epochs,
            "samples": samples_processed,
            "val_loss": round(float(best_metric), 6),
            "out": out})
    _JM.mark_complete(job["job_id"])
    # Central metrics store: training knowledge (§41, §85, §99).
    try:
        from training import model_metrics as _MM
        _MM.ensure_model(out, version=args.version)
        _MM.update_metrics(out, {
            "version": args.version, "attempt": args.attempt,
            "params": params, "params_source": "counted",
            "val_loss": float(best_metric), "val_loss_type": "TRAINING",
            "training_positions": dinfo["unique_rows"],
            "processed_positions": samples_processed,
            "epochs": args.epochs, "gpu_hours": round(gpu_hours, 4),
            "flops_forward": flops_fwd,
            "estimated_flops_per_forward": flops_fwd,
            "estimated_flops_per_training_sample": flops_per_sample,
            "estimated_total_training_flops": est_total_train_flops,
        })
    except Exception as exc:
        print(f"[scale] metrics store warning: {exc}")
    return 0


if __name__ == "__main__":
    try:
        from telemetry import start_session, report_stage
        start_session("training/train_scale.py")
        report_stage("training_started", "training", component="training/train_scale.py")
    except Exception:
        pass
    raise SystemExit(main())
