"""V10 generation training (~10M, from scratch).

New generation, NOT a V8 fine-tune: builds GenChessNNUE('10M') with random
weights and trains the full capacity on teacher/search targets.

Reuses the PROVEN V8 pipeline pieces (KEEP):
  STM handling, legal-move 4096 pipeline, gap-weighted soft policy targets,
  material-blended value, mate-sign fix, FEN-family leakage-safe split,
  holdout reporting, candidate-NOT-champion discipline.
Improves (IMPROVE): policy capacity (256-dim), representation (3400/1024),
  dataset provenance (id/hash/teacher recorded in every checkpoint).

Full-scale targets from the V10 prompt (~1M positions, 8-phase curriculum)
need a GPU; defaults here are the CPU-honest PHASE 1 Foundation slice.
Scale up via --positions/--epochs on a GPU box; provenance records it.

Usage:
  python training/train_v10_10m.py --positions 4000 --epochs 8
  python training/train_v10_10m.py --positions 1000000 --epochs 30 --teacher-depth 12 --teacher-time 250  # GPU
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATA_DIR, MODELS_DIR, resolve_device
from engine.fast_evaluate import FastNNUEEvaluator
from engine.checkpoint_manager import (
    JobManager, CheckpointManager,
    is_shutdown_requested,
)
from model.network import build_gen_model, GEN_MODEL_CONFIGS, V10_MODEL_CONFIG
from training.train_v8_3m_strong import (
    V8Dataset, generate_rows, save_rows, load_rows,
)

MODEL_PATH = os.path.join(MODELS_DIR, "v10_10m_experimental.pt")
DATA_PATH = os.path.join(DATA_DIR, "v10_10m.jsonl")
V8_PATH = os.path.join(MODELS_DIR, "v8_3m_strong.pt")

_JM = JobManager()
_CM = CheckpointManager()


def sha256_file(path, limit_mb=2048):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dataset_provenance(data_path, teacher_path, teacher_depth, teacher_time,
                       dataset_id):
    """Provenance record (§11): id/source/size/unique/hash/method/teacher."""
    n_rows, fens = 0, set()
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_rows += 1
            try:
                fens.add(json.loads(line)["fen"])
            except Exception:
                pass
    return {
        "dataset_id": dataset_id,
        "source": os.path.basename(data_path),
        "size": n_rows,
        "unique_positions": len(fens),
        "hash": sha256_file(data_path),
        "generation_method": "teacher_search_labels",
        "teacher": os.path.basename(teacher_path),
        "teacher_depth": teacher_depth,
        "teacher_time": teacher_time,
        "quality_status": "TRUSTED" if n_rows > 0 else "REJECTED",
    }


def family_split(rows, seed=42):
    """Leakage-safe split (§12): FEN-family -> train 80 / val 10 / holdout 10."""
    rng = random.Random(seed)

    def _key(r):
        return " ".join(r.get("fen", "").split()[:4])

    fams = {}
    for r in rows:
        fams.setdefault(_key(r), []).append(r)
    items = list(fams.values())
    rng.shuffle(items)
    n = len(items)
    n_train = max(1, int(n * 0.80))
    n_val = max(1, int(n * 0.10))
    train = [r for fam in items[:n_train] for r in fam]
    val = [r for fam in items[n_train:n_train + n_val] for r in fam]
    hold = [r for fam in items[n_train + n_val:] for r in fam]
    return train, val, hold, n


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device()

    if not os.path.isfile(args.teacher):
        raise FileNotFoundError(f"Teacher not found: {args.teacher}")
    if os.path.abspath(args.teacher) == os.path.abspath(MODEL_PATH):
        raise RuntimeError("Teacher must not be the V10 file itself.")
    # V8 is the immutable baseline: never overwrite it.
    if os.path.abspath(args.out or MODEL_PATH) == os.path.abspath(V8_PATH):
        raise RuntimeError("Refusing to overwrite v8_3m_strong.pt (baseline).")

    job = _JM.create_job(
        operation="train-v10",
        config_dict={"model": "v10_10m", "positions": args.positions,
                     "teacher": args.teacher, "epochs": args.epochs,
                     "seed": args.seed},
        model_path=MODEL_PATH, target=args.epochs, seed=args.seed)
    if job["status"] == "COMPLETE":
        print("[v10] job already COMPLETE")
        return
    _JM.update_job_status(job["job_id"], "TRAINING_RUNNING")

    print(f"[v10] device={device} teacher={args.teacher}", flush=True)
    teacher = FastNNUEEvaluator(args.teacher)

    # ---- dataset (regenerate or reuse, never silently tiny) ----
    rows = [] if args.regenerate or not os.path.isfile(args.data) else load_rows(args.data)
    if len(rows) < max(32, min(args.positions, 256)):
        print(f"[v10] generating {args.positions} positions ...", flush=True)
        rows = generate_rows(args.positions, teacher, args.teacher_depth,
                             args.teacher_time, args.data_workers)
        if len(rows) < 2:
            raise RuntimeError("V10 dataset generation failed (<2 rows).")
        save_rows(rows, args.data)
    prov = dataset_provenance(args.data, args.teacher, args.teacher_depth,
                              args.teacher_time, args.dataset_id)
    print(f"[v10] dataset id={prov['dataset_id']} rows={prov['size']} "
          f"unique={prov['unique_positions']} hash={prov['hash'][:16]}...",
          flush=True)

    train_rows, val_rows, hold_rows, n_fam = family_split(rows, args.seed)
    print(f"[v10] split families={n_fam} train={len(train_rows)} "
          f"val={len(val_rows)} holdout={len(hold_rows)} (leakage-safe)",
          flush=True)

    # ---- model: from scratch (§8). No weight inheritance from V8. ----
    cfg = dict(GEN_MODEL_CONFIGS["10M"])
    model = build_gen_model("10M", device=device)
    params = model.num_parameters()
    arch_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    print(f"[v10] params={params} arch_hash={arch_hash[:16]}...", flush=True)
    if not (9_500_000 <= params <= 10_500_000):
        raise RuntimeError(f"V10 param budget violated: {params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.08)
    use_amp = device == "cuda" and os.environ.get("CHESSNNUE_DISABLE_AMP", "0") != "1"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    bs = args.batch_size if device == "cuda" else min(args.batch_size, 256)
    train_loader = DataLoader(V8Dataset(train_rows), batch_size=bs,
                              shuffle=True, num_workers=0,
                              pin_memory=(device == "cuda" and torch.cuda.is_available()))
    val_loader = DataLoader(V8Dataset(val_rows), batch_size=bs,
                            shuffle=False, num_workers=0,
                            pin_memory=(device == "cuda" and torch.cuda.is_available()))

    best_metric, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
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
                loss = (1.0 * loss_v + 0.75 * loss_policy + 0.20 * loss_pf
                        + 0.20 * loss_pt + 0.18 * loss_t + 0.28 * loss_win
                        + 0.20 * loss_mate + 0.22 * loss_conv + 0.45 * loss_mat)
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
            total += float(loss.item()) * x.size(0)
        scheduler.step()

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
        print(f"[v10] epoch={epoch} train={train_avg:.6f} val={val_avg:.6f}",
              flush=True)
        if val_avg < best_metric:
            best_metric = val_avg
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        _JM.update_job_status(job["job_id"], None, completed=epoch,
                              progress=epoch / max(1, args.epochs))
        if is_shutdown_requested():
            print(f"[v10] interrupted at epoch {epoch}", flush=True)
            _JM.update_job_status(job["job_id"], "INTERRUPTED",
                                  completed=epoch, finished_at=time.time())
            return

    model.load_state_dict(best_state or model.state_dict())

    hold_loss = None
    if hold_rows:
        model.eval()
        hs, hn = 0.0, 0
        with torch.no_grad():
            for batch in DataLoader(V8Dataset(hold_rows), batch_size=bs):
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
        print(f"[v10] holdout_loss={hold_loss:.6f} (never trained on)", flush=True)

    out = args.out or MODEL_PATH
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": "v10_10m_experimental",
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
        "training": "teacher_search_soft_policy_legal_mask_gap_targets",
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
        "parent_model": "",
        "distilled": False,
        "job_id": job["job_id"],
    }
    tmp = out + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out)
    payload["checkpoint_hash"] = sha256_file(out)
    print(f"[v10] saved EXPERIMENTAL {out} params={params} "
          f"ckpt={payload['checkpoint_hash'][:16]}...", flush=True)
    print("[v10] NOT promoted: needs V10>=50%% wins vs V8 gate first.", flush=True)
    _JM.mark_complete(job["job_id"])


if __name__ == "__main__":
    try:
        from telemetry import start_session, report_stage
        start_session("training/train_v10_10m.py")
        report_stage("training_started", "training", component="training/train_v10_10m.py")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v3_strong_1m.pt"))
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--out", default=MODEL_PATH)
    ap.add_argument("--positions", type=int, default=4000)
    ap.add_argument("--teacher-depth", type=int, default=6)
    ap.add_argument("--teacher-time", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1042)
    ap.add_argument("--dataset-id", default="v10-foundation-001")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--data-workers", type=int, default=0)
    train(ap.parse_args())
