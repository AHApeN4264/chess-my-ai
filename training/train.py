import os
import sys
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    BATCH_SIZE,
    LEARNING_RATE,
    LR_SCHEDULER_STEP,
    LR_SCHEDULER_GAMMA,
    WEIGHT_DECAY,
    VALIDATION_SPLIT,
    TRAINING_EPOCHS,
    GRADIENT_CLIP_NORM,
    CURRENT_MODEL_PATH,
    CHECKPOINT_DIR,
    resolve_device,
    resolve_model_dims,
    USE_AUTOCAST_TRAINING,
)
from model.network import build_model
from training.dataset import build_dataloaders
from engine.checkpoint_manager import JobManager

_JM = JobManager()


def save_checkpoint(model, optimizer, scheduler, epoch, step, loss, path,
                      extra=None):
    """Atomic save: tmp -> fsync -> rename, keeps .bak + latest.pt/best.pt."""
    from engine.checkpoint_manager import atomic_save_torch, CheckpointManager
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "step": step,
        "global_step": step,
        "loss": loss,
        "hidden1": getattr(model, "hidden1", None),
        "hidden2": getattr(model, "hidden2", None),
        "feature_dim": getattr(model, "feature_dim", None),
    }
    try:
        _cm = CheckpointManager()
        payload["rng_state"] = _cm.get_rng_state()
    except Exception:
        pass
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    atomic_save_torch(path, payload)
    # mirror latest.pt (atomic inside atomic_save_torch)
    try:
        latest = os.path.join(os.path.dirname(os.path.abspath(path)), "latest.pt")
        if os.path.abspath(path) != os.path.abspath(latest):
            import shutil
            tmp = latest + ".tmp"
            shutil.copyfile(path, tmp)
            os.replace(tmp, latest)
    except Exception:
        pass
    return path


def load_checkpoint(model, optimizer, scheduler, path, device):
    if not os.path.exists(path):
        # try backup
        if os.path.exists(path + ".bak"):
            path = path + ".bak"
        else:
            return 0, 0
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except Exception:
        bak = path + ".bak"
        if os.path.exists(bak):
            checkpoint = torch.load(bak, map_location=device, weights_only=False)
        else:
            raise
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except Exception:
            pass
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        except Exception:
            pass
    # restore RNG for exact resume
    try:
        from engine.checkpoint_manager import CheckpointManager
        rs = checkpoint.get("rng_state")
        if rs:
            CheckpointManager().restore_random_state(rs)
    except Exception:
        pass
    return checkpoint.get("epoch", 0), checkpoint.get("step",
           checkpoint.get("global_step", 0))


def evaluate_validation(model, val_loader, device, criterion, max_batches=50):
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for features, targets in val_loader:
            features = features.to(device)
            targets = targets.to(device)
            predictions = model(features)
            loss = criterion(predictions, targets)
            total_loss += loss.item()
            batches += 1
            if batches >= max_batches:
                break
    model.train()
    if batches == 0:
        return 0.0
    return total_loss / batches


def train(sources, model_size=100000, epochs=TRAINING_EPOCHS, batch_size=BATCH_SIZE,
          resume=True, checkpoint_path=CURRENT_MODEL_PATH):
    device = resolve_device()
    dims = resolve_model_dims(model_size)
    model = build_model(feature_dim=dims["feature_dim"], hidden1=dims["hidden1"],
                         hidden2=dims["hidden2"], device=device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_SCHEDULER_STEP, gamma=LR_SCHEDULER_GAMMA)
    criterion = nn.MSELoss()

    job_config = {
        "model_size": model_size,
        "sources": str(sources),
        "epochs": epochs,
        "batch_size": batch_size,
        "checkpoint_path": checkpoint_path,
    }
    from engine.checkpoint_manager import (is_shutdown_requested,
                                             reset_shutdown_flag, GracefulContext)
    reset_shutdown_flag()
    job = _JM.create_job("train", job_config, model_path=checkpoint_path, target=epochs)
    job = _JM.get_job(job["job_id"])
    if job.get("status") == "COMPLETE":
        print(f"[train] Matching completed job found ({job['job_id']}). "
              f"Nothing to resume.", flush=True)
        return model
    if (job.get("completed") or 0) > 0:
        print(f"[train] Resume checkpoint found", flush=True)
        print(f"[train] Epoch: {job['completed']} / {epochs}", flush=True)
        print(f"[train] Resuming...", flush=True)

    start_epoch = 0
    global_step = 0
    if resume:
        start_epoch, global_step = load_checkpoint(model, optimizer, scheduler, checkpoint_path, device)
        # cross-check file epoch vs job checkpoint; file wins if newer
        file_epoch = int(start_epoch or 0)
        job_epoch = int(job.get("completed") or 0)
        start_epoch = max(file_epoch, job_epoch)
        if start_epoch > 0:
            print(f"[train] Resume checkpoint found", flush=True)
            print(f"[train] Epoch: {start_epoch}", flush=True)
            print(f"[train] Step: {global_step}", flush=True)
            print(f"[train] Resuming...", flush=True)
            _JM.update_job_status(job["job_id"], "TRAINING_RUNNING",
                                  completed=start_epoch,
                                  progress=start_epoch / max(1, epochs))
    else:
        _JM.update_job_status(job["job_id"], "TRAINING_RUNNING")

    train_loader, val_loader = build_dataloaders(
        sources, batch_size=batch_size, validation_split=VALIDATION_SPLIT
    )

    scaler = torch.amp.GradScaler(enabled=(USE_AUTOCAST_TRAINING and device == "cuda"))

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0
        epoch_start = time.perf_counter()

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)

            if USE_AUTOCAST_TRAINING and device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    predictions = model(features)
                    loss = criterion(predictions, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                predictions = model(features)
                loss = criterion(predictions, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                optimizer.step()

            epoch_loss += loss.item()
            epoch_batches += 1
            global_step += 1

            if global_step % 100 == 0:
                elapsed = time.perf_counter() - epoch_start
                print(f"epoch {epoch} step {global_step} loss {loss.item():.6f} elapsed {elapsed:.1f}s")

        scheduler.step()
        avg_train_loss = epoch_loss / max(1, epoch_batches)
        val_loss = evaluate_validation(model, val_loader, device, criterion)
        print(f"epoch {epoch} avg_train_loss {avg_train_loss:.6f} val_loss {val_loss:.6f}")

        save_checkpoint(model, optimizer, scheduler, epoch + 1, global_step, val_loss, checkpoint_path)
        epoch_ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_epoch_{epoch + 1:03d}_step_{global_step:08d}.pt")
        save_checkpoint(model, optimizer, scheduler, epoch + 1, global_step, val_loss, epoch_ckpt_path)
        # best.pt tracking
        try:
            best_path = os.path.join(CHECKPOINT_DIR, "best.pt")
            best_loss = getattr(save_checkpoint, "_best_loss", float("inf"))
            if float(val_loss) < float(best_loss):
                save_checkpoint._best_loss = float(val_loss)
                import shutil
                tmp = best_path + ".tmp"
                shutil.copyfile(checkpoint_path, tmp)
                os.replace(tmp, best_path)
        except Exception:
            pass

        _JM.update_job_status(
            job["job_id"], None,
            completed=epoch + 1,
            progress=(epoch + 1) / max(1, epochs),
        )
        _JM.save_checkpoint(job["job_id"], f"epoch_{epoch + 1:03d}",
                            {"epoch": epoch + 1, "step": global_step,
                             "loss": float(val_loss)})

        if is_shutdown_requested():
            print(f"\n[shutdown] Graceful stop requested", flush=True)
            print(f"[shutdown] Checkpoint saved: epoch {epoch + 1}", flush=True)
            print(f"[shutdown] Safe to exit.", flush=True)
            _JM.update_job_status(job["job_id"], "INTERRUPTED",
                                  completed=epoch + 1,
                                  finished_at=__import__("time").time())
            return model

    _JM.mark_complete(job["job_id"])
    print(f"[train] COMPLETE epochs={epochs}", flush=True)
    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--model-size", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=TRAINING_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=CURRENT_MODEL_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    train(
        sources=args.data,
        model_size=args.model_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        resume=not args.no_resume,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    try:
        from telemetry import start_session, report_stage
        start_session("training/train.py")
        report_stage("training_started", "training", component="training/train.py")
    except Exception:
        pass
    main()
