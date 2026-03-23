import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from src.data import Food11FlatDataset, build_transforms
from src.utils import (
    append_metrics_csv,
    capture_rng_state,
    load_checkpoint,
    now_iso,
    read_json,
    restore_rng_state,
    save_checkpoint,
    seed_everything,
    seed_worker,
    should_stop_for_time,
    update_assignment_state,
    write_json,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-name", required=True)
    p.add_argument("--data-root", default="assignment/data/raw")
    p.add_argument("--summaries-dir", default="assignment/summaries")
    p.add_argument("--checkpoints-dir", default="assignment/checkpoints")
    p.add_argument("--logs-dir", default="assignment/logs")
    p.add_argument("--state-file", default="assignment/state/assignment_state.json")
    p.add_argument("--preprocess-stats", default="assignment/summaries/preprocessing_stats.json")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs-total", type=int, required=True)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    p.add_argument("--mixup-alpha", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=6103)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--time-limit-seconds", type=int, default=21600)
    p.add_argument("--guard-seconds", type=int, default=900)
    return p.parse_args()


def _mixup(images, targets, alpha, device):
    if alpha <= 0:
        return images, targets, targets, 1.0
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    idx = torch.randperm(images.size(0), device=device)
    mixed = lam * images + (1 - lam) * images[idx]
    return mixed, targets, targets[idx], lam


def build_model(num_classes: int = 11):
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, total_correct / total


def train_one_epoch(model, loader, criterion, optimizer, device, mixup_alpha: float):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        x_mixed, y_a, y_b, lam = _mixup(x, y, mixup_alpha, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_mixed)
        loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, total_correct / total


def load_stats(path: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    stats = read_json(path, default=None)
    if stats is None:
        raise RuntimeError(f"Preprocessing stats not found: {path}")
    return tuple(stats["mean"]), tuple(stats["std"])


def latest_checkpoint_path(ckpt_dir: Path):
    latest = ckpt_dir / "latest.pt"
    return latest if latest.exists() else None


def main():
    args = parse_args()
    seed_everything(args.seed)

    exp_ckpt_dir = Path(args.checkpoints_dir) / args.experiment_name
    exp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = Path(args.logs_dir) / f"{args.experiment_name}_metrics.csv"
    metrics_json = Path(args.logs_dir) / f"{args.experiment_name}_metrics.json"

    mean, std = load_stats(args.preprocess_stats)
    train_tf, eval_tf = build_transforms(mean=mean, std=std, image_size=100)

    data_root = Path(args.data_root)
    train_ds = Food11FlatDataset(str(data_root / "training"), transform=train_tf)
    val_ds = Food11FlatDataset(str(data_root / "validation"), transform=eval_tf)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=11).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_total)

    start_epoch = 0
    best_val_acc = -1.0

    if args.resume:
        ckpt_path = latest_checkpoint_path(exp_ckpt_dir)
        if ckpt_path is not None:
            ckpt = load_checkpoint(str(ckpt_path), map_location=device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            if scheduler is not None and ckpt.get("scheduler_state") is not None:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = ckpt["epoch"] + 1
            best_val_acc = ckpt.get("best_val_acc", -1.0)
            if ckpt.get("rng_state") is not None:
                restore_rng_state(ckpt["rng_state"])

    update_assignment_state(
        args.state_file,
        args.experiment_name,
        {
            "status": "running",
            "started_at": now_iso(),
            "last_epoch": start_epoch - 1,
            "best_val_acc": best_val_acc,
            "latest_checkpoint": str(exp_ckpt_dir / "latest.pt"),
        },
    )

    job_start_time = time.time()
    all_rows = []

    for epoch in range(start_epoch, args.epochs_total):
        if should_stop_for_time(job_start_time, args.time_limit_seconds, args.guard_seconds):
            update_assignment_state(
                args.state_file,
                args.experiment_name,
                {"status": "incomplete", "last_epoch": epoch - 1, "updated_at": now_iso()},
            )
            return 3

        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, args.mixup_alpha)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        epoch_time = time.time() - epoch_start
        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "timestamp": now_iso(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "epoch_seconds": epoch_time,
            "lr": lr_now,
        }
        all_rows.append(row)
        append_metrics_csv(str(metrics_csv), row)

        ckpt_payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "best_val_acc": best_val_acc,
            "rng_state": capture_rng_state(),
            "args": vars(args),
        }
        save_checkpoint(str(exp_ckpt_dir / "latest.pt"), ckpt_payload)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_payload["best_val_acc"] = best_val_acc
            save_checkpoint(str(exp_ckpt_dir / "best.pt"), ckpt_payload)

        update_assignment_state(
            args.state_file,
            args.experiment_name,
            {
                "status": "running",
                "last_epoch": epoch,
                "best_val_acc": best_val_acc,
                "latest_checkpoint": str(exp_ckpt_dir / "latest.pt"),
                "updated_at": now_iso(),
            },
        )

    write_json(str(metrics_json), {"experiment": args.experiment_name, "rows": all_rows})
    update_assignment_state(
        args.state_file,
        args.experiment_name,
        {
            "status": "completed",
            "completed_at": now_iso(),
            "last_epoch": args.epochs_total - 1,
            "best_val_acc": best_val_acc,
            "latest_checkpoint": str(exp_ckpt_dir / "latest.pt"),
            "best_checkpoint": str(exp_ckpt_dir / "best.pt"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
