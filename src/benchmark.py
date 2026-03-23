import argparse
import math
import subprocess
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import Food11FlatDataset, build_transforms, compute_mean_std, write_preprocessing_stats
from src.train import build_model, train_one_epoch, evaluate
from src.utils import write_json


TOTAL_EPOCHS_PLANNED = {
    "lr_0.1": 15,
    "lr_0.025": 15,
    "lr_0.001": 15,
    "schedule_constant": 300,
    "schedule_cosine": 300,
    "weight_decay_5e-4": 300,
    "weight_decay_1e-4": 300,
    "mixup_alpha_0.2": 300,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="assignment/data/raw")
    p.add_argument("--summaries-dir", default="assignment/summaries")
    p.add_argument("--logs-dir", default="assignment/logs")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--time-limit-seconds", type=int, default=21600)
    p.add_argument("--guard-seconds", type=int, default=900)
    return p.parse_args()


def gpu_util_snapshot():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        first = out.splitlines()[0]
        vals = [v.strip() for v in first.split(",")]
        return {
            "gpu_util_percent": float(vals[0]),
            "mem_util_percent": float(vals[1]),
            "memory_used_mib": float(vals[2]),
            "memory_total_mib": float(vals[3]),
        }
    except Exception:
        return None


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    train_root = data_root / "training"
    val_root = data_root / "validation"

    mean, std, train_size = compute_mean_std(str(train_root), image_size=100, batch_size=args.batch_size, num_workers=args.num_workers)
    preprocess_path = Path(args.summaries_dir) / "preprocessing_stats.json"
    write_preprocessing_stats(str(preprocess_path), mean, std, train_size, 100)

    train_tf, eval_tf = build_transforms(tuple(mean), tuple(std), image_size=100)
    train_ds = Food11FlatDataset(str(train_root), transform=train_tf)
    val_ds = Food11FlatDataset(str(val_root), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=11).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    # Sanity: one batch + fwd + bwd
    sanity_iter = iter(train_loader)
    x, y = next(sanity_iter)
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    sanity_loss = criterion(logits, y)
    sanity_loss.backward()
    optimizer.step()

    util_before = gpu_util_snapshot()
    t0 = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_alpha=0.0)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    epoch_seconds = time.time() - t0
    util_after = gpu_util_snapshot()

    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    loader_throughput = len(train_ds) / epoch_seconds

    safe_seconds = max(1, args.time_limit_seconds - args.guard_seconds)
    safe_epochs_per_job = max(1, int(safe_seconds // epoch_seconds))

    jobs_per_experiment = {k: math.ceil(v / safe_epochs_per_job) for k, v in TOTAL_EPOCHS_PLANNED.items()}
    total_epochs = sum(TOTAL_EPOCHS_PLANNED.values())
    total_jobs = sum(jobs_per_experiment.values())
    estimated_total_seconds = total_epochs * epoch_seconds

    payload = {
        "benchmark_lr": args.lr,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "sanity_loss": float(sanity_loss.item()),
        "epoch_seconds": epoch_seconds,
        "steps_per_epoch": steps_per_epoch,
        "train_images": len(train_ds),
        "train_one_epoch": {
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        },
        "dataloader_throughput_images_per_sec": loader_throughput,
        "gpu_utilization_snapshot_before": util_before,
        "gpu_utilization_snapshot_after": util_after,
        "slurm_time_limit_seconds": args.time_limit_seconds,
        "guard_seconds": args.guard_seconds,
        "safe_epochs_per_6h_job": safe_epochs_per_job,
        "planned_epochs_by_experiment": TOTAL_EPOCHS_PLANNED,
        "estimated_jobs_per_experiment": jobs_per_experiment,
        "estimated_total_jobs": total_jobs,
        "estimated_total_seconds": estimated_total_seconds,
        "estimated_total_hours": estimated_total_seconds / 3600.0,
    }

    write_json(str(Path(args.summaries_dir) / "runtime_estimate.json"), payload)
    write_json(str(Path(args.logs_dir) / "benchmark_one_epoch.json"), payload)


if __name__ == "__main__":
    main()
