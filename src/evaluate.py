import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import Food11FlatDataset, build_transforms
from src.train import build_model
from src.utils import read_json, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["training", "validation", "evaluation"], default="evaluation")
    p.add_argument("--data-root", default="assignment/data/raw")
    p.add_argument("--preprocess-stats", default="assignment/summaries/preprocessing_stats.json")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--out", required=True)
    return p.parse_args()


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
    return total_loss / total, total_correct / total, total


def main():
    args = parse_args()
    stats = read_json(args.preprocess_stats, default=None)
    if stats is None:
        raise RuntimeError(f"Missing preprocessing stats: {args.preprocess_stats}")

    mean, std = tuple(stats["mean"]), tuple(stats["std"])
    _, eval_tf = build_transforms(mean=mean, std=std, image_size=100)

    ds = Food11FlatDataset(str(Path(args.data_root) / args.split), transform=eval_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=11).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    criterion = nn.CrossEntropyLoss()
    loss, acc, n = evaluate(model, loader, criterion, device)

    payload = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "num_samples": n,
        "loss": loss,
        "accuracy": acc,
    }
    write_json(args.out, payload)


if __name__ == "__main__":
    main()
