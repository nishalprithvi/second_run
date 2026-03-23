import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--title", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metrics_csv)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], label="train_loss")
    plt.plot(df["epoch"], df["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"{args.title} Loss")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / f"{Path(args.metrics_csv).stem}_loss.png", dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_acc"], label="train_acc")
    plt.plot(df["epoch"], df["val_acc"], label="val_acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title(f"{args.title} Accuracy")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_dir / f"{Path(args.metrics_csv).stem}_accuracy.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
