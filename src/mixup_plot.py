import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    x = np.linspace(0, 1, 500)
    y = beta.pdf(x, args.alpha, args.alpha)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7, 4.5))
    plt.plot(x, y)
    plt.title(f"Beta PDF for Mixup (alpha={args.alpha})")
    plt.xlabel("lambda")
    plt.ylabel("density")
    plt.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
