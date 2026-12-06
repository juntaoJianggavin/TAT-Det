"""Bootstrap confidence intervals for the inter-rater agreement statistics.

Reads the per-image IoU values of the two independent annotators (bundled in
data/inter_rater_iou.csv) and reports the mean, median, standard deviation, the
number of cases below the 0.5 consensus threshold, and a percentile bootstrap
95% confidence interval of the mean for both bounding-box and mask IoU.
No model weights are involved.

Usage:
    python analysis/inter_rater_ci.py [--boot 10000] [--seed 0]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def boot_ci(x, rng, b):
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    means = x[rng.integers(0, len(x), size=(b, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def report(name, x, rng, boot):
    x = np.asarray(x, dtype=float)
    lo, hi = boot_ci(x, rng, boot)
    n_low = int((x < 0.5).sum())
    print(f"{name:5s} n={len(x)}  mean={x.mean() * 100:.1f}  median={np.median(x) * 100:.1f}  "
          f"std={x.std(ddof=0) * 100:.1f}  IoU<0.5: {n_low} ({n_low / len(x) * 100:.1f}%)")
    print(f"      95% CI of mean: [{lo * 100:.1f}, {hi * 100:.1f}]")
    return lo * 100, hi * 100


def main():
    p = argparse.ArgumentParser(description="Inter-rater agreement bootstrap CIs")
    p.add_argument("--csv", default=str(HERE / "data" / "inter_rater_iou.csv"))
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    bbox, mask = [], []
    with open(args.csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            bbox.append(float(r["bbox_iou"]))
            mask.append(float(r["mask_iou"]))
    rng = np.random.default_rng(args.seed)
    report("BBox", bbox, rng, args.boot)
    report("Mask", mask, rng, args.boot)


if __name__ == "__main__":
    main()