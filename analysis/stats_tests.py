"""Dataset-level statistical tests supporting the split-balance claim.

Tests (no model weights involved):
  - machine-type composition x split: chi-square + permutation p (rare cells)
  - negative-sample proportion x split: chi-square
  - small-lesion (mask area < 0.5%) proportion x split: chi-square
  - age / bbox area ratio / mask area ratio across splits: Kruskal-Wallis
  - bbox area ratio distribution, pairwise splits: Kolmogorov-Smirnov (Holm)
  - bootstrap 95% CI of the mean bbox / mask area ratio per split
  - effect sizes: Cramer's V (chi-square) and epsilon-squared (Kruskal-Wallis)

Usage:
    python analysis/stats_tests.py --data_root /path/to/TAT-Det
"""

import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats

HERE = Path(__file__).resolve().parent
SPLITS = ["train", "val", "test"]
SMALL_THRESHOLD = 0.005  # mask area < 0.5% of the image, as in figures/plot_balance.py


def normalize_machine(m):
    """Same normalization as figures/plot_balance.py."""
    ml = m.lower().strip()
    if "ge log" in ml or ml == "ge":
        return "GE LOGIQ E9" if "e9" in ml else "GE LOGIQ E20"
    if "mindray" in ml or "resona" in ml:
        if "a20" in ml:
            return "Mindray A20T"
        if "r9" in ml:
            return "Mindray R9T"
        if "7s" in ml:
            return "Mindray 7S"
        return "Mindray Other"
    if ml in ["", "nan"]:
        return "Unknown"
    return "Philips" if "利" in m or "phi" in ml else m


def parse_age(s):
    m = re.match(r"(\d+)\D+(\d+)", s)
    if m:
        years, months = int(m.group(1)), int(m.group(2))
        if months > 12:
            months = int(str(months)[:2])
            if months > 12:
                months = 12
        return years + months / 12.0
    m = re.match(r"(\d+)", s)
    return float(m.group(1)) if m else None


def collect(data_root, meta_csv):
    meta = {}
    with open(meta_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            meta[r["image"]] = (normalize_machine(r["machine"]), parse_age(r["age"]))
    per = {s: {"machine": [], "age": [], "bbox": [], "mask": [], "neg": [], "small": []} for s in SPLITS}
    for s in SPLITS:
        idir = os.path.join(data_root, s, "images")
        for fn in sorted(os.listdir(idir)):
            if not fn.endswith(".png"):
                continue
            stem = os.path.splitext(fn)[0]
            lp = os.path.join(data_root, s, "labels", stem + ".txt")
            mp = os.path.join(data_root, s, "masks", stem + ".png")
            ratios = []
            if os.path.exists(lp):
                for line in open(lp):
                    q = line.split()
                    if len(q) >= 5:
                        ratios.append(float(q[3]) * float(q[4]))
            arr = np.array(Image.open(mp))
            mr = float((arr > 0).sum()) / arr.size
            mc, ag = meta.get(fn, ("Unknown", None))
            per[s]["machine"].append(mc)
            per[s]["neg"].append(0 if ratios else 1)
            if ag is not None:
                per[s]["age"].append(ag)
            if ratios:
                per[s]["bbox"].append(max(ratios))
                per[s]["mask"].append(mr)
                per[s]["small"].append(1 if mr < SMALL_THRESHOLD else 0)
    return per


def perm_chi2(table, rng, b=10000):
    """Permutation p-value for the chi-square statistic of an RxC table."""
    obs = stats.chi2_contingency(table)[0]
    row = np.repeat(np.arange(table.shape[0]), table.sum(axis=1))
    col = np.repeat(np.arange(table.shape[1]), table.sum(axis=0))
    ge = 0
    for _ in range(b):
        rng.shuffle(col)
        t = np.zeros_like(table)
        np.add.at(t, (row, col), 1)
        if stats.chi2_contingency(t)[0] >= obs - 1e-12:
            ge += 1
    return obs, (ge + 1) / (b + 1)


def cramers_v(table, chi2):
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k else 0.0


def epsilon_sq(h, n, k=3):
    """Epsilon-squared effect size of a Kruskal-Wallis H statistic."""
    return (h - k + 1) / (n - k)


def boot_ci(x, rng, b=10000):
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), size=(b, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser(description="Split-balance statistical tests")
    p.add_argument("--data_root", required=True)
    p.add_argument("--meta", default=str(HERE.parent / "figures" / "data" / "patient_summary.csv"))
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    per = collect(args.data_root, args.meta)

    machines = sorted({m for s in SPLITS for m in per[s]["machine"]})
    table = np.array([[per[s]["machine"].count(m) for s in SPLITS] for m in machines])
    chi2, pchi, _, _ = stats.chi2_contingency(table)
    _, pperm = perm_chi2(table, np.random.default_rng(args.seed), args.boot)
    print("machine x split table (rows=machine, cols=train/val/test):")
    for m, row in zip(machines, table):
        print(f"  {m:14s} {row.tolist()}")
    print(f"machine x split: chi2={chi2:.2f}, asymptotic p={pchi:.4f}, permutation p={pperm:.4f}, "
          f"Cramer's V={cramers_v(table, chi2):.3f}")

    negt = np.array([[per[s]["neg"].count(v) for s in SPLITS] for v in (0, 1)])
    c2, pn, _, _ = stats.chi2_contingency(negt)
    print(f"negative proportion x split: chi2={c2:.2f}, p={pn:.4f}, Cramer's V={cramers_v(negt, c2):.3f}")

    smallt = np.array([[per[s]["small"].count(v) for s in SPLITS] for v in (0, 1)])
    c3, ps, _, _ = stats.chi2_contingency(smallt)
    print(f"small-lesion proportion x split: chi2={c3:.2f}, p={ps:.4f}, Cramer's V={cramers_v(smallt, c3):.3f}")

    for key in ["age", "bbox", "mask"]:
        groups = [per[s][key] for s in SPLITS]
        h, pk = stats.kruskal(*groups)
        n = sum(len(g) for g in groups)
        print(f"Kruskal-Wallis {key}: H={h:.2f}, p={pk:.4f}, epsilon-squared={epsilon_sq(h, n):.4f}")

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    ps = [stats.ks_2samp(per[a]["bbox"], per[b]["bbox"]).pvalue for a, b in pairs]
    order = np.argsort(ps)
    holm = [0.0] * 3
    for rank, i in enumerate(order):
        holm[i] = min(1.0, ps[i] * (3 - rank))
    for (a, b), pr, ph in zip(pairs, ps, holm):
        print(f"KS bbox {a}-{b}: p={pr:.4f} (Holm {ph:.4f})")

    print("\n--- bootstrap 95% CI of mean area ratios (positives) ---")
    for s in SPLITS:
        cb = boot_ci(per[s]["bbox"], rng, args.boot)
        cm = boot_ci(per[s]["mask"], rng, args.boot)
        print(f"{s}: bbox mean={np.mean(per[s]['bbox']):.4f} CI[{cb[0]:.4f},{cb[1]:.4f}] | "
              f"mask mean={np.mean(per[s]['mask']):.4f} CI[{cm[0]:.4f},{cm[1]:.4f}]")


if __name__ == "__main__":
    main()