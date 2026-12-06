"""Paper Fig. (dataset balance): bbox/mask area ratios, small lesions,
machine types, and age groups across the three splits (4 panels).

Reproduces dataset_balance_analysis.pdf. Requires:
  - the released TAT-Det dataset (--data_root)
  - per-image metadata CSV (--csv, bundled default: data/patient_summary.csv;
    columns: image, machine, age)

Usage:
    python figures/plot_balance.py --data_root /path/to/TAT-Det
"""

import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SPLITS = ["train", "val", "test"]
# small-lesion threshold: mask area < 0.5% of the image
SMALL_THRESHOLD = 0.005


def load_meta(csv_path):
    """Step 1: read the CSV, normalize machine names and parse ages."""
    print("=== Step 1: Reading CSV ===")
    meta = {}  # image_name -> {machine, age_years, age_group}
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img = row["image"]  # e.g. "00001.png"
            # machine normalization
            m = row["machine"]
            m_lower = m.lower().strip()
            if "ge log" in m_lower or m_lower == "ge":
                if "e9" in m_lower:
                    machine = "GE LOGIQ E9"
                else:
                    machine = "GE LOGIQ E20"
            elif "mindray" in m_lower or "resona" in m_lower:
                if "a20" in m_lower:
                    machine = "Mindray A20T"
                elif "r9" in m_lower:
                    machine = "Mindray R9T"
                elif "7s" in m_lower:
                    machine = "Mindray 7S"
                else:
                    machine = "Mindray Other"
            elif m_lower in ["", "nan"]:
                machine = "Unknown"
            else:
                # Philips
                machine = "Philips" if "利" in m or "phi" in m_lower else m

            # age parsing: "11岁3月" -> 11.25 years
            # sanitize out-of-range month values to [1, 12]
            age_str = row["age"]
            m2 = re.match(r"(\d+)\D+(\d+)", age_str)
            if m2:
                years = int(m2.group(1))
                months = int(m2.group(2))
                if months > 12:
                    months = int(str(months)[:2])  # take the first two digits
                    if months > 12:
                        months = 12
                age_years = years + months / 12.0
            else:
                m3 = re.match(r"(\d+)", age_str)
                age_years = float(m3.group(1)) if m3 else None

            if age_years is not None:
                if age_years < 6:
                    age_group = "0-5"
                elif age_years < 9:
                    age_group = "6-8"
                elif age_years < 12:
                    age_group = "9-11"
                elif age_years < 15:
                    age_group = "12-14"
                else:
                    age_group = "15+"
            else:
                age_group = "Unknown"

            meta[img] = {
                "machine": machine,
                "age_years": age_years,
                "age_group": age_group,
            }
    print(f"  Total images in CSV: {len(meta)}")
    return meta


def compute_results(dataset, meta):
    """Step 2: per-split bbox / mask area ratios."""
    print("\n=== Step 2: Computing area ratios ===")
    results = {}
    for split in SPLITS:
        img_dir = os.path.join(dataset, split, "images")
        lbl_dir = os.path.join(dataset, split, "labels")
        msk_dir = os.path.join(dataset, split, "masks")

        results[split] = []
        files = sorted([f for f in os.listdir(img_dir) if f.endswith(".png")])
        for fname in files:
            stem = os.path.splitext(fname)[0]
            # bbox area ratio (YOLO: class cx cy w h, normalized)
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            bbox_ratios = []
            if os.path.exists(lbl_path):
                with open(lbl_path) as fh:
                    for line in fh:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            w, h = float(parts[3]), float(parts[4])
                            bbox_ratios.append(w * h)

            msk_path = os.path.join(msk_dir, stem + ".png")
            mask_ratio = 0.0
            if os.path.exists(msk_path):
                msk_arr = np.array(Image.open(msk_path))
                mask_ratio = float((msk_arr > 0).sum()) / float(msk_arr.size)

            is_positive = len(bbox_ratios) > 0
            m = meta.get(fname, {"machine": "Unknown", "age_years": None, "age_group": "Unknown"})

            results[split].append({
                "image": fname,
                "bbox_ratio": max(bbox_ratios) if bbox_ratios else 0.0,
                "bbox_sum": sum(bbox_ratios) if bbox_ratios else 0.0,
                "mask_ratio": mask_ratio,
                "is_positive": is_positive,
                # small lesions are defined for positives only
                "is_small": 1 if (is_positive and mask_ratio < SMALL_THRESHOLD) else 0,
                "machine": m["machine"],
                "age_years": m["age_years"],
                "age_group": m["age_group"],
            })
        print(f"  {split}: {len(files)} images")
    return results


def summarize(results):
    """Step 3: printed summary tables (as reported in the paper)."""
    print("\n=== Step 3: Summary ===")
    print("\n--- BBox & Mask Area Ratio (positive samples only) ---")
    print(f"{'Split':<8} {'All':>5} {'Pos':>5} {'Neg':>5} {'Neg%':>6} | {'BBox Mean':>10} {'BBox Med':>10} {'Mask Mean':>10} {'Mask Med':>10} {'Small%':>8}")
    for split in SPLITS:
        data = results[split]
        pos_data = [d for d in data if d["is_positive"]]
        neg_data = [d for d in data if not d["is_positive"]]
        bbox_vals = [d["bbox_ratio"] for d in pos_data]
        mask_vals = [d["mask_ratio"] for d in pos_data]
        small_pct = sum(d["is_small"] for d in pos_data) / len(pos_data) * 100
        print(f"{split:<8} {len(data):>5} {len(pos_data):>5} {len(neg_data):>5} {len(neg_data)/len(data)*100:>5.1f}% | "
              f"{np.mean(bbox_vals):>10.4f} {np.median(bbox_vals):>10.4f} "
              f"{np.mean(mask_vals):>10.4f} {np.median(mask_vals):>10.4f} {small_pct:>7.1f}%")

    print("\n--- Machine Type Distribution ---")
    all_machines = set()
    for split in SPLITS:
        for d in results[split]:
            all_machines.add(d["machine"])
    all_machines = sorted(all_machines)
    print(f"{'Machine':<16}" + "".join(f"  {s:>8}" for s in SPLITS) + f"  {'Total':>8}")
    for mc in all_machines:
        row = f"{mc:<16}"
        total = 0
        for split in SPLITS:
            cnt = sum(1 for d in results[split] if d["machine"] == mc)
            pct = cnt / len(results[split]) * 100
            row += f"  {cnt:>5}({pct:4.1f}%)"
            total += cnt
        print(row + f"  {total:>8}")

    print("\n--- Age Group Distribution ---")
    age_groups = ["0-5", "6-8", "9-11", "12-14", "15+", "Unknown"]
    print(f"{'AgeGroup':<10}" + "".join(f"  {s:>8}" for s in SPLITS) + f"  {'Total':>8}")
    for ag in age_groups:
        row = f"{ag:<10}"
        total = 0
        for split in SPLITS:
            cnt = sum(1 for d in results[split] if d["age_group"] == ag)
            pct = cnt / len(results[split]) * 100
            row += f"  {cnt:>5}({pct:4.1f}%)"
            total += cnt
        print(row + f"  {total:>8}")

    print("\n--- Age (years) Statistics ---")
    for split in SPLITS:
        ages = [d["age_years"] for d in results[split] if d["age_years"] is not None]
        print(f"  {split}: n={len(ages)}, mean={np.mean(ages):.1f}, median={np.median(ages):.1f}, "
              f"std={np.std(ages):.1f}, min={min(ages):.1f}, max={max(ages):.1f}")
    return all_machines, age_groups


def plot(results, all_machines, age_groups, out_path):
    """Step 4: 2x2 panel figure."""
    print("\n=== Step 4: Plotting ===")
    # softened NPG palette
    NPG = {
        "blue":     "#6E94C2",
        "red":      "#E2A197",
        "teal":     "#7DBBA8",
        "cyan":     "#A6CFE0",
        "peach":    "#F0CAB5",
        "lavender": "#B0A8C8",
        "gray":     "#AAAAAA",
    }
    colors = {"train": NPG["blue"], "val": NPG["red"], "test": NPG["teal"]}
    machine_color_map = {
        "GE LOGIQ E20":   NPG["blue"],
        "GE LOGIQ E9":    NPG["cyan"],
        "Philips":        NPG["red"],
        "Mindray R9T":    NPG["teal"],
        "Mindray A20T":   NPG["peach"],
        "Mindray 7S":     NPG["lavender"],
        "Mindray Other":  NPG["lavender"],
        "Unknown":        NPG["gray"],
    }

    plt.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":        12,
        "axes.linewidth":   0.8,
        "axes.edgecolor":   "#333333",
        "axes.labelcolor":  "#333333",
        "xtick.color":      "#333333",
        "ytick.color":      "#333333",
        "xtick.direction":  "out",
        "ytick.direction":  "out",
        "xtick.labelsize":  12,
        "ytick.labelsize":  11,
        "grid.alpha":       0.15,
        "grid.linewidth":   0.5,
        "grid.linestyle":   "-",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.patch.set_facecolor("white")

    # (a) bbox area ratio (positives only)
    ax = axes[0, 0]
    for split in SPLITS:
        vals = [d["bbox_ratio"] for d in results[split] if d["is_positive"]]
        ax.hist(vals, bins=30, alpha=0.35, color=colors[split], density=True, edgecolor="none")
        ax.hist(vals, bins=30, histtype="step", color=colors[split], linewidth=1.6, density=True,
                label=f"{split} (n={len(vals)})")
    ax.set_xlabel("BBox Area Ratio", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.set_title("(a) BBox Area Ratio Distribution", fontsize=15, fontweight="bold", pad=10)
    ax.legend(fontsize=11, framealpha=0.8, edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.15)

    # (b) mask area ratio (positives only), small-lesion threshold marked
    ax = axes[0, 1]
    for split in SPLITS:
        vals = [d["mask_ratio"] for d in results[split] if d["is_positive"]]
        ax.hist(vals, bins=30, alpha=0.35, color=colors[split], density=True, edgecolor="none")
        ax.hist(vals, bins=30, histtype="step", color=colors[split], linewidth=1.6, density=True,
                label=f"{split} (n={len(vals)})")
    ax.axvline(x=SMALL_THRESHOLD, color="#888888", linestyle="--", linewidth=1.4,
               label=f"Small threshold ({SMALL_THRESHOLD*100:.1f}%)")
    ax.set_xlabel("Mask Area Ratio", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.set_title("(b) Mask Area Ratio Distribution", fontsize=15, fontweight="bold", pad=10)
    ax.legend(fontsize=11, framealpha=0.8, edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.15)

    # (c) machine type distribution (stacked bars)
    ax = axes[1, 0]
    machines_sorted = sorted(all_machines, key=lambda mc: -sum(1 for s in SPLITS for d in results[s] if d["machine"] == mc))
    x = np.arange(len(SPLITS))
    width = 0.55
    bottom = np.zeros(len(SPLITS))
    for mc in machines_sorted:
        vals = [sum(1 for d in results[split] if d["machine"] == mc) / len(results[split]) * 100 for split in SPLITS]
        c = machine_color_map.get(mc, NPG["gray"])
        ax.bar(x, vals, width, bottom=bottom, color=c, label=mc, edgecolor="white", linewidth=0.4)
        bottom += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS, fontsize=13)
    ax.set_ylabel("Percentage (%)", fontsize=14)
    ax.set_title("(c) Machine Type Distribution by Split", fontsize=15, fontweight="bold", pad=10)
    ax.legend(bbox_to_anchor=(1.02, 1.0), fontsize=10, loc="upper left", framealpha=0.8, edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", alpha=0.15)

    # (d) age group distribution (grouped bars)
    ax = axes[1, 1]
    x = np.arange(len(age_groups))
    width = 0.25
    for i, split in enumerate(SPLITS):
        vals = [sum(1 for d in results[split] if d["age_group"] == ag) / len(results[split]) * 100 for ag in age_groups]
        ax.bar(x + i * width, vals, width, color=colors[split], label=split, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x + width)
    ax.set_xticklabels(age_groups, fontsize=12)
    ax.set_ylabel("Percentage (%)", fontsize=14)
    ax.set_xlabel("Age Group (years)", fontsize=14)
    ax.set_title("(d) Age Group Distribution by Split", fontsize=15, fontweight="bold", pad=10)
    ax.legend(fontsize=11, framealpha=0.8, edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.15)

    plt.tight_layout(w_pad=3, h_pad=3)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nSaved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Dataset balance analysis figure")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--csv", default=str(HERE / "data" / "patient_summary.csv"),
                        help="per-image metadata CSV (image, machine, age)")
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()

    meta = load_meta(args.csv)
    results = compute_results(args.data_root, meta)
    all_machines, age_groups = summarize(results)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot(results, all_machines, age_groups, out_dir / "dataset_balance_analysis.pdf")


if __name__ == "__main__":
    main()