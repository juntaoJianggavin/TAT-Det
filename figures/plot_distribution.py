"""Paper Fig. (data distribution): resolution / bbox area / mask area, 3 panels.

Reproduces paper_distribution.pdf by scanning the released TAT-Det dataset
(images + labels + masks of all three splits).

Usage:
    python figures/plot_distribution.py --data_root /path/to/TAT-Det
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def collect(base):
    splits = ["train", "val", "test"]
    data = {s: {"res_w": [], "res_h": [], "res_area": [],
                "bbox_w": [], "bbox_h": [], "bbox_area": [],
                "mask_pct": [], "mask_area": []}
            for s in splits}
    for sp in splits:
        idir = os.path.join(base, sp, "images")
        ldir = os.path.join(base, sp, "labels")
        mdir = os.path.join(base, sp, "masks")
        for ip in glob.glob(os.path.join(idir, "*.png")):
            stem = os.path.splitext(os.path.basename(ip))[0]
            img = Image.open(ip)
            W, H = img.size
            data[sp]["res_w"].append(W)
            data[sp]["res_h"].append(H)
            data[sp]["res_area"].append(W * H)
            # bbox + mask (positive images only)
            lp = os.path.join(ldir, stem + ".txt")
            if os.path.exists(lp):
                parts = open(lp).read().strip().split()
                if len(parts) >= 5:
                    bw, bh = float(parts[3]), float(parts[4])
                    data[sp]["bbox_w"].append(bw * W)
                    data[sp]["bbox_h"].append(bh * H)
                    data[sp]["bbox_area"].append(bw * bh * 100)  # % of image
                    mp = os.path.join(mdir, stem + ".png")
                    if os.path.exists(mp):
                        mask = np.array(Image.open(mp).convert("L"))
                        fg = (mask > 0).sum()
                        total = mask.shape[0] * mask.shape[1]
                        data[sp]["mask_pct"].append(fg / total * 100)
                        data[sp]["mask_area"].append(fg)
        print(f"[{sp}] {len(data[sp]['res_w'])} images")
    return data


def main():
    parser = argparse.ArgumentParser(description="Resolution / bbox / mask distribution figure")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()

    data = collect(args.data_root)
    splits = ["train", "val", "test"]
    colors = {"train": "#2171B5", "val": "#E6550D", "test": "#31A354"}
    labels = {"train": "Train", "val": "Validation", "test": "Test"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.7",
    })

    bins_res = np.linspace(0, 200, 30)
    bins_bbox = np.linspace(0, 13, 30)
    bins_mask = np.linspace(0, 10, 30)

    # (a) image resolution distribution (area in 1e4 px^2)
    ax = axes[0]
    for sp in splits:
        vals = [w * h / 1e4 for w, h in zip(data[sp]["res_w"], data[sp]["res_h"])]
        ax.hist(vals, bins=bins_res, alpha=0.55, color=colors[sp],
                label=labels[sp], edgecolor="white", linewidth=0.5)
    ax.set_title("(a) Image Resolution Distribution")
    ax.set_xlabel("Image Area (×10⁴ px²)")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (b) bounding-box size distribution (area % of image)
    ax = axes[1]
    for sp in splits:
        ax.hist(data[sp]["bbox_area"], bins=bins_bbox, alpha=0.55, color=colors[sp],
                label=labels[sp], edgecolor="white", linewidth=0.5)
    ax.set_title("(b) Bounding Box Size Distribution")
    ax.set_xlabel("BBox Area (% of image)")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (c) mask area distribution (% of image)
    ax = axes[2]
    for sp in splits:
        ax.hist(data[sp]["mask_pct"], bins=bins_mask, alpha=0.55, color=colors[sp],
                label=labels[sp], edgecolor="white", linewidth=0.5)
    ax.set_title("(c) Mask Area Distribution")
    ax.set_xlabel("Mask Area (% of image)")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout(pad=1.2)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "paper_distribution.pdf"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"\nsaved: {out}")
    plt.close()

    # summary statistics
    for sp in splits:
        d = data[sp]
        n = len(d["res_w"])
        avg_w = np.mean(d["res_w"]); avg_h = np.mean(d["res_h"])
        avg_bbox = np.mean(d["bbox_area"]) if d["bbox_area"] else 0
        avg_mask = np.mean(d["mask_pct"]) if d["mask_pct"] else 0
        print(f"  {sp:>5}: {n:>4} imgs | avg res {avg_w:.0f}x{avg_h:.0f} | bbox {avg_bbox:.1f}% | mask {avg_mask:.1f}%")


if __name__ == "__main__":
    main()