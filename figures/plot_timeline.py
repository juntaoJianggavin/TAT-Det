"""Paper Fig. (timeline): patient enrollment timeline, Sep 2022 - Aug 2025.

Reproduces paper_timeline.pdf from the cached monthly patient counts in
data/timeline_data.json (36 collection months, 1,203 patients total).
Only aggregated monthly counts are bundled, so the figure is reproducible
without access to the source records.

Usage:
    python figures/plot_timeline.py [--output_dir output/figures]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Patient enrollment timeline figure")
    parser.add_argument("--data", default=str(HERE / "data" / "timeline_data.json"),
                        help="cached monthly patient counts (JSON)")
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    with open(args.data, encoding="utf-8") as f:
        month_counts = json.load(f)

    all_months = []
    y, m = 2022, 9
    while (y, m) <= (2025, 8):
        all_months.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1

    fig, ax = plt.subplots(figsize=(15, 5))
    counts_all = [month_counts.get(mk, 0) for mk in all_months]

    x_labels = []
    for mk in all_months:
        yy, mm = mk.split('-')
        x_labels.append(f"{yy}.{int(mm)}")

    x = np.arange(len(all_months))
    colors = ['#4C72B0' if c > 0 else '#E0E0E0' for c in counts_all]
    bars = ax.bar(x, counts_all, color=colors, edgecolor='white', linewidth=0.5, width=0.8)

    for bar, cnt in zip(bars, counts_all):
        if cnt > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(cnt), ha='center', va='bottom', fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=10)
    ax.set_xlabel("Collection Period (Year.Month)", fontsize=14)
    ax.set_ylabel("Number of Patients", fontsize=14)
    ax.set_title("Patient Enrollment Timeline (Sep 2022 - Aug 2025)", fontsize=16, fontweight='bold')

    total = sum(counts_all)
    ax.text(0.98, 0.95, f"Total: {total} patients\n{sum(1 for c in counts_all if c > 0)} collection months",
            transform=ax.transAxes, fontsize=12, va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.8))

    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "paper_timeline.pdf"
    plt.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()