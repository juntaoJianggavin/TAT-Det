"""Paper Fig. (positive/negative distribution): patients and images per split.

Reproduces paper_pos_neg.pdf. The counts below are the published dataset
statistics of the released TAT-Det (patient-level split):
  patients: 941 train / 131 val / 131 test  (1,203 total)
  images:  2021 train / 289 val / 290 test  (2,600 total)

Usage:
    python figures/plot_pos_neg.py [--output_dir output/figures]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

splits = ['Train', 'Val', 'Test']

# patient counts (positive / negative)
pos_patients = [791, 111, 111]
neg_patients = [150, 20, 20]

# image counts (positive / negative)
pos_images = [1326, 197, 202]
neg_images = [695, 92, 88]

COLOR_POS = '#2166AC'   # blue
COLOR_NEG = '#D6604D'   # red


def main():
    parser = argparse.ArgumentParser(description="Positive/negative distribution figure")
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # left: patient pos/neg counts
    x = np.arange(len(splits))
    width = 0.35

    bars1 = ax1.bar(x - width/2, pos_patients, width, label='Positive', color=COLOR_POS, edgecolor='white', linewidth=0.5)
    bars2 = ax1.bar(x + width/2, neg_patients, width, label='Negative', color=COLOR_NEG, edgecolor='white', linewidth=0.5)

    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax1.set_ylabel('Number of Patients', fontsize=16)
    ax1.set_title('Patient Distribution', fontsize=17, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=14)
    ax1.legend(fontsize=13, frameon=False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax1.set_axisbelow(True)
    ax1.set_ylim(0, max(pos_patients) * 1.18)

    # right: image pos/neg counts
    bars3 = ax2.bar(x - width/2, pos_images, width, label='Positive', color=COLOR_POS, edgecolor='white', linewidth=0.5)
    bars4 = ax2.bar(x + width/2, neg_images, width, label='Negative', color=COLOR_NEG, edgecolor='white', linewidth=0.5)

    for bar in bars3:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                 f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    for bar in bars4:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                 f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax2.set_ylabel('Number of Images', fontsize=16)
    ax2.set_title('Image Distribution', fontsize=17, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits, fontsize=14)
    ax2.legend(fontsize=13, frameon=False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.set_ylim(0, max(pos_images) * 1.18)

    plt.tight_layout(pad=2.0)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "paper_pos_neg.pdf"
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()