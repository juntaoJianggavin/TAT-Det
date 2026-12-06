"""Paper Fig. (dataset organization): terminal-style directory tree.

Reproduces the dataset-structure figure (TAT_Det_Dataset_Organization.pdf in
the paper). Saves both PNG and PDF with the same content.

Usage:
    python figures/plot_dataset_structure.py [--output_dir output/figures]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LINES = [
    "TAT-Det/",
    "├── train/",
    "│   ├── images/",
    "│   │   ├── img-00001-00001.png",
    "│   │   ├── img-00001-00002.png",
    "│   │   └── ...",
    "│   ├── labels/",
    "│   │   ├── img-00001-00001.txt",
    "│   │   ├── img-00001-00002.txt",
    "│   │   └── ...",
    "│   └── masks/",
    "│       ├── img-00001-00001.png",
    "│       ├── img-00001-00002.png",
    "│       └── ...",
    "├── val/",
    "│   ├── images/",
    "│   │   ├── img-00040-00001.png",
    "│   │   ├── img-00040-00002.png",
    "│   │   └── ...",
    "│   ├── labels/",
    "│   │   ├── img-00040-00001.txt",
    "│   │   ├── img-00040-00002.txt",
    "│   │   └── ...",
    "│   └── masks/",
    "│       ├── img-00040-00001.png",
    "│       ├── img-00040-00002.png",
    "│       └── ...",
    "└── test/",
    "    ├── images/",
    "    │   ├── img-00002-00001.png",
    "    │   ├── img-00002-00002.png",
    "    │   └── ...",
    "    ├── labels/",
    "    │   ├── img-00002-00001.txt",
    "    │   ├── img-00002-00002.txt",
    "    │   └── ...",
    "    └── masks/",
    "        ├── img-00002-00001.png",
    "        ├── img-00002-00002.png",
    "        └── ...",
]


def main():
    parser = argparse.ArgumentParser(description="Dataset directory-structure figure")
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 11))
    ax.axis("off")
    ax.text(0.05, 0.95, "\n".join(LINES),
            fontfamily="monospace", fontsize=10.5,
            verticalalignment="top",
            transform=ax.transAxes,
            color="#1a1a1a")

    plt.tight_layout(pad=1.0)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"paper_dataset_structure.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        print(f"saved: {out}")
    plt.close()


if __name__ == "__main__":
    main()