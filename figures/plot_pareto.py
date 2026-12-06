"""Paper Fig. (accuracy-complexity trade-off): Pareto view of the 33 detectors.

Reproduces paper_pareto.pdf. Two panels share the test mAP@0.50:0.95 axis:
  (a) parameters (M, log scale)   (b) GFLOPs at 640x640 (log scale)
Points are coloured by YOLO generation; the dashed line marks the Pareto front
(models not dominated by any cheaper model). Complexity values are properties of
the architectures alone and are recomputed by analysis/complexity.py.

Requires the bundled benchmark CSV (default: ../analysis/data/benchmark_results.csv,
columns: model, display, gen, map50, map50_95, params_m, gflops).

Usage:
    python figures/plot_pareto.py [--output_dir output/figures]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

GEN_ORDER = ["v5", "v8", "v9", "v10", "v11", "v12", "v26"]
GEN_LABELS = {"v5": "YOLOv5", "v8": "YOLOv8", "v9": "YOLOv9", "v10": "YOLOv10",
              "v11": "YOLO11", "v12": "YOLO12", "v26": "YOLO26"}
GEN_COLORS = {"v5": "#4C72B0", "v8": "#DD8452", "v9": "#55A868", "v10": "#C44E52",
              "v11": "#8172B3", "v12": "#CCB974", "v26": "#64B5CD"}
# models highlighted in the figure (best accuracy / cheapest strong / collapse)
ANNOTATE = {"yolo11m": (10, 8), "yolov5n": (6, 10), "yolo26m": (10, -4)}


def load_rows(csv_path):
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["params_m"] = float(r["params_m"])
        r["gflops"] = float(r["gflops"])
        r["map50_95"] = float(r["map50_95"])
    return rows


def pareto_front(rows, cost_key):
    """Non-dominated models: cheapest-first, keep strictly improving accuracy."""
    front, best = [], -np.inf
    for r in sorted(rows, key=lambda d: d[cost_key]):
        if r["map50_95"] > best:
            front.append(r)
            best = r["map50_95"]
    return front


def draw(ax, rows, cost_key, xlabel, panel):
    for gen in GEN_ORDER:
        grp = [r for r in rows if r["gen"] == gen]
        ax.scatter([r[cost_key] for r in grp], [r["map50_95"] for r in grp],
                   s=78, color=GEN_COLORS[gen], edgecolor="white", linewidth=0.8,
                   label=GEN_LABELS[gen], zorder=3)

    front = pareto_front(rows, cost_key)
    ax.plot([r[cost_key] for r in front], [r["map50_95"] for r in front],
            linestyle="--", color="#555555", linewidth=1.4, zorder=2,
            label="Pareto front")
    for r in front:
        ax.scatter([r[cost_key]], [r["map50_95"]], s=150, facecolors="none",
                   edgecolors="#555555", linewidth=1.0, zorder=4)

    for r in rows:
        if r["model"] in ANNOTATE:
            dx, dy = ANNOTATE[r["model"]]
            ax.annotate(r["display"], (r[cost_key], r["map50_95"]),
                        textcoords="offset points", xytext=(dx, dy),
                        fontsize=11, fontweight="bold", color="#222222", zorder=5)

    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Test mAP@0.50:0.95 (%)", fontsize=14)
    ax.set_title(panel, fontsize=15, fontweight="bold", pad=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=12)
    return front


def main():
    parser = argparse.ArgumentParser(description="Accuracy-complexity Pareto figure")
    parser.add_argument("--csv", default=str(HERE.parent / "analysis" / "data" / "benchmark_results.csv"))
    parser.add_argument("--output_dir", default="output/figures")
    args = parser.parse_args()

    rows = load_rows(args.csv)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    f1 = draw(ax1, rows, "params_m", "Parameters (M, log scale)", "(a) Accuracy vs. model size")
    f2 = draw(ax2, rows, "gflops", "GFLOPs @ 640$\\times$640 (log scale)", "(b) Accuracy vs. compute cost")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, fontsize=12,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(pad=2.0)
    fig.subplots_adjust(bottom=0.20)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = out_dir / f"paper_pareto.{ext}"
        plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"Saved: {out}")
    plt.close()

    best = max(rows, key=lambda r: r["map50_95"])
    print(f"\nbest accuracy: {best['display']} mAP50_95={best['map50_95']:.2f} "
          f"params={best['params_m']:.2f}M GFLOPs={best['gflops']:.1f}")
    print("Pareto front (params):", ", ".join(r["display"] for r in f1))
    print("Pareto front (GFLOPs):", ", ".join(r["display"] for r in f2))


if __name__ == "__main__":
    main()