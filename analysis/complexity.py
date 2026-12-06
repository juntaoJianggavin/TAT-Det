"""Model complexity of the 33 detection benchmarks (no trained weights needed).

Parameters and GFLOPs are properties of the architecture alone: each model is
built from its Ultralytics YAML definition (pinned 8.4.30) and profiled at the
paper's 640x640 input size. The reported test metrics are read from the bundled
benchmark_results.csv (values as published in the Data Note).

Usage:
    python analysis/complexity.py [--csv analysis/data/benchmark_results.csv]
"""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from detection.models import MODELS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Params / GFLOPs of the 33 YOLO models")
    parser.add_argument("--csv", default=str(HERE / "data" / "benchmark_results.csv"))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    with open(args.csv, encoding="utf-8") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}

    out_rows = []
    for spec in MODELS:
        model = YOLO(spec.weights.replace(".pt", ".yaml"))  # architecture only
        params = sum(p.numel() for p in model.model.parameters())
        gflops = get_flops(model.model, imgsz=args.imgsz)
        r = rows[spec.key]
        r["params_m"] = f"{params / 1e6:.2f}"
        r["gflops"] = f"{gflops:.1f}"
        out_rows.append(r)
        print(f"{spec.display:10s} params={params / 1e6:7.2f}M  GFLOPs={gflops:6.1f}")

    cols = ["model", "display", "gen", "map50", "map50_95", "params_m", "gflops"]
    with open(args.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nupdated: {args.csv}")

    print("\n--- LaTeX rows (Model & Params (M) & GFLOPs & mAP@0.50 & mAP@0.50:0.95) ---")
    for r in out_rows:
        print(f"{r['display']} & {r['params_m']} & {r['gflops']} & {r['map50']} & {r['map50_95']} \\\\")


if __name__ == "__main__":
    main()