"""Model complexity of the 9 segmentation benchmarks (no trained weights needed).

Parameters and GFLOPs are properties of the architecture alone: each model is
built from the bundled APRIL-MedSeg YAML configuration (pinned commit 47d3e67)
with pretrained weight loading disabled, and profiled at its training input
size (256x256, 224x224 for Swin-Unet). GFLOPs follow the same convention as the
detection table (thop multiply-accumulate counts x 2). The reported test metrics
are read from the bundled segmentation_results.csv (values as published).

Usage:
    python analysis/seg_complexity.py --april_root /path/to/APRIL-MedSeg
"""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# config stem -> order of the paper table
ORDER = ["unet", "attention_unet", "unetpp", "transunet", "swinunet",
         "lv_unet", "rolling_unet", "ukan", "rwkv_unet"]


def main():
    parser = argparse.ArgumentParser(description="Params / GFLOPs of the 9 segmentation models")
    parser.add_argument("--april_root", required=True,
                        help="APRIL-MedSeg checkout at commit 47d3e67")
    parser.add_argument("--configs", default=str(HERE.parent / "segmentation" / "configs"))
    parser.add_argument("--csv", default=str(HERE / "data" / "segmentation_results.csv"))
    args = parser.parse_args()

    sys.path.insert(0, args.april_root)
    import thop
    import torch
    import yaml
    from medseg.model_builder import build_model

    with open(args.csv, encoding="utf-8-sig") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}

    out_rows = []
    for key in ORDER:
        with open(Path(args.configs) / f"{key}.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        mcfg = cfg["model"]
        # complexity is weight-independent: never download pretrained weights
        mcfg.setdefault("encoder", {})["pretrained"] = False
        model = build_model(cfg).eval()
        params = sum(p.numel() for p in model.parameters())
        imgsz = int(mcfg.get("img_size", 256))
        with torch.no_grad():
            macs = thop.profile(model, inputs=[torch.empty(1, 3, imgsz, imgsz)],
                                verbose=False)[0]
        gflops = macs / 1e9 * 2
        r = rows[key]
        r["params_m"] = f"{params / 1e6:.2f}"
        r["gflops"] = f"{gflops:.1f}"
        r["img_size"] = str(imgsz)
        out_rows.append(r)
        print(f"{r['display']:12s} params={params / 1e6:7.2f}M  GFLOPs={gflops:6.1f}  @{imgsz}")

    cols = ["model", "display", "dice", "iou", "hd95", "params_m", "gflops", "img_size"]
    with open(args.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nupdated: {args.csv}")

    print("\n--- LaTeX rows (Model & Params (M) & GFLOPs & Dice & IoU & HD95) ---")
    for r in out_rows:
        print(f"{r['display']} & {r['params_m']} & {r['gflops']} & {r['dice']} & {r['iou']} & {r['hd95']} \\\\")


if __name__ == "__main__":
    main()