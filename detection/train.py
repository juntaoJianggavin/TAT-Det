"""Batch training of the 33 YOLO detection baselines on TAT-Det.

Hyper-parameters follow the Methods section of the TAT-Det Data Note:
  - 300 epochs, batch size 16, input 640x640, MS COCO pretrained weights
  - optimizer=auto (framework selects optimizer / initial lr / momentum)
  - lrf=0.01, weight_decay=5e-4
  - 3-epoch warmup: warmup_bias_lr=0.1, warmup_momentum=0.8
  - AMP enabled, deterministic training with seed=0
  - Mosaic (disabled in the last 10 epochs), horizontal + vertical flipping,
    rotation, HSV jitter, random erasing, translation, Copy-Paste (0.2)

Framework: Ultralytics 8.4.30 (released 2026-03-26; see README).

Usage:
    python detection/train.py --data_root /path/to/TAT-Det --output_dir runs/detection
    python detection/train.py --data_root /path/to/TAT-Det --gens v11,v26 --sizes n,s,m
    python detection/train.py --data_root /path/to/TAT-Det --models yolo11m,yolov8s
"""

import argparse
import sys
from pathlib import Path

import yaml

from models import get_models

PINNED_ULTRALYTICS = "8.4.30"  # exact version used in the experiments (2026-03-26)

# Paper-specified settings. Augmentation intensities not numerically specified
# in the paper use Ultralytics defaults (documented in README section 6):
# degrees=10.0, translate=0.1, scale=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
# erasing=0.4, fliplr=0.5. flipud is raised from the default 0.0 to 0.5 because
# the paper explicitly lists vertical flipping. patience=300 disables early
# stopping so every model runs the full 300 epochs.
PAPER_HPARAMS = dict(
    epochs=300,
    batch=16,
    imgsz=640,
    optimizer="auto",
    lrf=0.01,
    weight_decay=5e-4,
    warmup_epochs=3.0,
    warmup_bias_lr=0.1,
    warmup_momentum=0.8,
    cos_lr=False,
    seed=0,
    deterministic=True,
    amp=True,
    pretrained=True,
    # augmentation
    mosaic=1.0,
    close_mosaic=10,
    copy_paste=0.2,
    fliplr=0.5,
    flipud=0.5,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    erasing=0.4,
    patience=300,
)


def resolve_data_yaml(data_root: Path, output_dir: Path) -> Path:
    """Write a dataset YAML with absolute paths resolved from --data_root."""
    data_root = Path(data_root).resolve()
    for split in ("train", "val", "test"):
        img_dir = data_root / split / "images"
        lbl_dir = data_root / split / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(f"Missing {img_dir} or {lbl_dir}; check --data_root")
    cfg = {
        "path": str(data_root),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "torsed_appendage"},
    }
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "data_resolved.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def check_version():
    import ultralytics

    if ultralytics.__version__ != PINNED_ULTRALYTICS:
        print(
            f"[WARN] installed ultralytics=={ultralytics.__version__}, "
            f"paper benchmarks used {PINNED_ULTRALYTICS} (released 2026-03-26). "
            "Results may differ; see README section 1.",
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser(description="TAT-Det detection benchmark training")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--output_dir", default="runs/detection", help="training project directory")
    parser.add_argument("--gens", default=None, help="comma-separated generations: v5,v8,v9,v10,v11,v12,v26")
    parser.add_argument("--sizes", default=None, help="comma-separated scales: n,s,m,b,l,x,c,e")
    parser.add_argument("--models", default=None, help="comma-separated exact model keys, e.g. yolo11m,yolov8s")
    parser.add_argument("--device", default="0", help="CUDA device id (single RTX 4090 in the paper)")
    parser.add_argument("--workers", type=int, default=8, help="dataloader workers")
    args = parser.parse_args()

    check_version()
    from ultralytics import YOLO

    gens = args.gens.split(",") if args.gens else None
    sizes = args.sizes.split(",") if args.sizes else None
    keys = args.models.split(",") if args.models else None
    selected = get_models(gens=gens, sizes=sizes, keys=keys)
    if not selected:
        parser.error("model selection is empty; check --gens/--sizes/--models")

    data_yaml = resolve_data_yaml(Path(args.data_root), Path(args.output_dir))
    print(f"[INFO] {len(selected)} models selected; dataset config: {data_yaml}")

    for i, spec in enumerate(selected, 1):
        print(f"\n[{i}/{len(selected)}] Training {spec.display} ({spec.weights})")
        model = YOLO(spec.weights)  # MS COCO pretrained initialization
        model.train(
            data=str(data_yaml),
            project=str(Path(args.output_dir).resolve()),
            name=spec.key,
            exist_ok=True,
            device=args.device,
            workers=args.workers,
            verbose=True,
            **PAPER_HPARAMS,
        )
        print(f"[INFO] {spec.display} finished; best weights: "
              f"{Path(args.output_dir).resolve() / spec.key / 'weights' / 'best.pt'}")

    print("\n[DONE] All selected models trained. "
          "Run detection/inference.py to evaluate val/test and export metrics.")


if __name__ == "__main__":
    main()