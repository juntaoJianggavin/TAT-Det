"""Evaluation / inference for the TAT-Det detection baselines.

For every trained model (runs_dir/<model_key>/weights/best.pt):
  1. Evaluate on the validation and test splits with default inference
     thresholds (COCO metrics: mAP@0.50 and mAP@0.50:0.95, as in the paper).
  2. Optionally export test-set predictions (annotated images + YOLO txt).

Results are aggregated into <runs_dir>/detection_results.csv.

Usage:
    python detection/inference.py --data_root /path/to/TAT-Det --runs_dir runs/detection
    python detection/inference.py --data_root /path/to/TAT-Det --runs_dir runs/detection \
        --models yolo11m --save_pred
"""

import argparse
import csv
from pathlib import Path

from models import get_models
from train import check_version, resolve_data_yaml


def find_checkpoint(runs_dir: Path, key: str) -> Path:
    ckpt = runs_dir / key / "weights" / "best.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}. Train the model first (detection/train.py)."
        )
    return ckpt


def evaluate(model, data_yaml: Path, split: str, device: str, imgsz: int = 640):
    """Run Ultralytics validation on the given split with default thresholds."""
    results = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=16,
        device=device,
        verbose=False,
        plots=False,
    )
    box = results.box
    return {
        "precision": round(float(box.mp), 6),
        "recall": round(float(box.mr), 6),
        "mAP50": round(float(box.map50), 6),
        "mAP50-95": round(float(box.map), 6),
    }


def export_predictions(model, data_root: Path, runs_dir: Path, key: str, device: str):
    """Predict on all test images with default thresholds; save images + labels."""
    test_images = sorted((data_root / "test" / "images").glob("*.png"))
    if not test_images:
        raise FileNotFoundError(f"No test images under {data_root / 'test' / 'images'}")
    model.predict(
        source=[str(p) for p in test_images],
        imgsz=640,
        device=device,
        save=True,
        save_txt=True,
        project=str(runs_dir / key),
        name="predictions",
        exist_ok=True,
        verbose=False,
    )


def main():
    parser = argparse.ArgumentParser(description="TAT-Det detection benchmark evaluation")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--runs_dir", default="runs/detection", help="training project directory")
    parser.add_argument("--gens", default=None, help="comma-separated generations filter")
    parser.add_argument("--sizes", default=None, help="comma-separated scales filter")
    parser.add_argument("--models", default=None, help="comma-separated exact model keys")
    parser.add_argument("--splits", default="val,test", help="splits to evaluate (default: val,test)")
    parser.add_argument("--device", default="0", help="CUDA device id")
    parser.add_argument("--save_pred", action="store_true", help="export test-set predictions")
    parser.add_argument("--skip_missing", action="store_true", help="skip models without checkpoints")
    args = parser.parse_args()

    check_version()
    from ultralytics import YOLO

    data_root = Path(args.data_root).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    data_yaml = resolve_data_yaml(data_root, runs_dir)

    gens = args.gens.split(",") if args.gens else None
    sizes = args.sizes.split(",") if args.sizes else None
    keys = args.models.split(",") if args.models else None
    selected = get_models(gens=gens, sizes=sizes, keys=keys)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    rows = []
    for i, spec in enumerate(selected, 1):
        try:
            ckpt = find_checkpoint(runs_dir, spec.key)
        except FileNotFoundError as e:
            if args.skip_missing:
                print(f"[SKIP] {e}")
                continue
            raise
        print(f"\n[{i}/{len(selected)}] Evaluating {spec.display} ({ckpt})")
        model = YOLO(str(ckpt))
        for split in splits:
            metrics = evaluate(model, data_yaml, split, args.device)
            rows.append({"model": spec.display, "key": spec.key, "split": split, **metrics})
            print(f"  {split:5s} mAP@0.50={metrics['mAP50']:.4f} "
                  f"mAP@0.50:0.95={metrics['mAP50-95']:.4f}")
        if args.save_pred and "test" in splits:
            export_predictions(model, data_root, runs_dir, spec.key, args.device)
            print(f"  predictions saved to {runs_dir / spec.key / 'predictions'}")

    if rows:
        csv_path = runs_dir / "detection_results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[DONE] Metrics written to {csv_path}")
    else:
        print("[WARN] No models evaluated.")


if __name__ == "__main__":
    main()