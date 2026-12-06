"""Evaluate the 9 TAT-Det segmentation baselines on the test set.

For each model, loads the best validation checkpoint produced by train_all.py
(<output_dir>/<model>/best_model.pth) and invokes APRIL-MedSeg test.py
(pinned commit 47d3e67, 2026-07-02). APRIL reports Dice / IoU / HD95 with the
background class excluded and HD95 in pixel units, matching the paper.

Usage:
    python segmentation/test_all.py --april_root /path/to/APRIL-MedSeg \
        --data_root /path/to/TAT-Det --output_dir output/segmentation --save_pred
"""

import argparse
import sys
from pathlib import Path

from common import check_april_root, check_data_root, resolve_config, run_april, select_models


def main():
    parser = argparse.ArgumentParser(description="TAT-Det segmentation benchmark evaluation")
    parser.add_argument("--april_root", required=True, help="APRIL-MedSeg checkout (@47d3e67)")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--output_dir", default="output/segmentation",
                        help="training output root (contains <model>/best_model.pth)")
    parser.add_argument("--models", default=None,
                        help="comma-separated subset (default: all 9)")
    parser.add_argument("--save_pred", action="store_true",
                        help="save predicted masks to <output_dir>/<model>/test_pred")
    parser.add_argument("--skip_missing", action="store_true",
                        help="skip models without a best_model.pth checkpoint")
    args = parser.parse_args()

    april_root = check_april_root(Path(args.april_root))
    data_root = check_data_root(Path(args.data_root))
    output_dir = Path(args.output_dir).resolve()
    selected = select_models(args.models)

    failed = []
    for i, (key, display) in enumerate(selected, 1):
        model_out = output_dir / key
        ckpt = model_out / "best_model.pth"
        if not ckpt.is_file():
            msg = f"Checkpoint not found: {ckpt}. Train the model first (train_all.py)."
            if args.skip_missing:
                print(f"[SKIP] {msg}")
                continue
            raise FileNotFoundError(msg)
        print(f"\n[{i}/{len(selected)}] Testing {display} ({ckpt})")
        config = resolve_config(key, data_root, model_out)
        extra = ["--config", str(config), "--checkpoint", str(ckpt)]
        if args.save_pred:
            extra += ["--save_pred", "--output_dir", str(model_out / "test_pred")]
        code = run_april(april_root, "test.py", extra)
        if code != 0:
            print(f"[ERROR] {display} testing failed (exit code {code})", file=sys.stderr)
            failed.append(key)

    if failed:
        print(f"\n[DONE with errors] Failed models: {failed}", file=sys.stderr)
        sys.exit(1)
    print("\n[DONE] Test metrics (Dice / IoU / HD95) are reported by APRIL-MedSeg "
          "in the logs above and under each model's output directory.")


if __name__ == "__main__":
    main()