"""Train the 9 TAT-Det segmentation baselines with APRIL-MedSeg.

Each configs/<model>.yaml encodes the paper's Methods settings:
200 epochs, batch 8, img 256 (224 for Swin-Unet), AdamW lr=1e-4 wd=1e-4,
cosine schedule to 1e-6, compound CE(0.4)+Dice(0.6), AMP, seed 0.

The runner resolves the DATA_ROOT placeholder to absolute paths and invokes
APRIL-MedSeg train.py (pinned commit 47d3e67, 2026-07-02) per model. The best
validation checkpoint is saved by APRIL as <output_dir>/<model>/best_model.pth.

Usage:
    python segmentation/train_all.py --april_root /path/to/APRIL-MedSeg \
        --data_root /path/to/TAT-Det --output_dir output/segmentation
    python segmentation/train_all.py ... --models unet,rwkv_unet
"""

import argparse
import sys
from pathlib import Path

from common import check_april_root, check_data_root, resolve_config, run_april, select_models


def main():
    parser = argparse.ArgumentParser(description="TAT-Det segmentation benchmark training")
    parser.add_argument("--april_root", required=True, help="APRIL-MedSeg checkout (@47d3e67)")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--output_dir", default="output/segmentation", help="training output root")
    parser.add_argument("--models", default=None,
                        help="comma-separated subset, e.g. unet,transunet,rwkv_unet (default: all 9)")
    parser.add_argument("--no_amp", action="store_true",
                        help="disable the --amp CLI flag (configs already set amp: true)")
    args = parser.parse_args()

    april_root = check_april_root(Path(args.april_root))
    data_root = check_data_root(Path(args.data_root))
    output_dir = Path(args.output_dir).resolve()
    selected = select_models(args.models)
    print(f"[INFO] {len(selected)} segmentation models selected; data root: {data_root}")

    failed = []
    for i, (key, display) in enumerate(selected, 1):
        print(f"\n[{i}/{len(selected)}] Training {display} ({key})")
        model_out = output_dir / key
        config = resolve_config(key, data_root, model_out)
        extra = ["--config", str(config), "--output_dir", str(model_out)]
        if not args.no_amp:
            extra.append("--amp")
        code = run_april(april_root, "train.py", extra)
        if code != 0:
            print(f"[ERROR] {display} training failed (exit code {code})", file=sys.stderr)
            failed.append(key)
        else:
            print(f"[INFO] {display} finished; best checkpoint: {model_out / 'best_model.pth'}")

    if failed:
        print(f"\n[DONE with errors] Failed models: {failed}", file=sys.stderr)
        sys.exit(1)
    print("\n[DONE] All selected models trained. "
          "Run segmentation/test_all.py to evaluate the best checkpoints on the test set.")


if __name__ == "__main__":
    main()