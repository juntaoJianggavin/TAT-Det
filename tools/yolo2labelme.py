"""Convert TAT-Det YOLO detection labels to LabelMe JSON for re-annotation.

Reads labels/*.txt (normalized xywh rectangles) under train/val/test, looks up
the matching image to obtain its pixel size, and writes a LabelMe-compatible
.json (pixel-coordinate rectangles) next to each image.

LabelMe version pinned to 6.3.1 (released 2026-05-27), the latest release
before July 2026; the JSON "version" field below matches it. The 7.x series
(first released 2026-07-02) is NOT used. See tools/requirements.txt.

Usage:
    pip install -r tools/requirements.txt
    python tools/yolo2labelme.py --data_root /path/to/TAT-Det
    python tools/yolo2labelme.py --data_root /path/to/TAT-Det --class_name object
    labelme /path/to/TAT-Det/train/images   # open an image folder to edit
"""

import argparse
import glob
import json
import os

from PIL import Image

VERSION = "6.3.1"  # LabelMe schema/app version (pinned pre-July-2026 release)
IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def find_image(stem, idir):
    for ext in IMG_EXTS:
        p = os.path.join(idir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="YOLO txt -> LabelMe JSON converter")
    parser.add_argument("--data_root", required=True, help="path to the released TAT-Det directory")
    parser.add_argument("--class_name", default="torsed_appendage",
                        help="label name for class 0 (default: torsed_appendage)")
    args = parser.parse_args()
    base = os.path.abspath(args.data_root)
    class_names = {0: args.class_name}

    total_ok = total_skip = 0
    errors = []
    for split in ["train", "val", "test"]:
        ldir = os.path.join(base, split, "labels")
        idir = os.path.join(base, split, "images")
        txts = glob.glob(os.path.join(ldir, "*.txt"))
        ok = skip = 0
        for txt in txts:
            stem = os.path.splitext(os.path.basename(txt))[0]
            img_path = find_image(stem, idir)
            if img_path is None:
                skip += 1
                errors.append((split, stem, "no image"))
                continue
            try:
                with Image.open(img_path) as im:
                    W, H = im.size
            except Exception as e:
                skip += 1
                errors.append((split, stem, f"img read: {e}"))
                continue

            shapes = []
            with open(txt) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:5])
                    x1 = (xc - w / 2.0) * W
                    y1 = (yc - h / 2.0) * H
                    x2 = (xc + w / 2.0) * W
                    y2 = (yc + h / 2.0) * H
                    shapes.append({
                        "label": class_names.get(cid, f"class_{cid}"),
                        "score": None,
                        "points": [[round(x1, 2), round(y1, 2)],
                                   [round(x2, 2), round(y2, 2)]],
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                        "mask": None,
                    })

            out = {
                "version": VERSION,
                "flags": {},
                "shapes": shapes,
                "imagePath": os.path.basename(img_path),
                "imageData": None,
                "imageHeight": H,
                "imageWidth": W,
            }
            out_path = os.path.join(idir, stem + ".json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
            ok += 1
        total_ok += ok
        total_skip += skip
        print(f"[{split}] converted={ok} skipped={skip} total_txt={len(txts)}")

    print(f"\nTOTAL converted={total_ok} skipped={total_skip}")
    if errors:
        print(f"errors={len(errors)} (showing first 10):")
        for e in errors[:10]:
            print("  ", e)


if __name__ == "__main__":
    main()